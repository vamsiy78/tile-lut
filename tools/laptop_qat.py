#!/usr/bin/env python3
"""
Laptop Self-Distilling QAT for TileLUT MoE (F3BM v1 2.01 b/w Teacher -> F3BM v2 1.01 b/w Student).
Runs 100% locally on Apple Silicon MPS (<1 GB peak RAM, zero HuggingFace downloads).

Per layer l = 0..47:
  1. Exact Attention forward on both Teacher H_t and Student H_s (shared 2.01 b/w Q/K/V/O).
  2. Exact Teacher MoE (2.01 b/w) forward -> target residual H_t_next.
  3. Stage 1: Activation-Weighted Re-Quantization using zero-cost `ix = 1 / rms(x)` + MPS K-Means
              for fresh 1-stage codebooks (cb0) & fresh uint8 indices (c0) + LSQ alpha_out.
  4. Stage 2: Error-Feedback Blockwise QAT via Adam on (g_cb, u_cb, d_cb, g_ao, u_ao, d_ao, post_norm)
              minimizing || (H_s_mid + MoE_student(H_s_mid)) - H_t_next ||^2 with split-pass exact autograd.
"""
import argparse, math, os, struct, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

def align64(x: int) -> int:
    return (x + 63) & ~63

def align16k(x: int) -> int:
    return (x + 16383) & ~16383

class F3BMFile:
    def __init__(self, path: str):
        self.path = path
        self.fh = open(path, "rb")
        self.size = os.path.getsize(path)
        hdr = self.fh.read(256)
        assert hdr[:4] == b"F3BM", f"Bad magic: {hdr[:4]}"
        u32 = struct.unpack_from("<15I", hdr, 4)
        (self.ver, self.nL, self.d, self.qOut, self.kvOut,
         self.nHeads, self.nKv, self.hd, self.nExp, self.topK,
         self.inter, self.V, self.normTopk, self.nRef, _) = u32
        self.ropeTheta, self.rmsEps = struct.unpack_from("<2f", hdr, 68)
        u64 = struct.unpack_from("<9Q", hdr, 80)
        (self.offEmbQ, self.offEmbSc, self.offLmQ, self.offLmSc,
         self.offFnorm, self.offVocab, self.offRef, self.offLayers, self.layerStride) = u64
        self.u64 = u64

        cur = 0
        def nxt(nb):
            nonlocal cur
            s = align64(cur); cur = s + nb; return s

        d, qOut, kvOut, hd, nExp, inter = self.d, self.qOut, self.kvOut, self.hd, self.nExp, self.inter
        self.oInNorm = nxt(d*4); self.oPostNorm = nxt(d*4); self.oQNorm = nxt(hd*4); self.oKNorm = nxt(hd*4)
        self.oRouter = nxt(nExp*d*2)
        self.oQCodes = nxt((d//32)*qOut*8);  self.oQCb = nxt(2*256*8*2); self.oQIx = nxt(d*2);    self.oQAo = nxt(qOut*2)
        self.oKCodes = nxt((d//32)*kvOut*8); self.oKCb = nxt(2*256*8*2); self.oKIx = nxt(d*2);    self.oKAo = nxt(kvOut*2)
        self.oVCodes = nxt((d//32)*kvOut*8); self.oVCb = nxt(2*256*8*2); self.oVIx = nxt(d*2);    self.oVAo = nxt(kvOut*2)
        self.oOCodes = nxt((qOut//32)*d*8);  self.oOCb = nxt(2*256*8*2); self.oOIx = nxt(qOut*2); self.oOAo = nxt(d*2)
        self.attnEnd = cur

        self.g_u2 = (d // 32) * inter
        self.d_u2 = (inter // 32) * d
        cb_cnt = 1 if self.ver == 2 else 2
        code_b = 4 if self.ver == 2 else 8
        self.oGCodes = nxt(nExp*self.g_u2*code_b); self.oGCb = nxt(cb_cnt*256*8*2); self.oGIx = nxt(d*2); self.oGAo = nxt(nExp*inter*2)
        self.oUCodes = nxt(nExp*self.g_u2*code_b); self.oUCb = nxt(cb_cnt*256*8*2); self.oUIx = nxt(d*2); self.oUAo = nxt(nExp*inter*2)
        self.oDnCodes = nxt(nExp*self.d_u2*code_b); self.oDnCb = nxt(nExp*cb_cnt*256*8*2); self.oDnIx = nxt(nExp*inter*2); self.oDnAo = nxt(nExp*d*2)

    def read_at(self, off: int, nb: int) -> bytes:
        self.fh.seek(off)
        return self.fh.read(nb)

    def read_layer_bytes(self, l: int) -> bytes:
        return self.read_at(self.offLayers + l * self.layerStride, self.layerStride)

    def embed_tokens(self, tok_ids: np.ndarray, device) -> torch.Tensor:
        # tok_ids: (B, S) int64
        flat = tok_ids.ravel()
        out = np.empty((len(flat), self.d), dtype=np.float32)
        d, ng = self.d, self.d // 32
        for i, tid in enumerate(flat):
            q_b = np.frombuffer(self.read_at(self.offEmbQ + int(tid) * d, d), dtype=np.int8).astype(np.float32)
            s_b = np.frombuffer(self.read_at(self.offEmbSc + int(tid) * ng * 2, ng * 2), dtype=np.float16).astype(np.float32)
            out[i] = (q_b.reshape(ng, 32) * s_b[:, None]).reshape(d)
        return torch.from_numpy(out.reshape(*tok_ids.shape, d)).to(device)

    def read_vocab(self):
        self.fh.seek(self.offVocab)
        vc = struct.unpack("<I", self.fh.read(4))[0]
        vocab = []
        for _ in range(vc):
            ln = struct.unpack("<H", self.fh.read(2))[0]
            vocab.append(self.fh.read(ln).decode("utf-8", errors="replace"))
        return vocab

    def read_ref(self):
        raw = self.read_at(self.offRef, self.nRef * 4 + self.V * 4)
        toks = np.frombuffer(raw[:self.nRef * 4], dtype=np.int32).copy()
        logits = np.frombuffer(raw[self.nRef * 4:], dtype=np.float32).copy()
        return toks, logits

    def compute_lm_logits(self, h_last: torch.Tensor) -> np.ndarray:
        # h_last: (d,) float32 on CPU/MPS
        fnorm = np.frombuffer(self.read_at(self.offFnorm, self.d * 4), dtype=np.float32)
        x = h_last.detach().cpu().numpy().astype(np.float32)
        x = x * (1.0 / math.sqrt(float(np.mean(x * x)) + self.rmsEps)) * fnorm
        # Chunked matvec over V=151936 on CPU/numpy (~80 ms)
        d, ng, V = self.d, self.d // 32, self.V
        out = np.empty(V, dtype=np.float32)
        blk = 8192
        x_g = x.reshape(ng, 32)
        for s in range(0, V, blk):
            e = min(s + blk, V)
            n = e - s
            q = np.frombuffer(self.read_at(self.offLmQ + s * d, n * d), dtype=np.int8).reshape(n, ng, 32).astype(np.float32)
            sc = np.frombuffer(self.read_at(self.offLmSc + s * ng * 2, n * ng * 2), dtype=np.float16).reshape(n, ng).astype(np.float32)
            out[s:e] = np.einsum("ngk,gk,ng->n", q, x_g, sc, optimize=True)
        return out

def rms_norm_t(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    inv = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x.float() * inv) * w.float()

def apply_rope_neox(x: torch.Tensor, rope_theta: float) -> torch.Tensor:
    # x: (B, S, H, hd)
    B, S, H, hd = x.shape
    half = hd // 2
    pos = torch.arange(S, device=x.device, dtype=torch.float32)
    i = torch.arange(half, device=x.device, dtype=torch.float32)
    inv_freq = torch.exp(-(2.0 * i / float(hd)) * math.log(rope_theta))
    ang = pos[:, None] * inv_freq[None, :]  # (S, half)
    c = torch.cos(ang)[None, :, None, :]
    s = torch.sin(ang)[None, :, None, :]
    x0, x1 = x[..., :half], x[..., half:]
    return torch.cat([x0 * c - x1 * s, x1 * c + x0 * s], dim=-1)

def dequant_2cb_dense(raw: memoryview, o_codes, o_cb, o_ix, o_ao, in_f, out_f, device) -> torch.Tensor:
    nc4 = in_f // 32
    codes = np.frombuffer(raw[o_codes : o_codes + nc4 * out_f * 8], dtype=np.uint8).reshape(nc4, out_f, 4, 2)
    cb = torch.from_numpy(np.frombuffer(raw[o_cb : o_cb + 2 * 256 * 8 * 2], dtype=np.float16).reshape(2, 256, 8).copy()).to(device=device, dtype=torch.float32)
    ix = torch.from_numpy(np.frombuffer(raw[o_ix : o_ix + in_f * 2], dtype=np.float16).copy()).to(device=device, dtype=torch.float32)
    ao = torch.from_numpy(np.frombuffer(raw[o_ao : o_ao + out_f * 2], dtype=np.float16).copy()).to(device=device, dtype=torch.float32)
    c_t = torch.from_numpy(np.ascontiguousarray(codes.transpose(1, 0, 2, 3).reshape(out_f, in_f // 8, 2))).to(device=device, dtype=torch.long)
    w = (cb[0][c_t[..., 0]] + cb[1][c_t[..., 1]]).reshape(out_f, in_f)
    return w * ao[:, None] * ix[None, :]

def run_attention_layer(h: torch.Tensor, raw: memoryview, m: F3BMFile, device) -> torch.Tensor:
    # h: (B, S, d) float32
    B, S, d = h.shape
    in_norm = torch.from_numpy(np.frombuffer(raw[m.oInNorm : m.oInNorm + d * 4], dtype=np.float32).copy()).to(device)
    q_norm  = torch.from_numpy(np.frombuffer(raw[m.oQNorm  : m.oQNorm  + m.hd * 4], dtype=np.float32).copy()).to(device)
    k_norm  = torch.from_numpy(np.frombuffer(raw[m.oKNorm  : m.oKNorm  + m.hd * 4], dtype=np.float32).copy()).to(device)
    x = rms_norm_t(h, in_norm, m.rmsEps)

    wq = dequant_2cb_dense(raw, m.oQCodes, m.oQCb, m.oQIx, m.oQAo, d, m.qOut, device)
    wk = dequant_2cb_dense(raw, m.oKCodes, m.oKCb, m.oKIx, m.oKAo, d, m.kvOut, device)
    wv = dequant_2cb_dense(raw, m.oVCodes, m.oVCb, m.oVIx, m.oVAo, d, m.kvOut, device)
    wo = dequant_2cb_dense(raw, m.oOCodes, m.oOCb, m.oOIx, m.oOAo, m.qOut, d, device)

    q = (x @ wq.t()).view(B, S, m.nHeads, m.hd)
    k = (x @ wk.t()).view(B, S, m.nKv, m.hd)
    v = (x @ wv.t()).view(B, S, m.nKv, m.hd)

    q = apply_rope_neox(rms_norm_t(q, q_norm, m.rmsEps), m.ropeTheta)
    k = apply_rope_neox(rms_norm_t(k, k_norm, m.rmsEps), m.ropeTheta)

    # Causal GQA
    rep = m.nHeads // m.nKv
    q_t = q.transpose(1, 2)                                     # (B, nHeads, S, hd)
    k_t = k.transpose(1, 2).repeat_interleave(rep, dim=1)       # (B, nHeads, S, hd)
    v_t = v.transpose(1, 2).repeat_interleave(rep, dim=1)       # (B, nHeads, S, hd)
    attn = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=(S > 1))
    o_in = attn.transpose(1, 2).contiguous().view(B, S, m.qOut)
    return h + (o_in @ wo.t())

def route_tokens(x_flat: torch.Tensor, router_w: torch.Tensor, top_k: int, norm_topk: int):
    # x_flat: (N, d), router_w: (nExp, d)
    logits = x_flat @ router_w.t()
    probs = F.softmax(logits, dim=-1)
    ewts, eids = torch.topk(probs, k=top_k, dim=-1)
    if norm_topk:
        ewts = ewts / ewts.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return eids, ewts  # (N, topK)

def run_teacher_moe_layer(h_mid: torch.Tensor, raw: memoryview, m: F3BMFile, device, record_hmid_rms: bool = False):
    B, S, d = h_mid.shape
    N = B * S
    post_norm = torch.from_numpy(np.frombuffer(raw[m.oPostNorm : m.oPostNorm + d * 4], dtype=np.float32).copy()).to(device)
    router_w  = torch.from_numpy(np.frombuffer(raw[m.oRouter : m.oRouter + m.nExp * d * 2], dtype=np.float16).reshape(m.nExp, d).copy()).to(device=device, dtype=torch.float32)

    x_flat = rms_norm_t(h_mid, post_norm, m.rmsEps).view(N, d)
    eids, ewts = route_tokens(x_flat, router_w, m.topK, m.normTopk)

    # Views on CPU for 128 experts (load each expert once onto MPS -> tiny memory!)
    g_codes = np.frombuffer(raw[m.oGCodes : m.oGCodes + m.nExp * m.g_u2 * 8], dtype=np.uint8).reshape(m.nExp, d // 32, m.inter, 4, 2)
    u_codes = np.frombuffer(raw[m.oUCodes : m.oUCodes + m.nExp * m.g_u2 * 8], dtype=np.uint8).reshape(m.nExp, d // 32, m.inter, 4, 2)
    d_codes = np.frombuffer(raw[m.oDnCodes : m.oDnCodes + m.nExp * m.d_u2 * 8], dtype=np.uint8).reshape(m.nExp, m.inter // 32, d, 4, 2)

    g_cb = torch.from_numpy(np.frombuffer(raw[m.oGCb : m.oGCb + 2*256*8*2], dtype=np.float16).reshape(2, 256, 8).copy()).to(device=device, dtype=torch.float32)
    u_cb = torch.from_numpy(np.frombuffer(raw[m.oUCb : m.oUCb + 2*256*8*2], dtype=np.float16).reshape(2, 256, 8).copy()).to(device=device, dtype=torch.float32)
    d_cb_all = np.frombuffer(raw[m.oDnCb : m.oDnCb + m.nExp*2*256*8*2], dtype=np.float16).reshape(m.nExp, 2, 256, 8)

    g_ix = torch.from_numpy(np.frombuffer(raw[m.oGIx : m.oGIx + d*2], dtype=np.float16).copy()).to(device=device, dtype=torch.float32)
    u_ix = torch.from_numpy(np.frombuffer(raw[m.oUIx : m.oUIx + d*2], dtype=np.float16).copy()).to(device=device, dtype=torch.float32)
    d_ix_all = np.frombuffer(raw[m.oDnIx : m.oDnIx + m.nExp*m.inter*2], dtype=np.float16).reshape(m.nExp, m.inter)

    g_ao_all = np.frombuffer(raw[m.oGAo : m.oGAo + m.nExp*m.inter*2], dtype=np.float16).reshape(m.nExp, m.inter)
    u_ao_all = np.frombuffer(raw[m.oUAo : m.oUAo + m.nExp*m.inter*2], dtype=np.float16).reshape(m.nExp, m.inter)
    d_ao_all = np.frombuffer(raw[m.oDnAo : m.oDnAo + m.nExp*d*2], dtype=np.float16).reshape(m.nExp, d)

    eids_cpu = eids.cpu().numpy()
    y_moe = torch.zeros((N, d), device=device, dtype=torch.float32)
    hmid_rms = np.ones((m.nExp, m.inter), dtype=np.float32) if record_hmid_rms else None

    for e in range(m.nExp):
        tok_idx, slot_idx = np.where(eids_cpu == e)
        if len(tok_idx) == 0:
            continue
        t_idx = torch.from_numpy(tok_idx).to(device=device, dtype=torch.long)
        w_e = ewts[t_idx, torch.from_numpy(slot_idx).to(device=device, dtype=torch.long)]
        xe = x_flat[t_idx]  # (cnt, d)

        cg = torch.from_numpy(np.ascontiguousarray(g_codes[e].transpose(1, 0, 2, 3).reshape(m.inter, d // 8, 2))).to(device=device, dtype=torch.long)
        cu = torch.from_numpy(np.ascontiguousarray(u_codes[e].transpose(1, 0, 2, 3).reshape(m.inter, d // 8, 2))).to(device=device, dtype=torch.long)
        cd = torch.from_numpy(np.ascontiguousarray(d_codes[e].transpose(1, 0, 2, 3).reshape(d, m.inter // 8, 2))).to(device=device, dtype=torch.long)

        gao = torch.from_numpy(g_ao_all[e].copy()).to(device=device, dtype=torch.float32)
        uao = torch.from_numpy(u_ao_all[e].copy()).to(device=device, dtype=torch.float32)
        dao = torch.from_numpy(d_ao_all[e].copy()).to(device=device, dtype=torch.float32)
        dcb = torch.from_numpy(d_cb_all[e].copy()).to(device=device, dtype=torch.float32)
        dix = torch.from_numpy(d_ix_all[e].copy()).to(device=device, dtype=torch.float32)

        wg = (g_cb[0][cg[..., 0]] + g_cb[1][cg[..., 1]]).reshape(m.inter, d) * gao[:, None]
        wu = (u_cb[0][cu[..., 0]] + u_cb[1][cu[..., 1]]).reshape(m.inter, d) * uao[:, None]
        wd = (dcb[0][cd[..., 0]] + dcb[1][cd[..., 1]]).reshape(d, m.inter) * dao[:, None]

        hm = F.silu((xe * g_ix) @ wg.t()) * ((xe * u_ix) @ wu.t())
        if record_hmid_rms and len(tok_idx) >= 4:
            hmid_rms[e] = torch.sqrt(hm.pow(2).mean(dim=0) + 1e-6).cpu().numpy()
        ye = (hm * dix) @ wd.t()
        y_moe.index_add_(0, t_idx, ye * w_e[:, None])

    return h_mid + y_moe.view(B, S, d), hmid_rms

def kmeans_8d_mps(vecs: torch.Tensor, k: int = 256, iters: int = 12, init_cb: torch.Tensor = None) -> torch.Tensor:
    # vecs: (M, 8) float32 on MPS
    M = vecs.shape[0]
    if init_cb is not None:
        cb = init_cb.clone().to(vecs.device, dtype=torch.float32)
    else:
        perm = torch.randperm(M, device=vecs.device)[:k]
        cb = vecs[perm].clone()
    v2 = (vecs * vecs).sum(dim=1, keepdim=True)
    for _ in range(iters):
        c2 = (cb * cb).sum(dim=1).unsqueeze(0)
        d2 = v2 + c2 - 2.0 * (vecs @ cb.t())
        idx = torch.argmin(d2, dim=1)
        new_cb = torch.zeros_like(cb)
        cnt = torch.zeros(k, device=vecs.device, dtype=torch.float32)
        new_cb.index_add_(0, idx, vecs)
        cnt.index_add_(0, idx, torch.ones(M, device=vecs.device, dtype=torch.float32))
        alive = cnt > 0
        cb[alive] = new_cb[alive] / cnt[alive].unsqueeze(1)
    return cb

def assign_8d_mps(vecs: torch.Tensor, cb: torch.Tensor, chunk: int = 131072) -> torch.Tensor:
    # vecs: (M, 8) float32 on MPS -> returns (M,) int64
    M = vecs.shape[0]
    out = torch.empty(M, device=vecs.device, dtype=torch.long)
    c2 = (cb * cb).sum(dim=1).unsqueeze(0)
    cb_t = cb.t().contiguous()
    for s in range(0, M, chunk):
        e = min(s + chunk, M)
        v = vecs[s:e]
        d2 = c2 - 2.0 * (v @ cb_t)  # v^2 is constant across k!
        out[s:e] = torch.argmin(d2, dim=1)
    return out

def requant_shared_gu_1cb(raw: memoryview, m: F3BMFile, is_up: bool, s_in: torch.Tensor, device):
    """
    Activation-weighted 1-cb re-quantization for Gate or Up across all 128 experts.
    Absorbs s_in = rms(x) into ix = 1/s_in so outlier channels get high VQ resolution.
    Returns: c0_all (nExp, inter, nc) uint8 on CPU, cb0 (256, 8) f32 MPS, ix (d,) f32 MPS, ao (nExp, inter) f32 MPS
    """
    d, nExp, inter, nc = m.d, m.nExp, m.inter, m.d // 8
    o_codes = m.oUCodes if is_up else m.oGCodes
    o_cb = m.oUCb if is_up else m.oGCb
    o_ix = m.oUIx if is_up else m.oGIx
    o_ao = m.oUAo if is_up else m.oGAo

    codes2 = np.frombuffer(raw[o_codes : o_codes + nExp * m.g_u2 * 8], dtype=np.uint8).reshape(nExp, d // 32, inter, 4, 2)
    cb2 = torch.from_numpy(np.frombuffer(raw[o_cb : o_cb + 2*256*8*2], dtype=np.float16).reshape(2, 256, 8).copy()).to(device=device, dtype=torch.float32)
    old_ix = torch.from_numpy(np.frombuffer(raw[o_ix : o_ix + d*2], dtype=np.float16).copy()).to(device=device, dtype=torch.float32)
    old_ao = np.frombuffer(raw[o_ao : o_ao + nExp*inter*2], dtype=np.float16).reshape(nExp, inter)

    # Safe relative activation scaling: clamp s_in to [0.08, 12.0] * median so FP16 ix/ao never overflow
    med = torch.median(s_in).clamp_min(1e-4)
    s_eff = (s_in / med).clamp(0.08, 12.0)
    new_ix = (1.0 / s_eff).to(torch.float16).to(torch.float32)
    scale_ratio = old_ix / new_ix  # W_tilde = W_teacher / new_ix = (cb_sum * old_ao) * (old_ix / new_ix)

    # Pass 1: Gather 256K activation-scaled chunks across all 128 experts to train fresh 1-stage cb0
    samples = []
    per_exp = 2048
    for e in range(nExp):
        c_e = torch.from_numpy(np.ascontiguousarray(codes2[e].transpose(1, 0, 2, 3).reshape(inter, nc, 2))).to(device=device, dtype=torch.long)
        ao_e = torch.from_numpy(old_ao[e].copy()).to(device=device, dtype=torch.float32)
        w_t = (cb2[0][c_e[..., 0]] + cb2[1][c_e[..., 1]]).reshape(inter, d) * ao_e[:, None] * scale_ratio[None, :]
        row_s = torch.sqrt(w_t.pow(2).mean(dim=1, keepdim=True) + 1e-10)
        u_e = (w_t / row_s).reshape(inter * nc, 8)
        pick = torch.randint(0, inter * nc, (per_exp,), device=device)
        samples.append(u_e[pick])
    sample_mat = torch.cat(samples, dim=0)
    cb0 = kmeans_8d_mps(sample_mat, k=256, iters=16, init_cb=cb2[0])

    # Pass 2: Assign fresh optimal c0 for all 128 experts + accumulate exact centroid polish & LSQ ao
    c0_all = np.empty((nExp, inter, nc), dtype=np.uint8)
    new_ao = torch.empty((nExp, inter), device=device, dtype=torch.float32)
    cb_sum = torch.zeros_like(cb0)
    cb_cnt = torch.zeros(256, device=device, dtype=torch.float32)

    for e in range(nExp):
        c_e = torch.from_numpy(np.ascontiguousarray(codes2[e].transpose(1, 0, 2, 3).reshape(inter, nc, 2))).to(device=device, dtype=torch.long)
        ao_e = torch.from_numpy(old_ao[e].copy()).to(device=device, dtype=torch.float32)
        w_t = (cb2[0][c_e[..., 0]] + cb2[1][c_e[..., 1]]).reshape(inter, d) * ao_e[:, None] * scale_ratio[None, :]
        row_s = torch.sqrt(w_t.pow(2).mean(dim=1, keepdim=True) + 1e-10)
        u_e = (w_t / row_s).reshape(inter * nc, 8)
        idx = assign_8d_mps(u_e, cb0)
        cb_sum.index_add_(0, idx, u_e)
        cb_cnt.index_add_(0, idx, torch.ones(inter * nc, device=device, dtype=torch.float32))
        c0_all[e] = idx.reshape(inter, nc).to(torch.uint8).cpu().numpy()

    alive = cb_cnt > 0
    cb0[alive] = cb_sum[alive] / cb_cnt[alive].unsqueeze(1)
    cb0 = cb0.to(torch.float16).to(torch.float32)

    # Pass 3: Re-assign with polished cb0 + compute exact LSQ ao per row
    cos_num = 0.0; cos_den_a = 0.0; cos_den_b = 0.0
    for e in range(nExp):
        c_e = torch.from_numpy(np.ascontiguousarray(codes2[e].transpose(1, 0, 2, 3).reshape(inter, nc, 2))).to(device=device, dtype=torch.long)
        ao_e = torch.from_numpy(old_ao[e].copy()).to(device=device, dtype=torch.float32)
        w_t = (cb2[0][c_e[..., 0]] + cb2[1][c_e[..., 1]]).reshape(inter, d) * ao_e[:, None] * scale_ratio[None, :]
        row_s = torch.sqrt(w_t.pow(2).mean(dim=1, keepdim=True) + 1e-10)
        u_e = (w_t / row_s).reshape(inter * nc, 8)
        idx = assign_8d_mps(u_e, cb0)
        c0_all[e] = idx.reshape(inter, nc).to(torch.uint8).cpu().numpy()
        w_q = cb0[idx].reshape(inter, d)
        uv = (w_t * w_q).sum(dim=1)
        vv = (w_q * w_q).sum(dim=1).clamp_min(1e-12)
        ao_opt = uv / vv
        new_ao[e] = ao_opt
        w_rec = w_q * ao_opt[:, None]
        cos_num += float((w_t * w_rec).sum().item())
        cos_den_a += float((w_t * w_t).sum().item())
        cos_den_b += float((w_rec * w_rec).sum().item())

    cos_aw = cos_num / math.sqrt(max(cos_den_a * cos_den_b, 1e-12))
    return c0_all, cb0, new_ix, new_ao, cos_aw

def requant_per_expert_down_1cb(raw: memoryview, m: F3BMFile, hmid_rms: np.ndarray, device):
    """
    Per-expert activation-weighted 1-cb re-quantization for Down_proj.
    Each expert has its own 256-centroid codebook + its own `d_ix[e] = 1 / rms(h_mid[e])`.
    """
    d, nExp, inter, nc = m.d, m.nExp, m.inter, m.inter // 8
    codes2 = np.frombuffer(raw[m.oDnCodes : m.oDnCodes + nExp * m.d_u2 * 8], dtype=np.uint8).reshape(nExp, inter // 32, d, 4, 2)
    cb2_all = np.frombuffer(raw[m.oDnCb : m.oDnCb + nExp*2*256*8*2], dtype=np.float16).reshape(nExp, 2, 256, 8)
    old_ix_all = np.frombuffer(raw[m.oDnIx : m.oDnIx + nExp*inter*2], dtype=np.float16).reshape(nExp, inter)
    old_ao_all = np.frombuffer(raw[m.oDnAo : m.oDnAo + nExp*d*2], dtype=np.float16).reshape(nExp, d)

    c0_all = np.empty((nExp, d, nc), dtype=np.uint8)
    cb0_all = torch.empty((nExp, 256, 8), device=device, dtype=torch.float32)
    new_ix_all = torch.empty((nExp, inter), device=device, dtype=torch.float32)
    new_ao_all = torch.empty((nExp, d), device=device, dtype=torch.float32)

    cos_num = 0.0; cos_den_a = 0.0; cos_den_b = 0.0
    for e in range(nExp):
        c_e = torch.from_numpy(np.ascontiguousarray(codes2[e].transpose(1, 0, 2, 3).reshape(d, nc, 2))).to(device=device, dtype=torch.long)
        cb2 = torch.from_numpy(cb2_all[e].copy()).to(device=device, dtype=torch.float32)
        old_ix = torch.from_numpy(old_ix_all[e].copy()).to(device=device, dtype=torch.float32)
        ao_e = torch.from_numpy(old_ao_all[e].copy()).to(device=device, dtype=torch.float32)

        s_e = torch.from_numpy(hmid_rms[e].copy()).to(device=device, dtype=torch.float32)
        med = torch.median(s_e).clamp_min(1e-4)
        s_eff = (s_e / med).clamp(0.1, 10.0)
        new_ix = (1.0 / s_eff).to(torch.float16).to(torch.float32)
        scale_ratio = old_ix / new_ix

        w_t = (cb2[0][c_e[..., 0]] + cb2[1][c_e[..., 1]]).reshape(d, inter) * ao_e[:, None] * scale_ratio[None, :]
        row_s = torch.sqrt(w_t.pow(2).mean(dim=1, keepdim=True) + 1e-10)
        u_e = (w_t / row_s).reshape(d * nc, 8)

        # Subsample 32K of 196K chunks for fast 10-iter K-means, then full assign + 1 exact polish
        pick = torch.randint(0, d * nc, (32768,), device=device)
        cb0 = kmeans_8d_mps(u_e[pick], k=256, iters=10, init_cb=cb2[0])
        idx = assign_8d_mps(u_e, cb0, chunk=262144)
        cb_sum = torch.zeros_like(cb0)
        cb_cnt = torch.zeros(256, device=device, dtype=torch.float32)
        cb_sum.index_add_(0, idx, u_e)
        cb_cnt.index_add_(0, idx, torch.ones(d * nc, device=device, dtype=torch.float32))
        alive = cb_cnt > 0
        cb0[alive] = cb_sum[alive] / cb_cnt[alive].unsqueeze(1)
        cb0 = cb0.to(torch.float16).to(torch.float32)

        idx = assign_8d_mps(u_e, cb0, chunk=262144)
        w_q = cb0[idx].reshape(d, inter)
        uv = (w_t * w_q).sum(dim=1)
        vv = (w_q * w_q).sum(dim=1).clamp_min(1e-12)
        ao_opt = uv / vv

        c0_all[e] = idx.reshape(d, nc).to(torch.uint8).cpu().numpy()
        cb0_all[e] = cb0
        new_ix_all[e] = new_ix
        new_ao_all[e] = ao_opt

        w_rec = w_q * ao_opt[:, None]
        cos_num += float((w_t * w_rec).sum().item())
        cos_den_a += float((w_t * w_t).sum().item())
        cos_den_b += float((w_rec * w_rec).sum().item())

    cos_aw = cos_num / math.sqrt(max(cos_den_a * cos_den_b, 1e-12))
    return c0_all, cb0_all, new_ix_all, new_ao_all, cos_aw

def blockwise_qat_layer(
    h_s_mid: torch.Tensor, h_t_next: torch.Tensor,
    post_norm_init: torch.Tensor, router_w: torch.Tensor,
    c_g_cpu: np.ndarray, c_u_cpu: np.ndarray, c_d_cpu: np.ndarray,
    g_cb_i: torch.Tensor, u_cb_i: torch.Tensor, d_cb_i: torch.Tensor,
    g_ix: torch.Tensor, u_ix: torch.Tensor, d_ix: torch.Tensor,
    g_ao_i: torch.Tensor, u_ao_i: torch.Tensor, d_ao_i: torch.Tensor,
    m: F3BMFile, steps: int, lr: float, device
):
    """
    Exact split-pass error-feedback Blockwise QAT on MPS (<300 MB RAM).
    Optimizes (g_cb, u_cb, d_cb, g_ao, u_ao, d_ao, post_norm) to minimize:
        || (h_s_mid + MoE_student(h_s_mid)) - h_t_next ||^2 / || y_target ||^2
    """
    B, S, d = h_s_mid.shape
    N = B * S
    h_s_flat = h_s_mid.view(N, d)
    y_target = (h_t_next - h_s_mid).view(N, d)
    target_energy = y_target.pow(2).sum().clamp_min(1e-8)

    # Fix routing on initial student post_norm (router is frozen) -> avoids discrete top-k jitter
    with torch.no_grad():
        x_init = rms_norm_t(h_s_flat, post_norm_init, m.rmsEps)
        eids, ewts = route_tokens(x_init, router_w, m.topK, m.normTopk)
        eids_cpu = eids.cpu().numpy()
        active_experts = []
        for e in range(m.nExp):
            tok_idx, slot_idx = np.where(eids_cpu == e)
            if len(tok_idx) > 0:
                t_idx = torch.from_numpy(tok_idx).to(device=device, dtype=torch.long)
                w_e = ewts[t_idx, torch.from_numpy(slot_idx).to(device=device, dtype=torch.long)]
                active_experts.append((e, t_idx, w_e))

    # Keep uint8 codes on MPS (only 75 MB total!)
    c_g_dev = torch.from_numpy(c_g_cpu).to(device=device, dtype=torch.uint8)
    c_u_dev = torch.from_numpy(c_u_cpu).to(device=device, dtype=torch.uint8)
    c_d_dev = torch.from_numpy(c_d_cpu).to(device=device, dtype=torch.uint8)

    g_cb = g_cb_i.clone().detach().requires_grad_(True)
    u_cb = u_cb_i.clone().detach().requires_grad_(True)
    d_cb = d_cb_i.clone().detach().requires_grad_(True)
    g_ao = g_ao_i.clone().detach().requires_grad_(True)
    u_ao = u_ao_i.clone().detach().requires_grad_(True)
    d_ao = d_ao_i.clone().detach().requires_grad_(True)
    post_norm = post_norm_init.clone().detach().requires_grad_(True)

    opt = torch.optim.Adam([
        {"params": [g_cb, u_cb, d_cb], "lr": lr},
        {"params": [g_ao, u_ao, d_ao], "lr": lr * 0.5},
        {"params": [post_norm],        "lr": lr * 0.25},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)

    rel_mse_start = None
    rel_mse_end = None

    for step in range(steps):
        opt.zero_grad(set_to_none=True)

        # Pass 1 (no_grad): compute full MoE output & exact residual gradient grad_y
        with torch.no_grad():
            x_m = rms_norm_t(h_s_flat, post_norm, m.rmsEps)
            y_pred = torch.zeros((N, d), device=device, dtype=torch.float32)
            for e, t_idx, w_e in active_experts:
                xe = x_m[t_idx]
                wg = g_cb[c_g_dev[e].long()].reshape(m.inter, d) * g_ao[e].unsqueeze(1)
                wu = u_cb[c_u_dev[e].long()].reshape(m.inter, d) * u_ao[e].unsqueeze(1)
                wd = d_cb[e][c_d_dev[e].long()].reshape(d, m.inter) * d_ao[e].unsqueeze(1)
                hm = F.silu((xe * g_ix) @ wg.t()) * ((xe * u_ix) @ wu.t())
                ye = (hm * d_ix[e]) @ wd.t()
                y_pred.index_add_(0, t_idx, ye * w_e.unsqueeze(1))
            err = y_pred - y_target
            rel_mse = float((err.pow(2).sum() / target_energy).item())
            if step == 0:
                rel_mse_start = rel_mse
            rel_mse_end = rel_mse
            grad_y = (2.0 / target_energy) * err  # exact d(rel_mse)/d(y_pred)

        # Pass 2: split-pass exact autograd (1 expert at a time -> <20 MB peak autograd graph!)
        x_m_g = rms_norm_t(h_s_flat, post_norm, m.rmsEps)
        grad_xm = torch.zeros_like(x_m_g)
        for e, t_idx, w_e in active_experts:
            xe = x_m_g[t_idx].detach().requires_grad_(True)
            hot = (t_idx.numel() >= 16)
            gao_e = g_ao[e] if hot else g_ao[e].detach()
            uao_e = u_ao[e] if hot else u_ao[e].detach()
            dao_e = d_ao[e] if hot else d_ao[e].detach()
            dcb_e = d_cb[e] if hot else d_cb[e].detach()
            wg = g_cb[c_g_dev[e].long()].reshape(m.inter, d) * gao_e.unsqueeze(1)
            wu = u_cb[c_u_dev[e].long()].reshape(m.inter, d) * uao_e.unsqueeze(1)
            wd = dcb_e[c_d_dev[e].long()].reshape(d, m.inter) * dao_e.unsqueeze(1)
            hm = F.silu((xe * g_ix) @ wg.t()) * ((xe * u_ix) @ wu.t())
            ye = (hm * d_ix[e]) @ wd.t()
            surr = (ye * grad_y[t_idx] * w_e.unsqueeze(1)).sum()
            surr.backward()
            grad_xm.index_add_(0, t_idx, xe.grad)

        # Trust-region L2 anchor (keeps cold/moderate experts & post_norm close to Stage-1 LSQ)
        anchor = 1e-3 * ((d_cb - d_cb_i).pow(2).mean() + (g_ao - g_ao_i).pow(2).mean() +
                         (u_ao - u_ao_i).pow(2).mean() + (d_ao - d_ao_i).pow(2).mean() +
                         (post_norm - post_norm_init).pow(2).mean())
        ((x_m_g * grad_xm).sum() + anchor).backward()

        torch.nn.utils.clip_grad_norm_([g_cb, u_cb, d_cb, g_ao, u_ao, d_ao, post_norm], max_norm=2.0)
        opt.step()
        sched.step()

    # Final forward with FP16-rounded weights so next layer sees EXACT student hidden states!
    with torch.no_grad():
        g_cb_q = g_cb.to(torch.float16).to(torch.float32)
        u_cb_q = u_cb.to(torch.float16).to(torch.float32)
        d_cb_q = d_cb.to(torch.float16).to(torch.float32)
        g_ao_q = g_ao.to(torch.float16).to(torch.float32)
        u_ao_q = u_ao.to(torch.float16).to(torch.float32)
        d_ao_q = d_ao.to(torch.float16).to(torch.float32)
        pn_q = post_norm.detach()

        x_m = rms_norm_t(h_s_flat, pn_q, m.rmsEps)
        eids_f, ewts_f = route_tokens(x_m, router_w, m.topK, m.normTopk)
        eids_f_cpu = eids_f.cpu().numpy()
        y_final = torch.zeros((N, d), device=device, dtype=torch.float32)
        for e in range(m.nExp):
            tok_idx, slot_idx = np.where(eids_f_cpu == e)
            if len(tok_idx) == 0:
                continue
            t_idx = torch.from_numpy(tok_idx).to(device=device, dtype=torch.long)
            w_e = ewts_f[t_idx, torch.from_numpy(slot_idx).to(device=device, dtype=torch.long)]
            xe = x_m[t_idx]
            wg = g_cb_q[c_g_dev[e].long()].reshape(m.inter, d) * g_ao_q[e].unsqueeze(1)
            wu = u_cb_q[c_u_dev[e].long()].reshape(m.inter, d) * u_ao_q[e].unsqueeze(1)
            wd = d_cb_q[e][c_d_dev[e].long()].reshape(d, m.inter) * d_ao_q[e].unsqueeze(1)
            hm = F.silu((xe * g_ix) @ wg.t()) * ((xe * u_ix) @ wu.t())
            ye = (hm * d_ix[e]) @ wd.t()
            y_final.index_add_(0, t_idx, ye * w_e.unsqueeze(1))
        h_s_next = h_s_mid + y_final.view(B, S, d)
        final_rel_mse = float(((y_final - y_target).pow(2).sum() / target_energy).item())
        h_cos = float(F.cosine_similarity(h_s_next.view(-1), h_t_next.view(-1), dim=0).item())

    return (h_s_next, g_cb_q, u_cb_q, d_cb_q, g_ao_q, u_ao_q, d_ao_q, pn_q,
            rel_mse_start, final_rel_mse, h_cos)

def pack_1cb_codes(c0_e_r_nc: np.ndarray) -> bytes:
    # Input: (nExp, out_f, nc) uint8 -> F3BM v2 layout: (nExp, nc4, out_f, 4) uint8
    nExp, out_f, nc = c0_e_r_nc.shape
    return np.ascontiguousarray(c0_e_r_nc.reshape(nExp, out_f, nc // 4, 4).transpose(0, 2, 1, 3)).tobytes()

def build_calibration_tokens(m: F3BMFile, n_seq: int = 16, seq_len: int = 128) -> np.ndarray:
    """
    Build diverse real Qwen3 token sequences (code, chat, JSON, math, technical prose)
    using exact greedy longest-match against the .f3bm embedded vocabulary (zero external deps).
    """
    vocab = m.read_vocab()
    tok_to_id = {s: i for i, s in enumerate(vocab) if s}
    max_tok_len = max((len(s) for s in vocab[:151643]), default=16)
    IM_START = tok_to_id.get("<|im_start|>", 151644)
    IM_END   = tok_to_id.get("<|im_end|>", 151645)

    def encode_greedy(text: str):
        ids = []
        i, n = 0, len(text)
        while i < n:
            matched = None
            for ln in range(min(max_tok_len, n - i), 0, -1):
                sub = text[i : i + ln]
                tid = tok_to_id.get(sub)
                if tid is not None:
                    matched = tid
                    i += ln
                    break
            if matched is None:
                # Fallback to single UTF-8 byte token if present
                b = text[i].encode("utf-8")
                tid = tok_to_id.get(text[i], 0)
                ids.append(tid)
                i += 1
            else:
                ids.append(matched)
        return ids

    snippets = [
        "Write a Python function merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]] that sorts and merges overlapping intervals cleanly.\n```python\nfrom typing import List, Tuple\n\ndef merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:\n    if not intervals:\n        return []\n    intervals.sort(key=lambda x: x[0])\n    merged = [intervals[0]]\n    for start, end in intervals[1:]:\n        if start <= merged[-1][1]:\n            merged[-1] = (merged[-1][0], max(merged[-1][1], end))\n        else:\n            merged.append((start, end))\n    return merged\n```",
        "Explain how Mixture-of-Experts routing works in Qwen3-30B-A3B. Each transformer layer has 128 experts and a linear router that projects the 2048-dimensional hidden state to 128 logits, applies softmax, selects the top-8 experts, and renormalizes their weights to sum to one.",
        "Implement binary search and quicksort in Python with full type annotations, docstrings, and edge-case handling for empty lists and duplicate values.\n```python\ndef binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        elif nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```",
        '{"role": "assistant", "tool_calls": [{"id": "call_01", "type": "function", "function": {"name": "read_file", "arguments": "{\\"path\\": \\"src/main.rs\\", \\"start_line\\": 1, \\"end_line\\": 80}"}}]}\nThe function parses command-line arguments, opens the memory-mapped weight file, checks the magic header, and initializes Metal compute pipelines.',
        "Solve step by step: A train travels 240 km at 80 km/h and then 180 km at 60 km/h. What is its average speed? Total distance is 240 + 180 = 420 km. First leg takes 240 / 80 = 3 hours. Second leg takes 180 / 60 = 3 hours. Total time is 6 hours. Average speed = 420 / 6 = 70 km/h.",
        "In Apple Silicon Metal compute shaders, a simdgroup contains 32 threads executing in lockstep. Using simd_sum and simd_max avoids threadgroup memory barriers for reductions within 32 lanes, while 8x8 simdgroup_half8x8 matrix multiply-accumulate instructions saturate the AMX/GPU matrix units.",
        "Write a SQL query to find the top 5 customers by total revenue in 2026 who placed at least 3 completed orders.\n```sql\nSELECT c.customer_id, c.name, COUNT(o.order_id) AS order_count, SUM(o.total_amount) AS revenue\nFROM customers c\nJOIN orders o ON c.customer_id = o.customer_id\nWHERE o.status = 'completed' AND o.created_at >= '2026-01-01'\nGROUP BY c.customer_id, c.name\nHAVING COUNT(o.order_id) >= 3\nORDER BY revenue DESC\nLIMIT 5;\n```",
        "HTTP/2 multiplexes multiple request and response streams over a single TCP connection using binary framing, header compression via HPACK, and flow control windows. Unlike HTTP/1.1 pipelining, it avoids application-layer head-of-line blocking, though TCP packet loss still stalls all streams until retransmission.",
    ]

    # Also harvest real code/docs from local repo files to ensure wide vocabulary & expert coverage
    for fp in ["README.md", "tools/repack_1cb.py", "lut/engines/flash3b_lut_moe_engine.swift"]:
        p = Path(fp)
        if p.exists():
            txt = p.read_text(errors="ignore")
            step_sz = max(len(txt) // 6, 800)
            for off in range(0, min(len(txt), step_sz * 6), step_sz):
                snippets.append(txt[off : off + 700])

    # Format as Qwen3 chat + raw code blocks and pack into (n_seq, seq_len)
    all_seqs = []
    idx = 0
    while len(all_seqs) < n_seq:
        sn = snippets[idx % len(snippets)]
        if idx % 2 == 0:
            toks = [IM_START] + encode_greedy("user\n" + sn[:220]) + [IM_END] + encode_greedy("\n") + [IM_START] + encode_greedy("assistant\n" + sn) + [IM_END]
        else:
            toks = encode_greedy(sn + "\n" + snippets[(idx + 3) % len(snippets)])
        while len(toks) < seq_len:
            toks = toks + encode_greedy("\n" + snippets[(idx + 5) % len(snippets)])
        all_seqs.append(toks[:seq_len])
        idx += 1

    return np.array(all_seqs, dtype=np.int64)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("teacher_v1", help="Input F3BM v1 (2.01 b/w) teacher file")
    ap.add_argument("dst_v2", help="Output F3BM v2 (1.01 b/w QAT) student file")
    ap.add_argument("--verify_teacher", action="store_true", help="Verify PyTorch MPS teacher forward pass vs embedded offRef logits and exit")
    ap.add_argument("--n_seq", type=int, default=16, help="Number of calibration sequences (default: 16)")
    ap.add_argument("--seq_len", type=int, default=128, help="Tokens per calibration sequence (default: 128 -> 2048 total)")
    ap.add_argument("--steps", type=int, default=20, help="Adam QAT steps per layer (default: 20)")
    ap.add_argument("--lr", type=float, default=3e-3, help="Adam learning rate (default: 3e-3)")
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    m = F3BMFile(args.teacher_v1)
    assert m.ver == 1, f"Teacher must be F3BM v1, got v{m.ver}"
    print(f"Laptop Self-Distilling QAT | Device: {device} | Teacher: {args.teacher_v1} ({m.nL}L d={m.d} E={m.nExp} top-{m.topK})")

    if args.verify_teacher:
        t0 = time.time()
        ref_toks, ref_logits = m.read_ref()
        print(f"  Verifying PyTorch MPS teacher on nRef={m.nRef} tokens: {ref_toks.tolist()} ...")
        with torch.no_grad():
            h = m.embed_tokens(ref_toks.reshape(1, -1), device)
            for l in range(m.nL):
                raw = memoryview(m.read_layer_bytes(l))
                h = run_attention_layer(h, raw, m, device)
                h, _ = run_teacher_moe_layer(h, raw, m, device, record_hmid_rms=False)
            logits = m.compute_lm_logits(h[0, -1])
        cos = float(np.dot(logits, ref_logits) / (np.linalg.norm(logits) * np.linalg.norm(ref_logits) + 1e-12))
        top1_ok = int(np.argmax(logits)) == int(np.argmax(ref_logits))
        top5_ref = set(np.argsort(ref_logits)[-5:].tolist())
        top5_got = set(np.argsort(logits)[-5:].tolist())
        print(f"  TEACHER VERIFY ({time.time()-t0:.1f}s): Cosine={cos:.6f} | MeanErr={np.mean(np.abs(logits-ref_logits)):.5f} | "
              f"Top-1={'PASS' if top1_ok else 'DIFF'} ({np.argmax(logits)} vs {np.argmax(ref_logits)}) | Top-5={len(top5_ref & top5_got)}/5")
        return

    # Compute F3BM v2 intra-layer offsets
    cur2 = m.attnEnd
    def nxt2(nb):
        nonlocal cur2
        s = align64(cur2); cur2 = s + nb; return s
    oGCodes2 = nxt2(m.nExp*m.g_u2*4); oGCb2 = nxt2(256*8*2); oGIx2 = nxt2(m.d*2); oGAo2 = nxt2(m.nExp*m.inter*2)
    oUCodes2 = nxt2(m.nExp*m.g_u2*4); oUCb2 = nxt2(256*8*2); oUIx2 = nxt2(m.d*2); oUAo2 = nxt2(m.nExp*m.inter*2)
    oDnCodes2 = nxt2(m.nExp*m.d_u2*4); oDnCb2 = nxt2(m.nExp*256*8*2); oDnIx2 = nxt2(m.nExp*m.inter*2); oDnAo2 = nxt2(m.nExp*m.d*2)
    layerStrideV2 = align16k(cur2)

    layersEndV1 = m.offLayers + m.nL * m.layerStride
    layersEndV2 = m.offLayers + m.nL * layerStrideV2
    tailBytes = m.size - layersEndV1
    delta = layersEndV2 - layersEndV1

    print(f"  Building calibration corpus ({args.n_seq} x {args.seq_len} = {args.n_seq*args.seq_len} tokens)...")
    calib_ids = build_calibration_tokens(m, args.n_seq, args.seq_len)
    vocab_chk = m.read_vocab()
    sample_txt = "".join(vocab_chk[t] for t in calib_ids[0, :36] if t < len(vocab_chk))
    print(f"  Calib[0] preview: {sample_txt!r}", flush=True)
    H_t = m.embed_tokens(calib_ids, device)
    H_s = H_t.clone()

    t_all = time.time()
    with open(args.dst_v2, "wb") as fout:
        # Write v2 header
        fout.write(m.read_at(0, m.offLayers))
        fout.seek(4)
        fout.write(struct.pack("<I", 2))
        new_u64 = [m.u64[i] + delta if m.u64[i] >= layersEndV1 else m.u64[i] for i in range(7)] + [m.offLayers, layerStrideV2]
        fout.seek(80)
        fout.write(struct.pack("<9Q", *new_u64))
        fout.seek(m.offLayers)

        for l in range(m.nL):
            tl = time.time()
            raw_bytes = m.read_layer_bytes(l)
            raw = memoryview(raw_bytes)

            with torch.no_grad():
                H_t_mid = run_attention_layer(H_t, raw, m, device)
                H_s_mid = run_attention_layer(H_s, raw, m, device)
                H_t_next, hmid_rms = run_teacher_moe_layer(H_t_mid, raw, m, device, record_hmid_rms=True)

                post_norm = torch.from_numpy(np.frombuffer(raw[m.oPostNorm : m.oPostNorm + m.d * 4], dtype=np.float32).copy()).to(device)
                router_w  = torch.from_numpy(np.frombuffer(raw[m.oRouter : m.oRouter + m.nExp * m.d * 2], dtype=np.float16).reshape(m.nExp, m.d).copy()).to(device=device, dtype=torch.float32)

                x_s = rms_norm_t(H_s_mid, post_norm, m.rmsEps).view(-1, m.d)
                s_in = torch.sqrt(x_s.pow(2).mean(dim=0) + 1e-6)

                # Stage 1: Activation-Weighted 1-cb Re-Quantization (fresh ix, cb0, c0, ao)
                c_g, g_cb, g_ix, g_ao, cos_g = requant_shared_gu_1cb(raw, m, False, s_in, device)
                c_u, u_cb, u_ix, u_ao, cos_u = requant_shared_gu_1cb(raw, m, True,  s_in, device)
                c_d, d_cb, d_ix, d_ao, cos_d = requant_per_expert_down_1cb(raw, m, hmid_rms, device)

            # Stage 2: Error-Feedback Blockwise QAT on MPS
            (H_s_next, g_cb_q, u_cb_q, d_cb_q, g_ao_q, u_ao_q, d_ao_q, pn_q,
             mse0, mse1, h_cos) = blockwise_qat_layer(
                H_s_mid, H_t_next, post_norm, router_w,
                c_g, c_u, c_d, g_cb, u_cb, d_cb, g_ix, u_ix, d_ix, g_ao, u_ao, d_ao,
                m, args.steps, args.lr, device
            )

            # Pack F3BM v2 layer
            out = bytearray(layerStrideV2)
            out[:m.attnEnd] = raw[:m.attnEnd]
            out[m.oPostNorm : m.oPostNorm + m.d * 4] = pn_q.cpu().numpy().astype(np.float32).tobytes()

            out[oGCodes2 : oGCodes2 + m.nExp*m.g_u2*4] = pack_1cb_codes(c_g)
            out[oGCb2    : oGCb2    + 256*8*2]         = g_cb_q.cpu().numpy().astype(np.float16).tobytes()
            out[oGIx2    : oGIx2    + m.d*2]           = g_ix.cpu().numpy().astype(np.float16).tobytes()
            out[oGAo2    : oGAo2    + m.nExp*m.inter*2]= g_ao_q.cpu().numpy().astype(np.float16).tobytes()

            out[oUCodes2 : oUCodes2 + m.nExp*m.g_u2*4] = pack_1cb_codes(c_u)
            out[oUCb2    : oUCb2    + 256*8*2]         = u_cb_q.cpu().numpy().astype(np.float16).tobytes()
            out[oUIx2    : oUIx2    + m.d*2]           = u_ix.cpu().numpy().astype(np.float16).tobytes()
            out[oUAo2    : oUAo2    + m.nExp*m.inter*2]= u_ao_q.cpu().numpy().astype(np.float16).tobytes()

            out[oDnCodes2 : oDnCodes2 + m.nExp*m.d_u2*4] = pack_1cb_codes(c_d)
            out[oDnCb2    : oDnCb2    + m.nExp*256*8*2]  = d_cb_q.cpu().numpy().astype(np.float16).tobytes()
            out[oDnIx2    : oDnIx2    + m.nExp*m.inter*2]= d_ix.cpu().numpy().astype(np.float16).tobytes()
            out[oDnAo2    : oDnAo2    + m.nExp*m.d*2]    = d_ao_q.cpu().numpy().astype(np.float16).tobytes()
            fout.write(out)

            H_t, H_s = H_t_next.detach(), H_s_next.detach()
            if device.type == "mps":
                torch.mps.empty_cache()

            dt = time.time() - tl
            eta = dt * (m.nL - 1 - l)
            print(f"  L{l:02d}/47 | AW-Cos G={cos_g:.3f} U={cos_u:.3f} D={cos_d:.3f} | "
                  f"RelMSE {mse0:.4f}->{mse1:.4f} | H_cos={h_cos:.4f} | {dt:.1f}s (ETA {eta/60:.1f}m)", flush=True)

        # Copy tail verbatim (emb, lm_head, fnorm, ref, vocab)
        m.fh.seek(layersEndV1)
        rem = tailBytes
        while rem > 0:
            chunk = m.fh.read(min(rem, 16 * 1024 * 1024))
            fout.write(chunk)
            rem -= len(chunk)

    print(f"DONE in {(time.time()-t_all)/60:.2f} min -> {args.dst_v2} ({os.path.getsize(args.dst_v2)/1e9:.2f} GB)")

if __name__ == "__main__":
    main()
