import argparse
import gc
import inspect
import json
import math
import os
import random
import struct
import threading
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeAttention,
    Qwen3MoeDecoderLayer,
    Qwen3MoeRotaryEmbedding,
    Qwen3MoeSparseMoeBlock,
)

device = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(42)
random.seed(42)

REPO = "Qwen/Qwen3-30B-A3B-Instruct-2507"
ALIGN = 16384


def align_up(x, a=ALIGN):
    return ((x + a - 1) // a) * a


def align64(x):
    return ((x + 63) // 64) * 64


def compute_f3bm_layout(cfg):
    nL = int(cfg.num_hidden_layers)
    d = int(cfg.hidden_size)
    n_heads = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    hd = int(cfg.head_dim)
    q_out = n_heads * hd
    kv_out = n_kv * hd
    n_exp = int(cfg.num_experts)
    inter = int(cfg.moe_intermediate_size)
    V = int(cfg.vocab_size)

    off = 0
    layer_offs = {}
    def alloc(name, nb):
        nonlocal off
        st = align64(off)
        off = st + nb
        layer_offs[name] = (st, nb)

    for name, nb in [
        ("in_norm",   d * 4),
        ("post_norm", d * 4),
        ("q_norm",    hd * 4),
        ("k_norm",    hd * 4),
        ("router_w",  n_exp * d * 2),
        ("q_codes4",  (d // 32) * q_out * 8),
        ("q_cb",      2 * 256 * 8 * 2),
        ("q_ix",      d * 2),
        ("q_ao",      q_out * 2),
        ("k_codes4",  (d // 32) * kv_out * 8),
        ("k_cb",      2 * 256 * 8 * 2),
        ("k_ix",      d * 2),
        ("k_ao",      kv_out * 2),
        ("v_codes4",  (d // 32) * kv_out * 8),
        ("v_cb",      2 * 256 * 8 * 2),
        ("v_ix",      d * 2),
        ("v_ao",      kv_out * 2),
        ("o_codes4",  (q_out // 32) * d * 8),
        ("o_cb",      2 * 256 * 8 * 2),
        ("o_ix",      q_out * 2),
        ("o_ao",      d * 2),
        ("g_codes4",  n_exp * (d // 32) * inter * 8),
        ("g_cb",      2 * 256 * 8 * 2),
        ("g_ix",      d * 2),
        ("g_ao",      n_exp * inter * 2),
        ("u_codes4",  n_exp * (d // 32) * inter * 8),
        ("u_cb",      2 * 256 * 8 * 2),
        ("u_ix",      d * 2),
        ("u_ao",      n_exp * inter * 2),
        ("dn_codes4", n_exp * (inter // 32) * d * 8),
        ("dn_cb",     n_exp * 2 * 256 * 8 * 2),
        ("dn_ix",     n_exp * inter * 2),
        ("dn_ao",     n_exp * d * 2),
    ]:
        alloc(name, nb)

    layer_stride = align_up(off, ALIGN)
    off_layers = ALIGN
    off_emb_q  = align_up(off_layers + nL * layer_stride, ALIGN)
    off_emb_sc = align_up(off_emb_q + V * d, ALIGN)
    off_lm_q   = align_up(off_emb_sc + V * (d // 32) * 2, ALIGN)
    off_lm_sc  = align_up(off_lm_q + V * d, ALIGN)
    off_fnorm  = align_up(off_lm_sc + V * (d // 32) * 2, ALIGN)
    off_ref    = align_up(off_fnorm + d * 4, ALIGN)
    off_vocab  = align_up(off_ref + 4 * 4 + V * 4, ALIGN)

    return {
        "layer_offs": layer_offs,
        "layer_stride": layer_stride,
        "off_layers": off_layers,
        "off_emb_q": off_emb_q,
        "off_emb_sc": off_emb_sc,
        "off_lm_q": off_lm_q,
        "off_lm_sc": off_lm_sc,
        "off_fnorm": off_fnorm,
        "off_ref": off_ref,
        "off_vocab": off_vocab,
    }


def quant_g32_int8_np(W_t):
    W = np.nan_to_num(W_t.detach().cpu().float().numpy(), nan=0.0, posinf=0.0, neginf=0.0)
    V, d = W.shape
    wg = W.reshape(V, d // 32, 32)
    sc = (np.maximum(np.abs(wg).max(axis=-1, keepdims=True), 1e-4) / 127.0).astype(np.float16)
    q = np.clip(np.round(wg / sc.astype(np.float32)), -128, 127).astype(np.int8)
    deq = torch.from_numpy((q.astype(np.float32) * sc.astype(np.float32)).reshape(V, d)).to(torch.bfloat16)
    return np.ascontiguousarray(q.reshape(V, d)), np.ascontiguousarray(sc.reshape(V, d // 32)), deq


def pack_codes4_2d(c0_u8, c1_u8):
    out_f, nc = c0_u8.shape
    nc4 = nc // 4
    a0 = c0_u8.reshape(out_f, nc4, 4).transpose(1, 0, 2)
    a1 = c1_u8.reshape(out_f, nc4, 4).transpose(1, 0, 2)
    out = np.empty((nc4, out_f, 4, 2), dtype=np.uint8)
    out[..., 0] = a0
    out[..., 1] = a1
    return out.reshape(-1)


def pack_codes4_experts(c0_u8, c1_u8, n_exp):
    _, out_f, nc = c0_u8.shape
    nc4 = nc // 4
    a0 = c0_u8.reshape(n_exp, out_f, nc4, 4).transpose(0, 2, 1, 3)
    a1 = c1_u8.reshape(n_exp, out_f, nc4, 4).transpose(0, 2, 1, 3)
    out = np.empty((n_exp, nc4, out_f, 4, 2), dtype=np.uint8)
    out[..., 0] = a0
    out[..., 1] = a1
    return out.reshape(-1)


def write_at(path, offset, data_bytes):
    mode = "r+b" if os.path.exists(path) else "wb"
    with open(path, mode) as f:
        f.seek(offset)
        f.write(data_bytes)


def delete_shard_safely(shard_path):
    if not shard_path or not os.path.exists(shard_path):
        return
    try:
        real = os.path.realpath(shard_path)
        if os.path.islink(shard_path):
            os.unlink(shard_path)
        if os.path.exists(real):
            os.unlink(real)
        print(f"    [Disk Freed] Deleted shard {os.path.basename(shard_path)}", flush=True)
    except OSError as e:
        print(f"    [Warn] Could not delete {shard_path}: {e}", flush=True)


def load_stdlib_split(max_train_chars=600_000, eval_chars=140_000):
    stdlib_dir = os.path.dirname(os.__file__)
    paths = []
    for root, _, files in os.walk(stdlib_dir):
        for fn in sorted(files):
            if fn.endswith(".py"):
                paths.append(os.path.join(root, fn))
    random.Random(42).shuffle(paths)
    tr, ev, ct, et = [], [], 0, 0
    for p in paths:
        try: txt = open(p, "r", encoding="utf-8", errors="ignore").read()
        except OSError: continue
        if len(txt) < 400: continue
        if ct < 350_000: tr.append(txt); ct += len(txt)
        elif et < eval_chars: ev.append(txt); et += len(txt)
        elif ct < max_train_chars: tr.append(txt); ct += len(txt)
        else: break
    return "\n\n".join(tr), "\n\n".join(ev)


def make_batches(ids, n_seqs, seq_len):
    return [ids[i * seq_len : (i + 1) * seq_len].unsqueeze(0) for i in range(n_seqs)]


@torch.no_grad()
def prepare_hessian_factor(H_dev, n_tok, damp_frac, v_dim=8):
    in_f = H_dev.shape[0]
    nc = in_f // v_dim
    H_dev = H_dev.clone().div_(float(max(n_tok, 1)))
    torch.nan_to_num_(H_dev, nan=0.0, posinf=0.0, neginf=0.0)
    x_rms = H_dev.diag().clamp(min=1e-8).sqrt().clamp(min=1e-4)
    inv_x = (1.0 / x_rms).clamp(min=1e-4, max=65504.0).to(torch.float16).float()

    H_dev.mul_(inv_x.unsqueeze(0))
    H_dev.mul_(inv_x.unsqueeze(1))
    H_cpu = 0.5 * (H_dev.cpu() + H_dev.cpu().t())
    dm = max(float(H_cpu.diag().mean().item()), 1e-4)

    H_rev = H_cpu.flip(0, 1).contiguous()
    del H_cpu
    L_rev = None
    prev_add = 0.0
    for df in (damp_frac, max(damp_frac * 2.0, 1.0), 2.5, 10.0):
        delta = df * dm - prev_add
        if delta > 0:
            H_rev.diagonal().add_(delta)
            prev_add = df * dm
        try:
            L_rev = torch.linalg.cholesky(H_rev)
            break
        except RuntimeError:
            continue

    if L_rev is None:
        U_cpu = torch.eye(in_f, dtype=torch.float32)
    else:
        L_rev_inv = torch.linalg.solve_triangular(L_rev, torch.eye(in_f, dtype=torch.float32), upper=False)
        U_cpu = L_rev_inv.flip(0, 1).contiguous()

    I_v = torch.eye(v_dim, dtype=torch.float32)
    U_inv = [
        torch.linalg.solve_triangular(U_cpu[c*v_dim:(c+1)*v_dim, c*v_dim:(c+1)*v_dim], I_v, upper=True).to(device)
        for c in range(nc)
    ]
    return inv_x, U_cpu.to(device), U_inv


@torch.no_grad()
def fit_codebooks(Wn, v_dim=8, iters=12, refine=4):
    vecs = Wn.reshape(-1, v_dim)
    M = vecs.shape[0]
    sub_n = min(M, 32768)
    sub_idx = torch.randperm(M, device=device)[:sub_n] if M > sub_n else None
    n_ent = 256

    def assign_c(X_in, C):
        c2 = C.pow(2).sum(dim=1).unsqueeze(0)
        if X_in.shape[0] <= 32768:
            return (c2 - 2.0 * (X_in @ C.t())).argmin(dim=1)
        out_i = torch.empty(X_in.shape[0], dtype=torch.long, device=device)
        for s in range(0, X_in.shape[0], 32768):
            e = min(s + 32768, X_in.shape[0])
            out_i[s:e] = (c2 - 2.0 * (X_in[s:e] @ C.t())).argmin(dim=1)
        return out_i

    rf = vecs[sub_idx] if sub_idx is not None else vecs
    res = rf.clone()
    recon = torch.zeros_like(rf)
    cbs, codes_i = [], []
    ones_f = torch.ones(rf.shape[0], 1, device=device)

    for _ in range(2):
        C = res[torch.randperm(res.shape[0], device=device)[:n_ent]].clone()
        for _ in range(iters):
            idx = assign_c(res, C)
            Cn = torch.zeros_like(C); cnt = torch.zeros(n_ent, 1, device=device)
            Cn.index_add_(0, idx, res); cnt.index_add_(0, idx, ones_f)
            dead = cnt.squeeze(1) == 0; C = Cn / cnt.clamp(min=1.0)
            if dead.any():
                C[dead] = res[torch.randperm(res.shape[0], device=device)[:int(dead.sum().item())]]
        idx_f = assign_c(res, C)
        cbs.append(C); codes_i.append(idx_f); recon = recon + C[idx_f]; res = rf - recon

    for _ in range(refine):
        for ci in range(2):
            other = recon - cbs[ci][codes_i[ci]]; tgt = rf - other
            idx = assign_c(tgt, cbs[ci])
            Cn = torch.zeros_like(cbs[ci]); cnt = torch.zeros(n_ent, 1, device=device)
            Cn.index_add_(0, idx, tgt); cnt.index_add_(0, idx, ones_f)
            cbs[ci] = Cn / cnt.clamp(min=1.0); codes_i[ci] = idx
            recon = other + cbs[ci][idx]

    return cbs[0].to(torch.float16).float(), cbs[1].to(torch.float16).float()


@torch.no_grad()
def ldlq_quantize(W, inv_x, U_dev, U_inv, v_dim=8, beam=8, row_chunk=16384):
    out_f, in_f = W.shape
    nc = in_f // v_dim
    n_ent = 256
    W_wx = W.float() / inv_x.clamp(min=1e-4).unsqueeze(0)
    a_out = W_wx.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-5, max=65504.0).to(torch.float16).float()
    Wn = W_wx / a_out
    del W_wx

    C0, C1 = fit_codebooks(Wn, v_dim=v_dim)
    Wq = torch.empty_like(Wn)
    c0_cpu = np.empty((out_f, nc), dtype=np.uint8)
    c1_cpu = np.empty((out_f, nc), dtype=np.uint8)

    for rs in range(0, out_f, row_chunk):
        re = min(rs + row_chunk, out_f)
        W_cur = Wn[rs:re].clone()
        m = re - rs
        i0_blk = torch.empty((m, nc), dtype=torch.uint8, device=device)
        i1_blk = torch.empty((m, nc), dtype=torch.uint8, device=device)
        for c in range(nc):
            s, e = c * v_dim, (c + 1) * v_dim
            w_blk = W_cur[:, s:e]
            Uci = U_inv[c]
            C0s, C1s, ws = C0 @ Uci, C1 @ Uci, w_blk @ Uci
            c0_2 = C0s.pow(2).sum(dim=1).unsqueeze(0)
            c1_2 = C1s.pow(2).sum(dim=1).view(1, 1, n_ent)
            cand0 = (c0_2 - 2.0 * (ws @ C0s.t())).topk(beam, dim=1, largest=False).indices
            rem = ws.unsqueeze(1) - C0s[cand0]
            best = (rem.pow(2).sum(dim=-1, keepdim=True) + c1_2 - 2.0 * torch.matmul(rem, C1s.t())).view(m, -1).argmin(dim=1)
            ci1 = best % n_ent
            ci0 = cand0.gather(1, (best // n_ent).unsqueeze(1)).squeeze(1)
            i0_blk[:, c] = ci0.to(torch.uint8)
            i1_blk[:, c] = ci1.to(torch.uint8)
            q_blk = C0[ci0] + C1[ci1]
            Wq[rs:re, s:e] = q_blk
            if c + 1 < nc:
                W_cur[:, e:].addmm_((w_blk - q_blk) @ Uci, U_dev[s:e, e:], alpha=-1.0)
        c0_cpu[rs:re] = i0_blk.cpu().numpy()
        c1_cpu[rs:re] = i1_blk.cpu().numpy()
        del W_cur, i0_blk, i1_blk

    W_hat = ((Wq * a_out) * inv_x.unsqueeze(0)).to(torch.bfloat16)
    cb_np = torch.stack([C0, C1], dim=0).to(torch.float16).cpu().numpy()
    ix_np = inv_x.to(torch.float16).cpu().numpy()
    ao_np = a_out.squeeze(1).to(torch.float16).cpu().numpy()
    del Wn, Wq
    return W_hat, c0_cpu, c1_cpu, cb_np, ix_np, ao_np


def run_blk(blk, h, mask, pos_ids, pos_emb):
    y = blk(h, attention_mask=mask, position_ids=pos_ids, position_embeddings=pos_emb)
    return y[0] if isinstance(y, tuple) else y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/Users/vamsiy/Documents/GitHub/test_speed/flash3b_qwen3_30b_a3b.f3bm")
    ap.add_argument("--resume_dir", default="/Users/vamsiy/Documents/GitHub/test_speed/qwen3_30b_resume")
    args = ap.parse_args()

    print("=== Qwen3MoeSparseMoeBlock.forward (for exact Metal engine parity) ===")
    print(inspect.getsource(Qwen3MoeSparseMoeBlock.forward))
    print("=== Qwen3MoeAttention.forward (for exact Metal engine parity) ===")
    print(inspect.getsource(Qwen3MoeAttention.forward))

    os.makedirs(args.resume_dir, exist_ok=True)
    cfg = AutoConfig.from_pretrained(REPO)
    cfg._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(REPO)
    idx_p = hf_hub_download(REPO, "model.safetensors.index.json")
    wmap = json.loads(open(idx_p).read())["weight_map"]
    layout = compute_f3bm_layout(cfg)

    nL = int(cfg.num_hidden_layers)
    d = int(cfg.hidden_size)
    n_heads = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    hd = int(cfg.head_dim)
    q_out = n_heads * hd
    kv_out = n_kv * hd
    n_exp = int(cfg.num_experts)
    top_k = int(cfg.num_experts_per_tok)
    inter = int(cfg.moe_intermediate_size)
    V = int(cfg.vocab_size)

    # Shard dependency map: last layer needing each shard (layer 48 = final tail lm_head/norm)
    layer_shards = defaultdict(set)
    shard_last_use = defaultdict(int)
    for k, sh in wmap.items():
        if k.startswith("model.layers."):
            l = int(k.split(".")[2])
            layer_shards[l].add(sh)
            shard_last_use[sh] = max(shard_last_use[sh], l)
        elif k in ("lm_head.weight", "model.norm.weight"):
            shard_last_use[sh] = nL  # needed at tail after L47
        else:
            shard_last_use[sh] = max(shard_last_use[sh], 0)

    # Prepare deterministic cal + eval + ref token IDs
    std_tr_txt, std_ev_txt = load_stdlib_split()
    std_tr = torch.tensor(tok.encode(std_tr_txt, add_special_tokens=False), dtype=torch.long)
    std_ev = torch.tensor(tok.encode(std_ev_txt, add_special_tokens=False), dtype=torch.long)
    ds_wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    wt_tr = torch.tensor(tok.encode("\n".join(x for x in ds_wt["train"]["text"] if x.strip())[:600_000], add_special_tokens=False), dtype=torch.long)
    wt_ev = torch.tensor(tok.encode("\n".join(x for x in ds_wt["validation"]["text"] if x.strip()), add_special_tokens=False), dtype=torch.long)
    ds_m = load_dataset("cais/mmlu", "all", split="auxiliary_train[:400]")
    m_txt = "\n\n".join(f"Question: {x['question']}\nA. {x['choices'][0]}\nB. {x['choices'][1]}\nC. {x['choices'][2]}\nD. {x['choices'][3]}" for x in ds_m)
    m_ids = torch.tensor(tok.encode(m_txt, add_special_tokens=False), dtype=torch.long)

    cal_batches = make_batches(wt_tr, 12, 256) + make_batches(std_tr, 12, 256) + make_batches(m_ids, 8, 256)
    std_batches = make_batches(std_ev, 10, 192)
    wt_batches  = make_batches(wt_ev, 10, 192)
    ref_ids = tok.encode("The theory of general", add_special_tokens=False)[:4]
    ref_batch = torch.tensor([ref_ids], dtype=torch.long)

    # Precompute RoPE + causal masks for seq_len = 256, 192, 4
    rotary = Qwen3MoeRotaryEmbedding(config=cfg).to(device)
    dummy_x = torch.zeros(1, 256, d, dtype=torch.bfloat16, device=device)
    pos256 = torch.arange(256, device=device).unsqueeze(0); pe256 = rotary(dummy_x, pos256)
    mask256 = torch.triu(torch.full((1, 1, 256, 256), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16, device=device), diagonal=1)
    pos192 = torch.arange(192, device=device).unsqueeze(0); pe192 = rotary(dummy_x[:, :192], pos192)
    mask192 = torch.triu(torch.full((1, 1, 192, 192), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16, device=device), diagonal=1)
    pos4 = torch.arange(len(ref_ids), device=device).unsqueeze(0); pe4 = rotary(dummy_x[:, :len(ref_ids)], pos4)
    mask4 = torch.triu(torch.full((1, 1, len(ref_ids), len(ref_ids)), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16, device=device), diagonal=1)
    del dummy_x

    # Background single-shard prefetch helper (never exceeds 2 shards on disk!)
    shard_paths = {}
    prefetch_lock = threading.Lock()
    prefetch_threads = {}

    def get_shard(sh_name):
        if sh_name in shard_paths and os.path.exists(shard_paths[sh_name]):
            return shard_paths[sh_name]
        th = prefetch_threads.get(sh_name)
        if th is not None:
            th.join()
        if sh_name in shard_paths and os.path.exists(shard_paths[sh_name]):
            return shard_paths[sh_name]
        p = hf_hub_download(REPO, sh_name)
        shard_paths[sh_name] = p
        return p

    def maybe_prefetch(sh_name):
        with prefetch_lock:
            if sh_name in shard_paths or sh_name in prefetch_threads:
                return
            if len(shard_paths) >= 2:
                return
            def _dl():
                try:
                    p = hf_hub_download(REPO, sh_name)
                    with prefetch_lock:
                        shard_paths[sh_name] = p
                except Exception as e:
                    print(f"    [Prefetch warn] {sh_name}: {e}", flush=True)
            t = threading.Thread(target=_dl, daemon=True)
            prefetch_threads[sh_name] = t
            t.start()

    state_file = os.path.join(args.resume_dir, "state.json")
    act_file = os.path.join(args.resume_dir, "activations.pt")

    if os.path.exists(state_file) and os.path.exists(act_file) and os.path.exists(args.out):
        st = json.loads(open(state_file).read())
        start_l = int(st["next_layer"])
        acts = torch.load(act_file, map_location="cpu", weights_only=False)
        s_inps, std_h, wt_h, ref_h = acts["s_inps"], acts["std_h"], acts["wt_h"], acts["ref_h"]
        print(f"\n[RESUMING] Found checkpoint at L{start_l:02d}/{nL-1} -> {args.out}", flush=True)
    else:
        start_l = 0
        print(f"\n[INIT] Building F3BM target {args.out} (~8.27 GB) | L=48, E=128, topK=8, V=8 2x256", flush=True)
        # Ensure file exists with 16 KB zero header
        with open(args.out, "wb") as f:
            f.write(b"\x00" * ALIGN)
        sh_emb = wmap["model.embed_tokens.weight"]
        p_emb = get_shard(sh_emb)
        with safe_open(p_emb, framework="pt", device="cpu") as sf:
            wte_raw = sf.get_tensor("model.embed_tokens.weight")
        eq, esc, wte_deq = quant_g32_int8_np(wte_raw)
        del wte_raw
        write_at(args.out, layout["off_emb_q"], eq.tobytes())
        write_at(args.out, layout["off_emb_sc"], esc.tobytes())
        del eq, esc
        s_inps = [F.embedding(bx, wte_deq).contiguous() for bx in cal_batches]
        std_h  = [F.embedding(bx, wte_deq).contiguous() for bx in std_batches]
        wt_h   = [F.embedding(bx, wte_deq).contiguous() for bx in wt_batches]
        ref_h  = F.embedding(ref_batch, wte_deq).contiguous()
        del wte_deq; gc.collect()
        torch.save({"s_inps": s_inps, "std_h": std_h, "wt_h": wt_h, "ref_h": ref_h}, act_file + ".tmp")
        os.replace(act_file + ".tmp", act_file)
        with open(state_file, "w") as f:
            json.dump({"next_layer": 0, "ref_ids": ref_ids, "mses": {}}, f)

    t_all = time.time()
    all_shards_ordered = sorted(set(wmap.values()))

    for l in range(start_l, nL):
        tl = time.time()
        need_shards = sorted(layer_shards[l])
        # Fetch required shards for layer l
        open_sfs = {}
        for sh in need_shards:
            open_sfs[sh] = safe_open(get_shard(sh), framework="pt", device="cpu")

        # Trigger background prefetch of the next shard after this layer if disk budget permits
        if l + 1 < nL:
            for nsh in sorted(layer_shards[l + 1]):
                if nsh not in need_shards:
                    maybe_prefetch(nsh)
        elif wmap["lm_head.weight"] not in need_shards:
            maybe_prefetch(wmap["lm_head.weight"])

        def get_t(key):
            return open_sfs[wmap[key]].get_tensor(key)

        pref = f"model.layers.{l}"
        blk = Qwen3MoeDecoderLayer(cfg, layer_idx=l).to(dtype=torch.bfloat16)
        in_norm_t   = get_t(f"{pref}.input_layernorm.weight")
        post_norm_t = get_t(f"{pref}.post_attention_layernorm.weight")
        q_norm_t    = get_t(f"{pref}.self_attn.q_norm.weight")
        k_norm_t    = get_t(f"{pref}.self_attn.k_norm.weight")
        router_t    = get_t(f"{pref}.mlp.gate.weight")

        blk.input_layernorm.weight.data.copy_(in_norm_t)
        blk.post_attention_layernorm.weight.data.copy_(post_norm_t)
        blk.self_attn.q_norm.weight.data.copy_(q_norm_t)
        blk.self_attn.k_norm.weight.data.copy_(k_norm_t)
        blk.mlp.gate.weight.data.copy_(router_t)
        for an in ("q_proj", "k_proj", "v_proj", "o_proj"):
            getattr(blk.self_attn, an).weight.data.copy_(get_t(f"{pref}.self_attn.{an}.weight"))

        g_stack = torch.empty(n_exp, inter, d, dtype=torch.bfloat16)
        u_stack = torch.empty(n_exp, inter, d, dtype=torch.bfloat16)
        dn_stack = torch.empty(n_exp, d, inter, dtype=torch.bfloat16)
        for e in range(n_exp):
            g_stack[e]  = get_t(f"{pref}.mlp.experts.{e}.gate_proj.weight")
            u_stack[e]  = get_t(f"{pref}.mlp.experts.{e}.up_proj.weight")
            dn_stack[e] = get_t(f"{pref}.mlp.experts.{e}.down_proj.weight")
        blk.mlp.experts.gate_up_proj.data.copy_(torch.cat([g_stack, u_stack], dim=1))
        blk.mlp.experts.down_proj.data.copy_(dn_stack)
        open_sfs.clear()
        blk.to(device).eval()

        # Pass 1: BF16 forward to collect Hessians + exact reference outputs
        H_attn = torch.zeros(d, d, device=device, dtype=torch.float32)
        H_o    = torch.zeros(q_out, q_out, device=device, dtype=torch.float32)
        H_mlp  = torch.zeros(d, d, device=device, dtype=torch.float32)
        H_dn   = torch.zeros(n_exp, inter, inter, device="cpu", dtype=torch.float32)
        exp_cnt = torch.zeros(n_exp, dtype=torch.long)
        n_tok = 0

        def mk_h(Hm):
            def _h(m, inp, out):
                x2 = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                Hm.addmm_(x2.t(), x2)
            return _h

        mlp_in_list = []
        def h_mlp_hook(m, inp, out):
            x2 = inp[0].detach().float().reshape(-1, d)
            H_mlp.addmm_(x2.t(), x2)
            mlp_in_list.append(x2.cpu())

        hooks = [
            blk.self_attn.q_proj.register_forward_hook(mk_h(H_attn)),
            blk.self_attn.o_proj.register_forward_hook(mk_h(H_o)),
            blk.mlp.register_forward_hook(h_mlp_hook),
        ]
        bf16_outs = []
        with torch.no_grad():
            for x_cpu in s_inps:
                y = run_blk(blk, x_cpu.to(device), mask256, pos256, pe256)
                bf16_outs.append(y.detach().to(device="cpu", dtype=torch.bfloat16))
                n_tok += x_cpu.shape[1]
        for h in hooks: h.remove()

        # Exact per-expert down_proj Hessians
        W_router = blk.mlp.gate.weight.detach().float().to(device)
        g_dev = g_stack.to(device=device, dtype=torch.float32)
        u_dev = u_stack.to(device=device, dtype=torch.float32)
        X_mlp_all = torch.cat(mlp_in_list, dim=0).to(device)
        del mlp_in_list
        top_idx = F.linear(X_mlp_all, W_router).topk(top_k, dim=-1).indices
        for e in range(n_exp):
            mask = (top_idx == e).any(dim=-1)
            cnt = int(mask.sum().item())
            exp_cnt[e] = cnt
            if cnt > 0:
                xe = X_mlp_all[mask]
                hm = F.silu(F.linear(xe, g_dev[e])) * F.linear(xe, u_dev[e])
                H_dn[e] = (hm.t() @ hm).cpu()
        H_dn_mean = H_dn.sum(dim=0) / float(max(int(exp_cnt.sum().item()), 1))
        del X_mlp_all, top_idx, W_router

        # Assemble contiguous 158.5 MB layer buffer
        layer_buf = bytearray(layout["layer_stride"])
        lo = layout["layer_offs"]
        def put(name, arr_bytes):
            st, nb = lo[name]
            assert len(arr_bytes) == nb, f"{name}: got {len(arr_bytes)} expected {nb}"
            layer_buf[st : st + nb] = arr_bytes

        put("in_norm",   in_norm_t.float().cpu().numpy().tobytes())
        put("post_norm", post_norm_t.float().cpu().numpy().tobytes())
        put("q_norm",    q_norm_t.float().cpu().numpy().tobytes())
        put("k_norm",    k_norm_t.float().cpu().numpy().tobytes())
        put("router_w",  router_t.to(torch.float16).cpu().numpy().tobytes())

        # Quantize Attention (q, k, v, o)
        ix_a, U_a, Ui_a = prepare_hessian_factor(H_attn, n_tok, 0.50); del H_attn
        for short, an in [("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj")]:
            lin = getattr(blk.self_attn, an)
            wq, c0, c1, cb, ix, ao = ldlq_quantize(lin.weight.data, ix_a, U_a, Ui_a)
            lin.weight.data.copy_(wq)
            put(f"{short}_codes4", pack_codes4_2d(c0, c1).tobytes())
            put(f"{short}_cb", cb.tobytes()); put(f"{short}_ix", ix.tobytes()); put(f"{short}_ao", ao.tobytes())
        del ix_a, U_a, Ui_a

        ix_o, U_o, Ui_o = prepare_hessian_factor(H_o, n_tok, 0.35); del H_o
        wq, c0, c1, cb, ix, ao = ldlq_quantize(blk.self_attn.o_proj.weight.data, ix_o, U_o, Ui_o)
        blk.self_attn.o_proj.weight.data.copy_(wq)
        put("o_codes4", pack_codes4_2d(c0, c1).tobytes())
        put("o_cb", cb.tobytes()); put("o_ix", ix.tobytes()); put("o_ao", ao.tobytes())
        del ix_o, U_o, Ui_o

        # Quantize Shared-Codebook Gate & Up (all 128 experts at once!)
        ix_m, U_m, Ui_m = prepare_hessian_factor(H_mlp, n_tok, 0.50); del H_mlp
        gq, gc0, gc1, gcb, gix, gao = ldlq_quantize(g_dev.reshape(n_exp * inter, d), ix_m, U_m, Ui_m)
        del g_dev, g_stack
        uq, uc0, uc1, ucb, uix, uao = ldlq_quantize(u_dev.reshape(n_exp * inter, d), ix_m, U_m, Ui_m)
        del u_dev, u_stack, ix_m, U_m, Ui_m

        put("g_codes4", pack_codes4_experts(gc0.reshape(n_exp, inter, -1), gc1.reshape(n_exp, inter, -1), n_exp).tobytes())
        put("g_cb", gcb.tobytes()); put("g_ix", gix.tobytes()); put("g_ao", gao.tobytes())
        put("u_codes4", pack_codes4_experts(uc0.reshape(n_exp, inter, -1), uc1.reshape(n_exp, inter, -1), n_exp).tobytes())
        put("u_cb", ucb.tobytes()); put("u_ix", uix.tobytes()); put("u_ao", uao.tobytes())
        del gc0, gc1, uc0, uc1

        blk.mlp.experts.gate_up_proj.data.copy_(torch.cat([gq.view(n_exp, inter, d), uq.view(n_exp, inter, d)], dim=1))
        del gq, uq

        # Quantize Per-Expert Down_proj (128 experts)
        dn_q = torch.empty_like(dn_stack)
        dn_c0 = np.empty((n_exp, d, inter // 8), dtype=np.uint8)
        dn_c1 = np.empty((n_exp, d, inter // 8), dtype=np.uint8)
        dn_cb = np.empty((n_exp, 2, 256, 8), dtype=np.float16)
        dn_ix = np.empty((n_exp, inter), dtype=np.float16)
        dn_ao = np.empty((n_exp, d), dtype=np.float16)
        for e in range(n_exp):
            ce = int(exp_cnt[e].item())
            He = (H_dn[e] + 64.0 * H_dn_mean).to(device)
            ix_e, U_e, Ui_e = prepare_hessian_factor(He, ce + 64, 0.75)
            wqe, c0e, c1e, cbe, ixe, aoe = ldlq_quantize(dn_stack[e].to(device), ix_e, U_e, Ui_e)
            dn_q[e] = wqe.cpu()
            dn_c0[e] = c0e; dn_c1[e] = c1e; dn_cb[e] = cbe; dn_ix[e] = ixe; dn_ao[e] = aoe
        del dn_stack, H_dn, H_dn_mean
        put("dn_codes4", pack_codes4_experts(dn_c0, dn_c1, n_exp).tobytes())
        put("dn_cb", dn_cb.tobytes()); put("dn_ix", dn_ix.tobytes()); put("dn_ao", dn_ao.tobytes())
        del dn_c0, dn_c1, dn_cb, dn_ix, dn_ao
        blk.mlp.experts.down_proj.data.copy_(dn_q.to(device))
        del dn_q

        # Write packed layer directly to .f3bm on disk!
        write_at(args.out, layout["off_layers"] + l * layout["layer_stride"], layer_buf)
        del layer_buf

        # Propagate calibration + eval + reference activations through quantized layer
        new_s, num, den, max_h = [], 0.0, 0.0, 0.0
        with torch.no_grad():
            for i, x_cpu in enumerate(s_inps):
                xg = x_cpu.to(device)
                yp = run_blk(blk, xg, mask256, pos256, pe256)
                yt = bf16_outs[i].to(device).float()
                dt_ref = yt - xg.float()
                num += (yp.float() - yt).pow(2).sum().item()
                den += dt_ref.pow(2).sum().item()
                max_h = max(max_h, float(yp.float().abs().max().item()))
                new_s.append(yp.detach().to(device="cpu", dtype=torch.bfloat16))
            std_h = [run_blk(blk, x.to(device), mask192, pos192, pe192).detach().to(device="cpu", dtype=torch.bfloat16) for x in std_h]
            wt_h  = [run_blk(blk, x.to(device), mask192, pos192, pe192).detach().to(device="cpu", dtype=torch.bfloat16) for x in wt_h]
            ref_h = run_blk(blk, ref_h.to(device), mask4, pos4, pe4).detach().to(device="cpu", dtype=torch.bfloat16)
        s_inps = new_s
        del bf16_outs, blk
        if device == "mps": torch.mps.empty_cache()
        gc.collect()

        # Save atomic resume state
        torch.save({"s_inps": s_inps, "std_h": std_h, "wt_h": wt_h, "ref_h": ref_h}, act_file + ".tmp")
        os.replace(act_file + ".tmp", act_file)
        st = json.loads(open(state_file).read()) if os.path.exists(state_file) else {"mses": {}}
        dmse = num / max(den, 1e-8) * 100.0
        st["next_layer"] = l + 1
        st["ref_ids"] = ref_ids
        st.setdefault("mses", {})[str(l)] = round(dmse, 3)
        with open(state_file + ".tmp", "w") as f: json.dump(st, f)
        os.replace(state_file + ".tmp", state_file)

        # Immediately delete any shard no longer needed!
        for sh in list(shard_paths.keys()):
            if shard_last_use[sh] <= l:
                delete_shard_safely(shard_paths.pop(sh))

        el = time.time() - tl
        tot_m = (time.time() - t_all) / 60.0
        done_n = l - start_l + 1
        eta_m = (tot_m / done_n) * (nL - 1 - l)
        print(f"  L{l:02d}/{nL-1} | DeltaRelMSE: {dmse:5.2f}% | max|h|={max_h:7.1f} | {el:5.1f}s | tot {tot_m:5.1f}m | ETA {eta_m:5.1f}m", flush=True)

    # === FINALIZE TAIL: final_norm, INT8 lm_head, exact 48L PPL, ref_logits, vocab, Header ===
    print("\n[FINALIZE] Writing final_norm, INT8 lm_head, vocab, ref_logits & F3BM header...", flush=True)
    sh_tail = wmap["lm_head.weight"]
    p_tail = get_shard(sh_tail)
    with safe_open(p_tail, framework="pt", device="cpu") as sf:
        fnorm_t = sf.get_tensor("model.norm.weight").float()
        lm_raw  = sf.get_tensor("lm_head.weight")
    lmq, lmsc, lm_deq = quant_g32_int8_np(lm_raw)
    del lm_raw
    write_at(args.out, layout["off_lm_q"], lmq.tobytes())
    write_at(args.out, layout["off_lm_sc"], lmsc.tobytes())
    write_at(args.out, layout["off_fnorm"], fnorm_t.numpy().tobytes())
    del lmq, lmsc

    # Compute exact 48-layer Stdlib & WT2 perplexities + exact ref_logits!
    fn_dev = fnorm_t.to(device)
    lm_dev = lm_deq.to(device=device, dtype=torch.bfloat16)
    eps = float(cfg.rms_norm_eps)
    def rms_lm(h_cpu):
        h = h_cpu.to(device).float()
        h = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps) * fn_dev
        return F.linear(h.to(torch.bfloat16), lm_dev).float()

    with torch.no_grad():
        std_loss = sum(F.cross_entropy(rms_lm(h)[:, :-1].reshape(-1, V), bx[:, 1:].to(device).reshape(-1)).item() for h, bx in zip(std_h, std_batches)) / len(std_batches)
        wt_loss  = sum(F.cross_entropy(rms_lm(h)[:, :-1].reshape(-1, V), bx[:, 1:].to(device).reshape(-1)).item() for h, bx in zip(wt_h, wt_batches)) / len(wt_batches)
        ref_logits = rms_lm(ref_h)[0, -1].cpu().numpy().astype(np.float32)

    std_ppl, wt_ppl = math.exp(min(std_loss, 20.0)), math.exp(min(wt_loss, 20.0))
    top5 = np.argsort(ref_logits)[-5:][::-1]
    print(f"\n[48-LAYER 30.5B DONE!] Qwen3-30B-A3B-Instruct-2507 TileLUT-MoE (2.01 b/w, 0 Backprop)", flush=True)
    print(f"  Stdlib PPL (10x192): {std_ppl:6.2f} | WT2 PPL (10x192): {wt_ppl:6.2f}", flush=True)
    print(f"  Ref prompt 'The theory of general' -> Top-5 next: {[(int(i), tok.decode([int(i)])) for i in top5]}", flush=True)

    # Write ref tokens + ref logits
    ref_bytes = struct.pack("<4I", *[int(x) for x in ref_ids]) + ref_logits.tobytes()
    write_at(args.out, layout["off_ref"], ref_bytes)

    # Write vocab blob (uint32 count + repeated [uint16 len, utf8 bytes])
    vocab_parts = [struct.pack("<I", V)]
    for tid_i in range(V):
        s_b = tok.decode([tid_i]).encode("utf-8", errors="ignore")
        if len(s_b) > 65535: s_b = s_b[:65535]
        vocab_parts.append(struct.pack("<H", len(s_b)) + s_b)
    vocab_blob = b"".join(vocab_parts)
    write_at(args.out, layout["off_vocab"], vocab_blob)
    total_size = align_up(layout["off_vocab"] + len(vocab_blob), ALIGN)
    with open(args.out, "r+b") as f:
        f.truncate(total_size)

    # Write 16 KB F3BM Header
    hdr = bytearray(ALIGN)
    hdr[0:4] = b"F3BM"
    u32s = (
        1, nL, d, q_out, kv_out, n_heads, n_kv, hd,
        n_exp, top_k, inter, V, 1 if getattr(cfg, "norm_topk_prob", True) else 0, len(ref_ids), 0, 0
    )
    struct.pack_into("<16I", hdr, 4, *u32s)
    struct.pack_into("<2f", hdr, 68, float(getattr(cfg, 'rope_theta', None) or (getattr(cfg, 'rope_parameters', None) or {}).get('rope_theta', 10000000.0)), float(cfg.rms_norm_eps))
    u64s = (
        layout["off_emb_q"], layout["off_emb_sc"], layout["off_lm_q"], layout["off_lm_sc"],
        layout["off_fnorm"], layout["off_vocab"], layout["off_ref"], layout["off_layers"],
        layout["layer_stride"], total_size,
    )
    struct.pack_into("<10Q", hdr, 80, *u64s)
    write_at(args.out, 0, hdr)

    # Delete final shard
    for sh in list(shard_paths.keys()):
        delete_shard_safely(shard_paths.pop(sh))

    print(f"\nExported F3BM -> {args.out} ({total_size/1e9:.3f} GB) in {(time.time()-t_all)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
