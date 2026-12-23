#!/usr/bin/env python3
"""
Unified TileLUT Disk-Streaming Converter (2.01 b/w, 0 backprop)
Auto-detects Dense (.f3bl v1/v2: Qwen2.5, Qwen3, Llama 3, Mistral, SmolLM2)
and Sparse MoE (.f3bm: Qwen3-MoE / Qwen3-Coder-30B-A3B) directly from config.json.

Examples:
  python3 lut/training/convert.py Qwen/Qwen3-0.6B --out qwen3_06b.f3bl
  python3 lut/training/convert.py Qwen/Qwen3-4B --out qwen3_4b.f3bl
  python3 lut/training/convert.py Qwen/Qwen2.5-7B-Instruct --out qwen25_7b.f3bl
  python3 lut/training/convert.py Qwen/Qwen3-Coder-30B-A3B-Instruct --out qwen3_coder_30b.f3bm --delete_shards
"""

import argparse
import gc
import json
import math
import os
import random
import struct
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
random.seed(42)

ALIGN16K = 16384


def align64(n: int) -> int:
    return (n + 63) & ~63


def align16k(n: int) -> int:
    return ((n + ALIGN16K - 1) // ALIGN16K) * ALIGN16K


# ============================================================================
# 1. Shard-Streaming Weight Loader (HF Hub or Local Directory, Optional Delete)
# ============================================================================

class StreamingWeightLoader:
    def __init__(self, repo_or_dir: str, delete_shards: bool = False, cache_dir: str = None):
        self.repo_or_dir = repo_or_dir
        self.is_local = os.path.isdir(repo_or_dir)
        self.delete_shards = delete_shards and (not self.is_local)
        self.cache_dir = cache_dir
        self.weight_map = None
        self.single_file = None
        self.local_paths = {}
        self.handles = {}
        self._prefetch_threads = {}

        if self.is_local:
            idx = Path(repo_or_dir) / "model.safetensors.index.json"
            if idx.exists():
                self.weight_map = json.loads(idx.read_text())["weight_map"]
            else:
                self.single_file = str(Path(repo_or_dir) / "model.safetensors")
                assert os.path.exists(self.single_file), f"No safetensors found in {repo_or_dir}"
        else:
            try:
                idx_path = hf_hub_download(repo_or_dir, "model.safetensors.index.json", cache_dir=cache_dir)
                self.weight_map = json.loads(Path(idx_path).read_text())["weight_map"]
            except Exception:
                self.single_file = hf_hub_download(repo_or_dir, "model.safetensors", cache_dir=cache_dir)

        if self.weight_map is not None:
            self.all_keys = set(self.weight_map.keys())
            self.n_shards = len(set(self.weight_map.values()))
        else:
            with safe_open(self.single_file, framework="pt", device="cpu") as sf:
                self.all_keys = set(sf.keys())
            self.n_shards = 1

    def has(self, name: str) -> bool:
        return name in self.all_keys

    def shards_for_prefix(self, prefix: str):
        if self.weight_map is None:
            return []
        return sorted({sh for k, sh in self.weight_map.items() if k.startswith(prefix)})

    def _download_shard(self, shard: str) -> str:
        if shard in self.local_paths:
            return self.local_paths[shard]
        if self.is_local:
            p = str(Path(self.repo_or_dir) / shard)
        else:
            p = hf_hub_download(self.repo_or_dir, shard, cache_dir=self.cache_dir)
        self.local_paths[shard] = p
        return p

    def prefetch_shards(self, shards):
        if self.is_local or not shards:
            return
        for sh in shards:
            if sh in self.local_paths or sh in self._prefetch_threads:
                continue
            th = threading.Thread(target=self._download_shard, args=(sh,), daemon=True)
            self._prefetch_threads[sh] = th
            th.start()

    def _ensure_shard_handle(self, shard: str):
        if shard in self._prefetch_threads:
            self._prefetch_threads.pop(shard).join()
        if shard not in self.handles:
            p = self._download_shard(shard)
            self.handles[shard] = safe_open(p, framework="pt", device="cpu")
        return self.handles[shard]

    def get(self, name: str) -> torch.Tensor:
        if self.weight_map is None:
            if "__single__" not in self.handles:
                self.handles["__single__"] = safe_open(self.single_file, framework="pt", device="cpu")
            return self.handles["__single__"].get_tensor(name)
        sh = self.weight_map[name]
        return self._ensure_shard_handle(sh).get_tensor(name)

    def release_unused_shards(self, needed_later_shards):
        if self.weight_map is None:
            return
        for sh in list(self.handles.keys()):
            if sh not in needed_later_shards:
                self.handles.pop(sh, None)
                if self.delete_shards and sh in self.local_paths:
                    p = self.local_paths.pop(sh)
                    try:
                        real = os.path.realpath(p)
                        if os.path.exists(p):
                            os.unlink(p)
                        if real != p and os.path.exists(real):
                            os.unlink(real)
                    except OSError:
                        pass

    def close(self):
        self.handles.clear()


# ============================================================================
# 2. Calibration Corpus (WT2 + Python Stdlib + Optional MMLU Aux)
# ============================================================================

def load_stdlib_text(max_chars=600_000):
    stdlib_dir = os.path.dirname(os.__file__)
    paths = []
    for root, _, files in os.walk(stdlib_dir):
        for fn in sorted(files):
            if fn.endswith(".py"):
                paths.append(os.path.join(root, fn))
    random.Random(42).shuffle(paths)
    chunks, tot = [], 0
    for p in paths:
        try:
            txt = open(p, "r", encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        if len(txt) < 400:
            continue
        chunks.append(txt)
        tot += len(txt)
        if tot >= max_chars:
            break
    return "\n\n".join(chunks)


def build_calibration_ids(tok, n_seqs: int, seq_len: int):
    texts = [load_stdlib_text()]
    try:
        from datasets import load_dataset
        wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        wt_txt = "\n\n".join(t for t in wt["text"] if len(t) > 120)[:600_000]
        if wt_txt:
            texts.append(wt_txt)
    except Exception:
        print("  [cal] WikiText-2 unavailable offline; calibrating from Python stdlib", flush=True)

    per_src = max(1, (n_seqs + len(texts) - 1) // len(texts))
    seqs = []
    for txt in texts:
        ids = []
        for off in range(0, len(txt), 32768):
            ids.extend(tok.encode(txt[off : off + 32768], add_special_tokens=False))
            if len(ids) >= (per_src + 1) * seq_len:
                break
        for i in range(per_src):
            st = i * seq_len
            if st + seq_len <= len(ids):
                seqs.append(torch.tensor(ids[st : st + seq_len], dtype=torch.long))
            if len(seqs) >= n_seqs:
                break
        if len(seqs) >= n_seqs:
            break
    while len(seqs) < n_seqs:
        seqs.append(seqs[len(seqs) % max(1, len(seqs))].clone())
    return torch.stack(seqs[:n_seqs], dim=0)  # [n_seqs, seq_len]


# ============================================================================
# 3. Core Quantizers: Group-32 INT8 + Exact Reverse-Cholesky LDLQ + Beam-8 VQ
# ============================================================================

def quant_g32_int8_np(W_t: torch.Tensor):
    W = np.nan_to_num(W_t.detach().cpu().float().numpy(), nan=0.0, posinf=0.0, neginf=0.0)
    V, d = W.shape
    wg = W.reshape(V, d // 32, 32)
    sc = np.maximum(np.maximum(np.abs(wg).max(axis=-1, keepdims=True), 1e-6) / 127.0, 1e-4).astype(np.float16)
    q = np.clip(np.round(wg / sc.astype(np.float32)), -128, 127).astype(np.int8)
    deq = torch.from_numpy((q.astype(np.float32) * sc.astype(np.float32)).reshape(V, d))
    return np.ascontiguousarray(q.reshape(V, d)), np.ascontiguousarray(sc.reshape(V, d // 32)), deq


def pack_codes4_2d(c0_u8: np.ndarray, c1_u8: np.ndarray) -> np.ndarray:
    """Packs [out_f, nc] uint8 (c0, c1) -> [nc//4, out_f, 2] uint32 little-endian (uint2)."""
    out_f, nc = c0_u8.shape
    assert nc % 4 == 0, f"nc={nc} must be divisible by 4"
    nc4 = nc // 4
    a0 = c0_u8.reshape(out_f, nc4, 4).transpose(1, 0, 2).astype(np.uint32)
    a1 = c1_u8.reshape(out_f, nc4, 4).transpose(1, 0, 2).astype(np.uint32)
    w0 = a0[..., 0] | (a1[..., 0] << 8) | (a0[..., 1] << 16) | (a1[..., 1] << 24)
    w1 = a0[..., 2] | (a1[..., 2] << 8) | (a0[..., 3] << 16) | (a1[..., 3] << 24)
    return np.ascontiguousarray(np.stack([w0, w1], axis=-1).astype("<u4"))


@torch.no_grad()
def prepare_hessian_factor(H_dev: torch.Tensor, n_tok: int, damp_frac: float = 0.5):
    """Exact reverse-order Cholesky: H_tilde = R @ R.T, U = R^{-1} (both upper triangular)."""
    in_f = H_dev.shape[0]
    if n_tok <= 0:
        inv_x = torch.ones(in_f, dtype=torch.float32)
        eye = torch.eye(in_f, dtype=torch.float32)
        return inv_x, eye, eye

    H = H_dev.detach().float() / float(max(n_tok, 1))
    if not torch.isfinite(H).all():
        torch.nan_to_num_(H, nan=0.0, posinf=0.0, neginf=0.0)

    x_rms = H.diag().clamp(min=1e-8).sqrt().clamp(min=1e-4)
    inv_x = (1.0 / x_rms).clamp(min=1e-4, max=65504.0).to(torch.float16).float()

    H = (H * inv_x.unsqueeze(0) * inv_x.unsqueeze(1)).cpu()
    H = 0.5 * (H + H.t())
    dm = max(float(H.diag().mean().item()), 1e-4)
    if not math.isfinite(dm):
        dm = 1.0

    H_rev = H.flip(0, 1).contiguous()
    del H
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
        del H_rev
        eye = torch.eye(in_f, dtype=torch.float32)
        return inv_x.cpu(), eye, eye

    del H_rev
    R_cpu = L_rev.flip(0, 1).contiguous()
    U_cpu = torch.linalg.solve_triangular(L_rev, torch.eye(in_f, dtype=torch.float32), upper=False).flip(0, 1).contiguous()
    del L_rev
    return inv_x.cpu(), R_cpu, U_cpu


@torch.no_grad()
def kmeans_vq_gpu(vecs: torch.Tensor, k: int = 256, iters: int = 12, max_samples: int = 65536):
    """Fast GPU Lloyd k-means over [N, V] float32 vectors."""
    N, V = vecs.shape
    if N > max_samples:
        idx = torch.randperm(N, device=vecs.device)[:max_samples]
        X = vecs[idx].contiguous()
    else:
        X = vecs.contiguous()
    M = X.shape[0]
    perm = torch.randperm(M, device=X.device)
    if M >= k:
        C = X[perm[:k]].clone()
    else:
        reps = (k + M - 1) // M
        C = X[perm].repeat(reps, 1)[:k].clone()

    x2 = (X * X).sum(dim=-1, keepdim=True)
    for _ in range(iters):
        c2 = (C * C).sum(dim=-1).unsqueeze(0)
        dist = x2 + c2 - 2.0 * (X @ C.t())
        assign = dist.argmin(dim=-1)
        counts = torch.bincount(assign, minlength=k).float()
        sums = torch.zeros_like(C)
        sums.index_add_(0, assign, X)
        alive = counts > 0
        C[alive] = sums[alive] / counts[alive].unsqueeze(-1)
        if not alive.all():
            dead_n = int((~alive).sum().item())
            C[~alive] = X[torch.randint(0, M, (dead_n,), device=X.device)]
    return C.to(torch.float16).float()


@torch.no_grad()
def train_residual_codebooks(W_norm_dev: torch.Tensor, v_dim: int = 8, k: int = 256, iters: int = 12):
    """Trains 2x256 FP16 residual VQ codebooks on whitened, row-normalized chunks."""
    vecs = W_norm_dev.reshape(-1, v_dim)
    N = vecs.shape[0]
    if N > 65536:
        sample = vecs[torch.randperm(N, device=vecs.device)[:65536]].contiguous()
    else:
        sample = vecs.contiguous()

    cb0 = kmeans_vq_gpu(sample, k=k, iters=iters, max_samples=65536)
    x2 = (sample * sample).sum(dim=-1, keepdim=True)
    d0 = x2 + (cb0 * cb0).sum(dim=-1).unsqueeze(0) - 2.0 * (sample @ cb0.t())
    res = sample - cb0[d0.argmin(dim=-1)]
    cb1 = kmeans_vq_gpu(res, k=k, iters=iters, max_samples=65536)
    return torch.stack([cb0, cb1], dim=0).to(torch.float16)  # [2, 256, v_dim]


@torch.no_grad()
def quantize_linear_ldlq(
    W_cpu: torch.Tensor,
    inv_x_cpu: torch.Tensor,
    R_cpu: torch.Tensor,
    U_cpu: torch.Tensor,
    cb16: torch.Tensor = None,
    v_dim: int = 8,
    beam: int = 8,
    km_iters: int = 12,
):
    """
    Quantizes W [out_f, in_f] to 2.01 b/w TileLUT using exact block Reverse-Cholesky LDLQ + Beam-8.
    Returns (c0_u8, c1_u8, cb16, inv_x16, alpha_out16, W_deq_f32).
    """
    out_f, in_f = W_cpu.shape
    nc = in_f // v_dim

    inv_x16 = inv_x_cpu.to(torch.float16)
    x_rms = (1.0 / inv_x16.float().clamp(min=1e-4)).to(device)
    W_w = W_cpu.to(device=device, dtype=torch.float32) * x_rms.unsqueeze(0)
    alpha_out16 = W_w.pow(2).mean(dim=-1).sqrt().clamp(min=1e-4).to(torch.float16)
    inv_ao = 1.0 / alpha_out16.float().clamp(min=1e-4)
    W_work = W_w * inv_ao.unsqueeze(1)

    if cb16 is None:
        cb16 = train_residual_codebooks(W_work, v_dim=v_dim, k=256, iters=km_iters)
    cb0 = cb16[0].to(device=device, dtype=torch.float32)
    cb1 = cb16[1].to(device=device, dtype=torch.float32)

    R_dev = R_cpu.to(device=device, dtype=torch.float32)
    U_dev = U_cpu.to(device=device, dtype=torch.float32)

    c0_out = torch.empty((out_f, nc), dtype=torch.uint8, device=device)
    c1_out = torch.empty((out_f, nc), dtype=torch.uint8, device=device)
    Q_work = torch.empty_like(W_work)

    for c in range(nc):
        s, e = c * v_dim, (c + 1) * v_dim
        Wc = W_work[:, s:e]
        Rcc = R_dev[s:e, s:e]

        Wc_r = Wc @ Rcc
        cb0_r = cb0 @ Rcc
        cb1_r = cb1 @ Rcc

        # Top-beam CB0 candidates under exact local Hessian metric Rcc
        d0 = (Wc_r * Wc_r).sum(dim=-1, keepdim=True) + (cb0_r * cb0_r).sum(dim=-1).unsqueeze(0) - 2.0 * (Wc_r @ cb0_r.t())
        top0 = torch.topk(d0, k=beam, dim=-1, largest=False).indices  # [out_f, beam]

        # Exact Beam-8 x 256 search over CB1
        res_r = Wc_r.unsqueeze(1) - cb0_r[top0]  # [out_f, beam, v_dim]
        r2 = (res_r * res_r).sum(dim=-1, keepdim=True)
        c1_2 = (cb1_r * cb1_r).sum(dim=-1).view(1, 1, 256)
        d_tot = r2 + c1_2 - 2.0 * torch.matmul(res_r, cb1_r.t())  # [out_f, beam, 256]
        best_flat = d_tot.reshape(out_f, beam * 256).argmin(dim=-1)
        b_idx = best_flat // 256
        i1 = best_flat % 256
        i0 = top0.gather(1, b_idx.unsqueeze(1)).squeeze(1)

        c0_out[:, c] = i0.to(torch.uint8)
        c1_out[:, c] = i1.to(torch.uint8)
        Qc = cb0[i0] + cb1[i1]
        Q_work[:, s:e] = Qc

        if e < in_f:
            Ec = Wc - Qc
            # Exact Reverse-Cholesky propagation: R_cc @ U_{c, future} == U_{cc}^{-1} @ U_{c, future}
            W_work[:, e:].sub_(Ec @ (Rcc @ U_dev[s:e, e:]))

    # Reconstruct exact effective weight matching Metal LUTLinear: W_eff = diag(ao) @ Q @ diag(inv_x)
    W_deq = (Q_work * alpha_out16.float().unsqueeze(1)) * inv_x16.to(device=device, dtype=torch.float32).unsqueeze(0)
    return (
        c0_out.cpu().numpy(),
        c1_out.cpu().numpy(),
        cb16.cpu(),
        inv_x16.cpu(),
        alpha_out16.cpu(),
        W_deq,
    )


# ============================================================================
# 4. Architecture-Agnostic Transformer Math (Dense & MoE)
# ============================================================================

def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def build_rope_cache(seq_len: int, head_dim: int, theta: float, dev):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=dev, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=dev, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # [S, hd/2]
    emb = torch.cat([freqs, freqs], dim=-1)  # [S, hd]
    return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    hd2 = x.shape[-1] // 2
    x1, x2 = x[..., :hd2], x[..., hd2:]
    rot = torch.cat([-x2, x1], dim=-1)
    return (x.float() * cos + rot.float() * sin).to(x.dtype)


def gqa_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, n_heads: int, n_kv: int) -> torch.Tensor:
    if n_kv != n_heads:
        rep = n_heads // n_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def get_rope_theta(cfg) -> float:
    th = getattr(cfg, "rope_theta", None)
    if th is None and isinstance(getattr(cfg, "rope_parameters", None), dict):
        th = cfg.rope_parameters.get("rope_theta", 1000000.0)
    return float(th if th is not None else 1000000.0)


# ============================================================================
# 5. Dense Converter -> F3BL v1/v2 (Qwen2.5, Qwen3, Llama 3, Mistral, SmolLM2)
# ============================================================================

@torch.no_grad()
def convert_dense(repo_or_dir: str, out_path: str, cfg, tok, loader: StreamingWeightLoader, args):
    t0 = time.time()
    V = int(cfg.vocab_size)
    d = int(cfg.hidden_size)
    n_heads = int(cfg.num_attention_heads)
    n_kv = int(getattr(cfg, "num_key_value_heads", n_heads))
    hd = int(getattr(cfg, "head_dim", None) or (d // n_heads))
    q_out = n_heads * hd
    kv_dim = n_kv * hd
    n_layers = int(cfg.num_hidden_layers)
    inter = int(cfg.intermediate_size)
    rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
    rope_theta = get_rope_theta(cfg)
    has_qk_norm = loader.has("model.layers.0.self_attn.q_norm.weight")
    tie_lm = (not loader.has("lm_head.weight")) or bool(getattr(cfg, "tie_word_embeddings", False))
    f3bl_ver = 2 if (has_qk_norm or q_out != d) else 1
    v_dim = 8

    assert d % 32 == 0 and q_out % 32 == 0 and kv_dim % 32 == 0 and inter % 32 == 0, \
        f"Dims must be multiples of 32 (got d={d}, q_out={q_out}, kv={kv_dim}, inter={inter})"

    print(f"\n[Dense F3BL v{f3bl_ver}] {repo_or_dir}")
    print(f"  {n_layers}L d={d} q_out={q_out} H={n_heads}/{n_kv} hd={hd} inter={inter} V={V} | "
          f"qk_norm={has_qk_norm} tie_lm={tie_lm} rope={rope_theta:.0f} | shards={loader.n_shards}", flush=True)

    resume_dir = Path(args.resume_dir) if args.resume_dir else None
    if resume_dir:
        resume_dir.mkdir(parents=True, exist_ok=True)

    # Calibration & Reference prompt setup
    cal_ids = build_calibration_ids(tok, args.cal_seqs, args.cal_len)
    ref_ids = tok.encode("def parse_config(path, defaults=None):\n    ", add_special_tokens=False)
    eng_ids = tok.encode("The theory of general relativity describes gravity as", add_special_tokens=False)
    n_cal_tok = args.cal_seqs * args.cal_len

    # Quantize embed_tokens (Group-32 INT8)
    wte_q, wte_sc, wte_deq = quant_g32_int8_np(loader.get("model.embed_tokens.weight"))
    H_cal = F.embedding(cal_ids, wte_deq).to(torch.float16).contiguous()  # [N, S, d] on CPU
    H_ref = F.embedding(torch.tensor([ref_ids], dtype=torch.long), wte_deq).float().to(device)  # [1, R, d]
    del wte_deq

    ln_f_w = loader.get("model.norm.weight").float().contiguous()
    if not tie_lm:
        lm_q, lm_sc, lm_deq = quant_g32_int8_np(loader.get("lm_head.weight"))
    else:
        lm_q, lm_sc, lm_deq = None, None, None

    # Pre-build payload buffer (128B header written at end)
    buf = bytearray()
    def write_aligned(b: bytes):
        buf.extend(b)
        pad = align64(len(buf)) - len(buf)
        if pad:
            buf.extend(b"\x00" * pad)

    write_aligned(wte_q.tobytes())
    write_aligned(wte_sc.astype("<f2").tobytes())
    write_aligned(ln_f_w.numpy().astype("<f4").tobytes())
    if not tie_lm:
        write_aligned(lm_q.tobytes())
        write_aligned(lm_sc.astype("<f2").tobytes())
    del wte_q, wte_sc, lm_q, lm_sc

    cos_cal, sin_cal = build_rope_cache(args.cal_len, hd, rope_theta, device)
    cos_ref, sin_ref = build_rope_cache(len(ref_ids), hd, rope_theta, device)

    # Precompute future shard map for streaming deletion
    def future_shards(after_layer: int):
        need = set()
        for nl in range(after_layer + 1, n_layers):
            need.update(loader.shards_for_prefix(f"model.layers.{nl}."))
        return need

    for l in range(n_layers):
        tl0 = time.time()
        if l + 1 < n_layers:
            loader.prefetch_shards(loader.shards_for_prefix(f"model.layers.{l + 1}."))

        pre = f"model.layers.{l}."
        ln1 = loader.get(f"{pre}input_layernorm.weight").float().to(device)
        ln2 = loader.get(f"{pre}post_attention_layernorm.weight").float().to(device)
        qn = loader.get(f"{pre}self_attn.q_norm.weight").float().to(device) if has_qk_norm else None
        kn = loader.get(f"{pre}self_attn.k_norm.weight").float().to(device) if has_qk_norm else None

        def get_bias(name, out_f):
            key = f"{pre}{name}.bias"
            return loader.get(key).float().to(device) if loader.has(key) else torch.zeros(out_f, device=device, dtype=torch.float32)

        bq = get_bias("self_attn.q_proj", q_out)
        bk = get_bias("self_attn.k_proj", kv_dim)
        bv = get_bias("self_attn.v_proj", kv_dim)
        bo = get_bias("self_attn.o_proj", d)
        bg = get_bias("mlp.gate_proj", inter)
        bu = get_bias("mlp.up_proj", inter)
        bd = get_bias("mlp.down_proj", d)

        wq_cpu = loader.get(f"{pre}self_attn.q_proj.weight")
        wk_cpu = loader.get(f"{pre}self_attn.k_proj.weight")
        wv_cpu = loader.get(f"{pre}self_attn.v_proj.weight")
        wo_cpu = loader.get(f"{pre}self_attn.o_proj.weight")
        wg_cpu = loader.get(f"{pre}mlp.gate_proj.weight")
        wu_cpu = loader.get(f"{pre}mlp.up_proj.weight")
        wd_cpu = loader.get(f"{pre}mlp.down_proj.weight")

        # Pass A: Collect H_qkv and H_o on current quantized activations
        H_qkv = torch.zeros((d, d), device=device, dtype=torch.float32)
        H_o = torch.zeros((q_out, q_out), device=device, dtype=torch.float32)
        wq_d = wq_cpu.to(device=device, dtype=torch.bfloat16)
        wk_d = wk_cpu.to(device=device, dtype=torch.bfloat16)
        wv_d = wv_cpu.to(device=device, dtype=torch.bfloat16)

        for i in range(args.cal_seqs):
            x = H_cal[i : i + 1].to(device=device, dtype=torch.bfloat16)
            xn = rms_norm(x, ln1, rms_eps)
            xnf = xn.view(-1, d).float()
            H_qkv.addmm_(xnf.t(), xnf)

            q = F.linear(xn, wq_d, bq.to(torch.bfloat16)).view(1, args.cal_len, n_heads, hd).transpose(1, 2)
            k = F.linear(xn, wk_d, bk.to(torch.bfloat16)).view(1, args.cal_len, n_kv, hd).transpose(1, 2)
            v = F.linear(xn, wv_d, bv.to(torch.bfloat16)).view(1, args.cal_len, n_kv, hd).transpose(1, 2)
            if has_qk_norm:
                q = rms_norm(q, qn, rms_eps)
                k = rms_norm(k, kn, rms_eps)
            q = apply_rope(q, cos_cal, sin_cal)
            k = apply_rope(k, cos_cal, sin_cal)
            ao = gqa_sdpa(q, k, v, n_heads, n_kv).transpose(1, 2).contiguous().view(-1, q_out).float()
            H_o.addmm_(ao.t(), ao)
        del wq_d, wk_d, wv_d

        # Quantize Q, K, V, O with Reverse-Cholesky LDLQ
        ix_qkv, R_qkv, U_qkv = prepare_hessian_factor(H_qkv, n_cal_tok, args.damp)
        del H_qkv
        q_res = quantize_linear_ldlq(wq_cpu, ix_qkv, R_qkv, U_qkv, v_dim=v_dim, beam=args.beam, km_iters=args.km_iters)
        k_res = quantize_linear_ldlq(wk_cpu, ix_qkv, R_qkv, U_qkv, v_dim=v_dim, beam=args.beam, km_iters=args.km_iters)
        v_res = quantize_linear_ldlq(wv_cpu, ix_qkv, R_qkv, U_qkv, v_dim=v_dim, beam=args.beam, km_iters=args.km_iters)
        del R_qkv, U_qkv, wq_cpu, wk_cpu, wv_cpu

        ix_o, R_o, U_o = prepare_hessian_factor(H_o, n_cal_tok, args.damp)
        del H_o
        o_res = quantize_linear_ldlq(wo_cpu, ix_o, R_o, U_o, v_dim=v_dim, beam=args.beam, km_iters=args.km_iters)
        del R_o, U_o, wo_cpu

        # Pass B: Advance H_cal through quantized Attention, collect H_mlp and H_down
        H_mlp = torch.zeros((d, d), device=device, dtype=torch.float32)
        H_dn = torch.zeros((inter, inter), device=device, dtype=torch.float32)
        wq_q = q_res[5].to(torch.bfloat16)
        wk_q = k_res[5].to(torch.bfloat16)
        wv_q = v_res[5].to(torch.bfloat16)
        wo_q = o_res[5].to(torch.bfloat16)
        wg_d = wg_cpu.to(device=device, dtype=torch.bfloat16)
        wu_d = wu_cpu.to(device=device, dtype=torch.bfloat16)
        H_mid_cal = torch.empty_like(H_cal)

        for i in range(args.cal_seqs):
            x = H_cal[i : i + 1].to(device=device, dtype=torch.bfloat16)
            xn = rms_norm(x, ln1, rms_eps)
            q = F.linear(xn, wq_q, bq.to(torch.bfloat16)).view(1, args.cal_len, n_heads, hd).transpose(1, 2)
            k = F.linear(xn, wk_q, bk.to(torch.bfloat16)).view(1, args.cal_len, n_kv, hd).transpose(1, 2)
            v = F.linear(xn, wv_q, bv.to(torch.bfloat16)).view(1, args.cal_len, n_kv, hd).transpose(1, 2)
            if has_qk_norm:
                q = rms_norm(q, qn, rms_eps)
                k = rms_norm(k, kn, rms_eps)
            q = apply_rope(q, cos_cal, sin_cal)
            k = apply_rope(k, cos_cal, sin_cal)
            ao = gqa_sdpa(q, k, v, n_heads, n_kv).transpose(1, 2).contiguous().view(1, args.cal_len, q_out)
            h1 = x + F.linear(ao, wo_q, bo.to(torch.bfloat16))
            H_mid_cal[i] = h1[0].to(torch.float16).cpu()

            xn2 = rms_norm(h1, ln2, rms_eps)
            xn2f = xn2.view(-1, d).float()
            H_mlp.addmm_(xn2f.t(), xn2f)
            act = (F.silu(F.linear(xn2, wg_d, bg.to(torch.bfloat16))) * F.linear(xn2, wu_d, bu.to(torch.bfloat16))).view(-1, inter).float()
            H_dn.addmm_(act.t(), act)
        del wg_d, wu_d

        # Quantize Gate, Up, Down
        ix_mlp, R_mlp, U_mlp = prepare_hessian_factor(H_mlp, n_cal_tok, args.damp)
        del H_mlp
        g_res = quantize_linear_ldlq(wg_cpu, ix_mlp, R_mlp, U_mlp, v_dim=v_dim, beam=args.beam, km_iters=args.km_iters)
        u_res = quantize_linear_ldlq(wu_cpu, ix_mlp, R_mlp, U_mlp, v_dim=v_dim, beam=args.beam, km_iters=args.km_iters)
        del R_mlp, U_mlp, wg_cpu, wu_cpu

        ix_dn, R_dn, U_dn = prepare_hessian_factor(H_dn, n_cal_tok, args.damp)
        del H_dn
        dn_res = quantize_linear_ldlq(wd_cpu, ix_dn, R_dn, U_dn, v_dim=v_dim, beam=args.beam, km_iters=args.km_iters)
        del R_dn, U_dn, wd_cpu

        # Pass C: Advance H_cal through quantized MLP + track DeltaRelMSE vs FP32 teacher step
        wg_q = g_res[5].to(torch.bfloat16)
        wu_q = u_res[5].to(torch.bfloat16)
        wd_q = dn_res[5].to(torch.bfloat16)
        for i in range(args.cal_seqs):
            h1 = H_mid_cal[i : i + 1].to(device=device, dtype=torch.bfloat16)
            xn2 = rms_norm(h1, ln2, rms_eps)
            ff = F.linear(F.silu(F.linear(xn2, wg_q, bg.to(torch.bfloat16))) * F.linear(xn2, wu_q, bu.to(torch.bfloat16)), wd_q, bd.to(torch.bfloat16))
            H_cal[i] = (h1 + ff)[0].to(torch.float16).cpu()
        del H_mid_cal

        # Advance H_ref in FP32 with exact quantized weights for 1.0000 Metal parity check
        xn_r = rms_norm(H_ref, ln1, rms_eps)
        qr = F.linear(xn_r, q_res[5], bq).view(1, len(ref_ids), n_heads, hd).transpose(1, 2)
        kr = F.linear(xn_r, k_res[5], bk).view(1, len(ref_ids), n_kv, hd).transpose(1, 2)
        vr = F.linear(xn_r, v_res[5], bv).view(1, len(ref_ids), n_kv, hd).transpose(1, 2)
        if has_qk_norm:
            qr = rms_norm(qr, qn, rms_eps)
            kr = rms_norm(kr, kn, rms_eps)
        qr = apply_rope(qr, cos_ref, sin_ref)
        kr = apply_rope(kr, cos_ref, sin_ref)
        aor = gqa_sdpa(qr, kr, vr, n_heads, n_kv).transpose(1, 2).contiguous().view(1, len(ref_ids), q_out)
        H_ref = H_ref + F.linear(aor, o_res[5], bo)
        xn2_r = rms_norm(H_ref, ln2, rms_eps)
        H_ref = H_ref + F.linear(F.silu(F.linear(xn2_r, g_res[5], bg)) * F.linear(xn2_r, u_res[5], bu), dn_res[5], bd)

        # Serialize layer into F3BL payload
        write_aligned(ln1.cpu().numpy().astype("<f4").tobytes())
        write_aligned(ln2.cpu().numpy().astype("<f4").tobytes())
        if has_qk_norm:
            write_aligned(qn.cpu().numpy().astype("<f4").tobytes())
            write_aligned(kn.cpu().numpy().astype("<f4").tobytes())

        for res, b_t in [(q_res, bq), (k_res, bk), (v_res, bv), (o_res, bo), (g_res, bg), (u_res, bu), (dn_res, bd)]:
            c0_u8, c1_u8, cb16, ix16, ao16, _ = res
            write_aligned(pack_codes4_2d(c0_u8, c1_u8).tobytes())
            write_aligned(cb16.numpy().astype("<f2").tobytes())
            write_aligned(ix16.numpy().astype("<f2").tobytes())
            write_aligned(ao16.numpy().astype("<f2").tobytes())
            write_aligned(b_t.cpu().numpy().astype("<f4").tobytes())

        del q_res, k_res, v_res, o_res, g_res, u_res, dn_res, wq_q, wk_q, wv_q, wo_q, wg_q, wu_q, wd_q
        loader.release_unused_shards(future_shards(l))
        if device == "mps":
            torch.mps.empty_cache()
        print(f"  Layer {l:02d}/{n_layers - 1:02d} done in {time.time() - tl0:5.1f}s | max|h|={float(H_cal.abs().max()):6.1f}", flush=True)

    # Compute exact FP32 reference logits for parity check
    h_last = rms_norm(H_ref[:, -1:, :], ln_f_w.to(device), rms_eps).squeeze(0).squeeze(0).cpu()
    if lm_deq is None:
        _, _, lm_deq = quant_g32_int8_np(loader.get("model.embed_tokens.weight"))
    ref_logits = (lm_deq.float() @ h_last.float()).numpy().astype("<f4")
    del lm_deq

    # Build vocab table
    vocab_bytes = bytearray()
    vocab_offs = [0]
    n_tok = len(tok)
    for i in range(V):
        s = tok.decode([i], skip_special_tokens=False) if i < n_tok else ""
        vocab_bytes.extend(s.encode("utf-8", errors="ignore"))
        vocab_offs.append(len(vocab_bytes))

    payload_bytes = len(buf)
    hdr = struct.pack(
        "<24I",
        0x4633424C, f3bl_ver, V, args.max_seq, d, n_heads, n_kv, hd, n_layers, inter,
        v_dim, 2, 1 if tie_lm else 0,
        struct.unpack("<I", struct.pack("<f", rms_eps))[0],
        struct.unpack("<I", struct.pack("<f", rope_theta))[0],
        payload_bytes & 0xFFFFFFFF, (payload_bytes >> 32) & 0xFFFFFFFF,
        len(ref_ids), len(eng_ids), 1,
        1 if has_qk_norm else 0, q_out, 0, 0,
    )
    hdr = hdr + b"\x00" * (128 - len(hdr))

    with open(out_path, "wb") as f:
        f.write(hdr)
        f.write(buf)
        f.write(struct.pack("<I", 0x53454E54))
        f.write(np.array(ref_ids, dtype="<u4").tobytes())
        f.write(np.array(eng_ids, dtype="<u4").tobytes())
        f.write(ref_logits.tobytes())
        f.write(np.array(vocab_offs, dtype="<u4").tobytes())
        f.write(vocab_bytes)
        cur = f.tell()
        pad16k = align16k(cur) - cur
        if pad16k:
            f.write(b"\x00" * pad16k)

    print(f"\nDONE -> {out_path} ({(cur + pad16k)/1e6:.2f} MB, F3BL v{f3bl_ver}) in {(time.time() - t0)/60:.1f} min", flush=True)


# ============================================================================
# 6. Sparse MoE Converter -> F3BM v1 (Qwen3-MoE / Qwen3-Coder-30B-A3B)
# ============================================================================

def compute_f3bm_layout(cfg):
    nL = int(cfg.num_hidden_layers)
    d = int(cfg.hidden_size)
    n_heads = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    hd = int(getattr(cfg, "head_dim", None) or (d // n_heads))
    q_out = n_heads * hd
    kv_out = n_kv * hd
    n_exp = int(cfg.num_experts)
    inter = int(cfg.moe_intermediate_size)
    V = int(cfg.vocab_size)

    off = 0
    layer_offs = {}
    for name, nb in [
        ("in_norm",   d * 4), ("post_norm", d * 4), ("q_norm", hd * 4), ("k_norm", hd * 4),
        ("router_w",  n_exp * d * 2),
        ("q_codes4",  (d // 32) * q_out * 8), ("q_cb", 2 * 256 * 8 * 2), ("q_ix", d * 2), ("q_ao", q_out * 2),
        ("k_codes4",  (d // 32) * kv_out * 8), ("k_cb", 2 * 256 * 8 * 2), ("k_ix", d * 2), ("k_ao", kv_out * 2),
        ("v_codes4",  (d // 32) * kv_out * 8), ("v_cb", 2 * 256 * 8 * 2), ("v_ix", d * 2), ("v_ao", kv_out * 2),
        ("o_codes4",  (q_out // 32) * d * 8), ("o_cb", 2 * 256 * 8 * 2), ("o_ix", q_out * 2), ("o_ao", d * 2),
        ("g_codes4",  n_exp * (d // 32) * inter * 8), ("g_cb", 2 * 256 * 8 * 2), ("g_ix", d * 2), ("g_ao", n_exp * inter * 2),
        ("u_codes4",  n_exp * (d // 32) * inter * 8), ("u_cb", 2 * 256 * 8 * 2), ("u_ix", d * 2), ("u_ao", n_exp * inter * 2),
        ("dn_codes4", n_exp * (inter // 32) * d * 8), ("dn_cb", n_exp * 2 * 256 * 8 * 2), ("dn_ix", n_exp * inter * 2), ("dn_ao", n_exp * d * 2),
    ]:
        st = align64(off)
        off = st + nb
        layer_offs[name] = (st, nb)

    layer_stride = align16k(off)
    off_layers = ALIGN16K
    off_emb_q  = align16k(off_layers + nL * layer_stride)
    off_emb_sc = align16k(off_emb_q + V * d)
    off_lm_q   = align16k(off_emb_sc + V * (d // 32) * 2)
    off_lm_sc  = align16k(off_lm_q + V * d)
    off_fnorm  = align16k(off_lm_sc + V * (d // 32) * 2)
    off_ref    = align16k(off_fnorm + d * 4)
    off_vocab  = align16k(off_ref + 4 * 4 + V * 4)
    return {
        "layer_offs": layer_offs, "layer_stride": layer_stride, "off_layers": off_layers,
        "off_emb_q": off_emb_q, "off_emb_sc": off_emb_sc, "off_lm_q": off_lm_q, "off_lm_sc": off_lm_sc,
        "off_fnorm": off_fnorm, "off_ref": off_ref, "off_vocab": off_vocab,
    }


@torch.no_grad()
def convert_moe(repo_or_dir: str, out_path: str, cfg, tok, loader: StreamingWeightLoader, args):
    t0 = time.time()
    nL = int(cfg.num_hidden_layers)
    d = int(cfg.hidden_size)
    n_heads = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    hd = int(getattr(cfg, "head_dim", None) or (d // n_heads))
    q_out, kv_out = n_heads * hd, n_kv * hd
    n_exp = int(cfg.num_experts)
    top_k = int(cfg.num_experts_per_tok)
    inter = int(cfg.moe_intermediate_size)
    V = int(cfg.vocab_size)
    norm_topk = bool(getattr(cfg, "norm_topk_prob", True))
    rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
    rope_theta = get_rope_theta(cfg)
    has_qk_norm = loader.has("model.layers.0.self_attn.q_norm.weight")
    layout = compute_f3bm_layout(cfg)
    n_cal_tok = args.cal_seqs * args.cal_len

    print(f"\n[MoE F3BM v1] {repo_or_dir}")
    print(f"  {nL}L d={d} q_out={q_out} H={n_heads}/{n_kv} hd={hd} E={n_exp}(top-{top_k}) inter={inter} V={V} | "
          f"delete_shards={loader.delete_shards} | shards={loader.n_shards}", flush=True)

    resume_dir = Path(args.resume_dir) if args.resume_dir else None
    if resume_dir:
        resume_dir.mkdir(parents=True, exist_ok=True)

    cal_ids = build_calibration_ids(tok, args.cal_seqs, args.cal_len)
    ref_ids = tok.encode("The theory of general", add_special_tokens=False)[:4]
    while len(ref_ids) < 4:
        ref_ids.append(ref_ids[-1])

    # Pre-allocate / open output file for random-access 16KB-aligned layer writes
    if not os.path.exists(out_path):
        open(out_path, "wb").close()
    fout = open(out_path, "r+b")

    # Quantize embed_tokens + write immediately
    emb_q, emb_sc, emb_deq = quant_g32_int8_np(loader.get("model.embed_tokens.weight"))
    fout.seek(layout["off_emb_q"]); fout.write(emb_q.tobytes())
    fout.seek(layout["off_emb_sc"]); fout.write(emb_sc.astype("<f2").tobytes())
    del emb_q, emb_sc

    H_cal = F.embedding(cal_ids, emb_deq).to(torch.float16).contiguous()
    H_ref = F.embedding(torch.tensor([ref_ids], dtype=torch.long), emb_deq).float().to(device)
    del emb_deq

    cos_cal, sin_cal = build_rope_cache(args.cal_len, hd, rope_theta, device)
    cos_ref, sin_ref = build_rope_cache(4, hd, rope_theta, device)

    def future_shards(after_layer: int):
        need = set()
        for nl in range(after_layer + 1, nL):
            need.update(loader.shards_for_prefix(f"model.layers.{nl}."))
        for k in ("model.norm.weight", "lm_head.weight", "model.embed_tokens.weight"):
            if loader.weight_map and k in loader.weight_map:
                need.add(loader.weight_map[k])
        return need

    # Optional resume from last completed layer
    start_layer = 0
    if resume_dir and (resume_dir / "state.pt").exists():
        st = torch.load(resume_dir / "state.pt", map_location="cpu", weights_only=False)
        start_layer = int(st["next_layer"])
        H_cal = st["H_cal"]
        H_ref = st["H_ref"].to(device)
        print(f"  [RESUME] Continuing from layer {start_layer}/{nL}", flush=True)

    for l in range(start_layer, nL):
        tl0 = time.time()
        if l + 1 < nL:
            loader.prefetch_shards(loader.shards_for_prefix(f"model.layers.{l + 1}."))

        pre = f"model.layers.{l}."
        ln1 = loader.get(f"{pre}input_layernorm.weight").float().to(device)
        ln2 = loader.get(f"{pre}post_attention_layernorm.weight").float().to(device)
        qn = loader.get(f"{pre}self_attn.q_norm.weight").float().to(device) if has_qk_norm else torch.ones(hd, device=device)
        kn = loader.get(f"{pre}self_attn.k_norm.weight").float().to(device) if has_qk_norm else torch.ones(hd, device=device)
        rw = loader.get(f"{pre}mlp.gate.weight").to(torch.float16).to(device)  # [E, d]

        wq_cpu = loader.get(f"{pre}self_attn.q_proj.weight")
        wk_cpu = loader.get(f"{pre}self_attn.k_proj.weight")
        wv_cpu = loader.get(f"{pre}self_attn.v_proj.weight")
        wo_cpu = loader.get(f"{pre}self_attn.o_proj.weight")

        # Pass A: Attention Hessians
        H_qkv = torch.zeros((d, d), device=device, dtype=torch.float32)
        H_o = torch.zeros((q_out, q_out), device=device, dtype=torch.float32)
        wq_d, wk_d, wv_d = wq_cpu.to(device, torch.bfloat16), wk_cpu.to(device, torch.bfloat16), wv_cpu.to(device, torch.bfloat16)
        for i in range(args.cal_seqs):
            x = H_cal[i : i + 1].to(device, torch.bfloat16)
            xn = rms_norm(x, ln1, rms_eps)
            xnf = xn.view(-1, d).float()
            H_qkv.addmm_(xnf.t(), xnf)
            q = rms_norm(F.linear(xn, wq_d).view(1, args.cal_len, n_heads, hd).transpose(1, 2), qn, rms_eps)
            k = rms_norm(F.linear(xn, wk_d).view(1, args.cal_len, n_kv, hd).transpose(1, 2), kn, rms_eps)
            v = F.linear(xn, wv_d).view(1, args.cal_len, n_kv, hd).transpose(1, 2)
            ao = gqa_sdpa(apply_rope(q, cos_cal, sin_cal), apply_rope(k, cos_cal, sin_cal), v, n_heads, n_kv)
            aof = ao.transpose(1, 2).contiguous().view(-1, q_out).float()
            H_o.addmm_(aof.t(), aof)
        del wq_d, wk_d, wv_d

        ix_qkv, R_qkv, U_qkv = prepare_hessian_factor(H_qkv, n_cal_tok, args.damp); del H_qkv
        q_res = quantize_linear_ldlq(wq_cpu, ix_qkv, R_qkv, U_qkv, beam=args.beam, km_iters=args.km_iters)
        k_res = quantize_linear_ldlq(wk_cpu, ix_qkv, R_qkv, U_qkv, beam=args.beam, km_iters=args.km_iters)
        v_res = quantize_linear_ldlq(wv_cpu, ix_qkv, R_qkv, U_qkv, beam=args.beam, km_iters=args.km_iters)
        del R_qkv, U_qkv, wq_cpu, wk_cpu, wv_cpu

        ix_o, R_o, U_o = prepare_hessian_factor(H_o, n_cal_tok, args.damp); del H_o
        o_res = quantize_linear_ldlq(wo_cpu, ix_o, R_o, U_o, beam=args.beam, km_iters=args.km_iters)
        del R_o, U_o, wo_cpu

        # Pass B: Advance through quantized Attention + route tokens to experts + collect H_mlp
        wq_q, wk_q, wv_q, wo_q = [r[5].to(torch.bfloat16) for r in (q_res, k_res, v_res, o_res)]
        H_mid = torch.empty((n_cal_tok, d), dtype=torch.float16)
        X_moe = torch.empty((n_cal_tok, d), dtype=torch.float16)
        H_mlp = torch.zeros((d, d), device=device, dtype=torch.float32)
        exp_toks = defaultdict(list)
        exp_wts = defaultdict(list)

        for i in range(args.cal_seqs):
            x = H_cal[i : i + 1].to(device, torch.bfloat16)
            xn = rms_norm(x, ln1, rms_eps)
            q = rms_norm(F.linear(xn, wq_q).view(1, args.cal_len, n_heads, hd).transpose(1, 2), qn, rms_eps)
            k = rms_norm(F.linear(xn, wk_q).view(1, args.cal_len, n_kv, hd).transpose(1, 2), kn, rms_eps)
            v = F.linear(xn, wv_q).view(1, args.cal_len, n_kv, hd).transpose(1, 2)
            ao = gqa_sdpa(apply_rope(q, cos_cal, sin_cal), apply_rope(k, cos_cal, sin_cal), v, n_heads, n_kv).transpose(1, 2).contiguous().view(1, args.cal_len, q_out)
            h1 = x + F.linear(ao, wo_q)
            st_i, en_i = i * args.cal_len, (i + 1) * args.cal_len
            H_mid[st_i:en_i] = h1[0].to(torch.float16).cpu()

            xn2 = rms_norm(h1, ln2, rms_eps).view(args.cal_len, d)
            X_moe[st_i:en_i] = xn2.to(torch.float16).cpu()
            xn2f = xn2.float()
            H_mlp.addmm_(xn2f.t(), xn2f)

            probs = F.softmax(F.linear(xn2f, rw.float()), dim=-1)
            tw, te = torch.topk(probs, top_k, dim=-1)
            if norm_topk:
                tw = tw / tw.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            te_c, tw_c = te.cpu().numpy(), tw.cpu().numpy()
            for t_loc in range(args.cal_len):
                g_tok = st_i + t_loc
                for k_i in range(top_k):
                    e_id = int(te_c[t_loc, k_i])
                    exp_toks[e_id].append(g_tok)
                    exp_wts[e_id].append(float(tw_c[t_loc, k_i]))
        del wq_q, wk_q, wv_q, wo_q

        # Advance H_ref through quantized attention
        xn_r = rms_norm(H_ref, ln1, rms_eps)
        qr = rms_norm(F.linear(xn_r, q_res[5]).view(1, 4, n_heads, hd).transpose(1, 2), qn, rms_eps)
        kr = rms_norm(F.linear(xn_r, k_res[5]).view(1, 4, n_kv, hd).transpose(1, 2), kn, rms_eps)
        vr = F.linear(xn_r, v_res[5]).view(1, 4, n_kv, hd).transpose(1, 2)
        aor = gqa_sdpa(apply_rope(qr, cos_ref, sin_ref), apply_rope(kr, cos_ref, sin_ref), vr, n_heads, n_kv).transpose(1, 2).contiguous().view(1, 4, q_out)
        H_ref = H_ref + F.linear(aor, o_res[5])
        xn2_r = rms_norm(H_ref, ln2, rms_eps).view(4, d)
        probs_r = F.softmax(F.linear(xn2_r, rw.float()), dim=-1)
        tw_r, te_r = torch.topk(probs_r, top_k, dim=-1)
        if norm_topk:
            tw_r = tw_r / tw_r.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        ref_moe_acc = torch.zeros((4, d), device=device, dtype=torch.float32)

        # Shared-codebook Gate & Up LDLQ + per-expert Down LDLQ
        ix_mlp, R_mlp, U_mlp = prepare_hessian_factor(H_mlp, n_cal_tok, args.damp); del H_mlp
        x_rms_mlp = (1.0 / ix_mlp.to(torch.float16).float().clamp(min=1e-4))

        # Sample balanced normalized chunks from all 128 experts to train shared g_cb & u_cb
        g_samp, u_samp = [], []
        for e in range(n_exp):
            wg = loader.get(f"{pre}mlp.experts.{e}.gate_proj.weight").float() * x_rms_mlp.unsqueeze(0)
            wg = wg / wg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)
            g_samp.append(wg.reshape(-1, 8)[torch.randperm(wg.numel() // 8)[:512]])
            wu = loader.get(f"{pre}mlp.experts.{e}.up_proj.weight").float() * x_rms_mlp.unsqueeze(0)
            wu = wu / wu.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)
            u_samp.append(wu.reshape(-1, 8)[torch.randperm(wu.numel() // 8)[:512]])
        g_cb16 = train_residual_codebooks(torch.cat(g_samp, dim=0).to(device), v_dim=8, k=256, iters=args.km_iters)
        u_cb16 = train_residual_codebooks(torch.cat(u_samp, dim=0).to(device), v_dim=8, k=256, iters=args.km_iters)
        del g_samp, u_samp

        g_codes_all = np.empty((n_exp, d // 32, inter, 2), dtype="<u4")
        u_codes_all = np.empty((n_exp, d // 32, inter, 2), dtype="<u4")
        dn_codes_all = np.empty((n_exp, inter // 32, d, 2), dtype="<u4")
        g_ao_all = np.empty((n_exp, inter), dtype="<f2")
        u_ao_all = np.empty((n_exp, inter), dtype="<f2")
        dn_cb_all = np.empty((n_exp, 2, 256, 8), dtype="<f2")
        dn_ix_all = np.empty((n_exp, inter), dtype="<f2")
        dn_ao_all = np.empty((n_exp, d), dtype="<f2")

        moe_accum = torch.zeros((n_cal_tok, d), dtype=torch.float32)

        for e in range(n_exp):
            wg_cpu = loader.get(f"{pre}mlp.experts.{e}.gate_proj.weight")
            wu_cpu = loader.get(f"{pre}mlp.experts.{e}.up_proj.weight")
            wd_cpu = loader.get(f"{pre}mlp.experts.{e}.down_proj.weight")

            gr = quantize_linear_ldlq(wg_cpu, ix_mlp, R_mlp, U_mlp, cb16=g_cb16, beam=args.beam, km_iters=args.km_iters)
            ur = quantize_linear_ldlq(wu_cpu, ix_mlp, R_mlp, U_mlp, cb16=u_cb16, beam=args.beam, km_iters=args.km_iters)
            g_codes_all[e] = pack_codes4_2d(gr[0], gr[1]); g_ao_all[e] = gr[4].numpy().astype("<f2")
            u_codes_all[e] = pack_codes4_2d(ur[0], ur[1]); u_ao_all[e] = ur[4].numpy().astype("<f2")

            t_list = exp_toks.get(e, [])
            if len(t_list) > 0:
                idx_t = torch.tensor(t_list, dtype=torch.long)
                xe = X_moe[idx_t].to(device, torch.float32)
                act_e = F.silu(F.linear(xe, gr[5])) * F.linear(xe, ur[5])
                H_e = act_e.t() @ act_e
                ix_e, R_e, U_e = prepare_hessian_factor(H_e, len(t_list), args.damp)
                del H_e
            else:
                ix_e, R_e, U_e = prepare_hessian_factor(torch.zeros((inter, inter)), 0, args.damp)

            dnr = quantize_linear_ldlq(wd_cpu, ix_e, R_e, U_e, beam=args.beam, km_iters=args.km_iters)
            dn_codes_all[e] = pack_codes4_2d(dnr[0], dnr[1])
            dn_cb_all[e] = dnr[2].numpy().astype("<f2")
            dn_ix_all[e] = dnr[3].numpy().astype("<f2")
            dn_ao_all[e] = dnr[4].numpy().astype("<f2")

            if len(t_list) > 0:
                wt_t = torch.tensor(exp_wts[e], device=device, dtype=torch.float32).unsqueeze(-1)
                out_e = (F.linear(act_e, dnr[5]) * wt_t).cpu()
                moe_accum.index_add_(0, idx_t, out_e)
                del xe, act_e, out_e

            # Reference prompt MoE accumulation
            for rt in range(4):
                for rk in range(top_k):
                    if int(te_r[rt, rk].item()) == e:
                        xr = xn2_r[rt : rt + 1]
                        ar = F.silu(F.linear(xr, gr[5])) * F.linear(xr, ur[5])
                        ref_moe_acc[rt] += F.linear(ar, dnr[5]).squeeze(0) * tw_r[rt, rk]

            del gr, ur, dnr, wg_cpu, wu_cpu, wd_cpu

        H_cal = (H_mid.float() + moe_accum).to(torch.float16).view(args.cal_seqs, args.cal_len, d).contiguous()
        H_ref = H_ref + ref_moe_acc.unsqueeze(0)
        del H_mid, X_moe, moe_accum, R_mlp, U_mlp

        # Write 16KB-aligned layer slab directly into .f3bm
        slab = bytearray(layout["layer_stride"])
        lo = layout["layer_offs"]
        def put(name, raw: bytes):
            st, nb = lo[name]
            assert len(raw) == nb, f"{name}: got {len(raw)} vs {nb}"
            slab[st : st + nb] = raw

        put("in_norm", ln1.cpu().numpy().astype("<f4").tobytes())
        put("post_norm", ln2.cpu().numpy().astype("<f4").tobytes())
        put("q_norm", qn.cpu().numpy().astype("<f4").tobytes())
        put("k_norm", kn.cpu().numpy().astype("<f4").tobytes())
        put("router_w", rw.cpu().numpy().astype("<f2").tobytes())
        for pfx, r in [("q", q_res), ("k", k_res), ("v", v_res), ("o", o_res)]:
            put(f"{pfx}_codes4", pack_codes4_2d(r[0], r[1]).tobytes())
            put(f"{pfx}_cb", r[2].numpy().astype("<f2").tobytes())
            put(f"{pfx}_ix", r[3].numpy().astype("<f2").tobytes())
            put(f"{pfx}_ao", r[4].numpy().astype("<f2").tobytes())
        put("g_codes4", g_codes_all.tobytes()); put("g_cb", g_cb16.cpu().numpy().astype("<f2").tobytes())
        put("g_ix", ix_mlp.to(torch.float16).numpy().astype("<f2").tobytes()); put("g_ao", g_ao_all.tobytes())
        put("u_codes4", u_codes_all.tobytes()); put("u_cb", u_cb16.cpu().numpy().astype("<f2").tobytes())
        put("u_ix", ix_mlp.to(torch.float16).numpy().astype("<f2").tobytes()); put("u_ao", u_ao_all.tobytes())
        put("dn_codes4", dn_codes_all.tobytes()); put("dn_cb", dn_cb_all.tobytes())
        put("dn_ix", dn_ix_all.tobytes()); put("dn_ao", dn_ao_all.tobytes())

        fout.seek(layout["off_layers"] + l * layout["layer_stride"])
        fout.write(slab)
        fout.flush()

        if resume_dir:
            torch.save({"next_layer": l + 1, "H_cal": H_cal, "H_ref": H_ref.cpu()}, resume_dir / "state.pt")

        del slab, g_codes_all, u_codes_all, dn_codes_all, q_res, k_res, v_res, o_res
        loader.release_unused_shards(future_shards(l))
        if device == "mps":
            torch.mps.empty_cache()
        print(f"  Layer {l:02d}/{nL - 1:02d} done in {time.time() - tl0:5.1f}s | max|h|={float(H_cal.abs().max()):6.1f}", flush=True)

    # Final norm, lm_head, reference logits, vocab, and 16KB F3BM header
    fnorm = loader.get("model.norm.weight").float()
    lm_w = loader.get("lm_head.weight") if loader.has("lm_head.weight") else loader.get("model.embed_tokens.weight")
    lm_q, lm_sc, lm_deq = quant_g32_int8_np(lm_w)
    fout.seek(layout["off_lm_q"]); fout.write(lm_q.tobytes())
    fout.seek(layout["off_lm_sc"]); fout.write(lm_sc.astype("<f2").tobytes())
    fout.seek(layout["off_fnorm"]); fout.write(fnorm.numpy().astype("<f4").tobytes())

    h_last = rms_norm(H_ref[:, -1:, :], fnorm.to(device), rms_eps).squeeze(0).squeeze(0).cpu()
    ref_logits = (lm_deq.float() @ h_last.float()).numpy().astype("<f4")
    fout.seek(layout["off_ref"])
    fout.write(struct.pack("<4I", *ref_ids))
    fout.write(ref_logits.tobytes())

    vbuf = bytearray(struct.pack("<I", V))
    n_tok = len(tok)
    for i in range(V):
        b = (tok.decode([i], skip_special_tokens=False) if i < n_tok else "").encode("utf-8", errors="ignore")
        if len(b) > 65535:
            b = b[:65535]
        vbuf.extend(struct.pack("<H", len(b)))
        vbuf.extend(b)
    fout.seek(layout["off_vocab"]); fout.write(vbuf)
    total_size = align16k(fout.tell())
    if total_size > fout.tell():
        fout.write(b"\x00" * (total_size - fout.tell()))

    hdr = bytearray(ALIGN16K)
    hdr[0:4] = b"F3BM"
    hdr[4:68] = struct.pack(
        "<16I", 1, nL, d, q_out, kv_out, n_heads, n_kv, hd, n_exp, top_k, inter, V,
        1 if norm_topk else 0, 4, 0, 0
    )
    hdr[68:76] = struct.pack("<2f", rope_theta, rms_eps)
    hdr[80:160] = struct.pack(
        "<10Q",
        layout["off_emb_q"], layout["off_emb_sc"], layout["off_lm_q"], layout["off_lm_sc"],
        layout["off_fnorm"], layout["off_vocab"], layout["off_ref"],
        layout["off_layers"], layout["layer_stride"], total_size,
    )
    fout.seek(0); fout.write(hdr)
    fout.close()
    print(f"\nDONE -> {out_path} ({total_size / 1e9:.3f} GB, F3BM v1) in {(time.time() - t0)/60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Universal TileLUT Disk-Streaming Converter (.f3bl / .f3bm)")
    ap.add_argument("repo", help="Hugging Face repo ID or local model directory")
    ap.add_argument("--out", default=None, help="Output .f3bl or .f3bm path (auto-named if omitted)")
    ap.add_argument("--cal_seqs", type=int, default=32, help="Calibration sequences (default: 32)")
    ap.add_argument("--cal_len", type=int, default=256, help="Tokens per calibration sequence (default: 256)")
    ap.add_argument("--damp", type=float, default=0.05, help="Reverse-Cholesky damping fraction (default: 0.05)")
    ap.add_argument("--beam", type=int, default=8, help="Beam width for 2x256 residual VQ search (default: 8)")
    ap.add_argument("--km_iters", type=int, default=12, help="Lloyd k-means iterations per codebook (default: 12)")
    ap.add_argument("--max_seq", type=int, default=2048, help="KV max_seq stored in F3BL header (default: 2048)")
    ap.add_argument("--resume_dir", default=None, help="Directory for per-layer resume checkpoints (MoE)")
    ap.add_argument("--delete_shards", action="store_true", help="Delete finished HF shards on the fly for tight SSDs")
    ap.add_argument("--cache_dir", default=None, help="Optional HF download cache dir")
    args = ap.parse_args()

    cfg = AutoConfig.from_pretrained(args.repo)
    tok = AutoTokenizer.from_pretrained(args.repo)
    is_moe = int(getattr(cfg, "num_experts", 0) or 0) > 1
    out_path = args.out
    if out_path is None:
        slug = args.repo.rstrip("/").split("/")[-1].lower().replace("-", "_")
        out_path = f"{slug}.{'f3bm' if is_moe else 'f3bl'}"

    loader = StreamingWeightLoader(args.repo, delete_shards=args.delete_shards, cache_dir=args.cache_dir)
    try:
        if is_moe:
            convert_moe(args.repo, out_path, cfg, tok, loader, args)
        else:
            convert_dense(args.repo, out_path, cfg, tok, loader, args)
    finally:
        loader.close()


if __name__ == "__main__":
    main()
