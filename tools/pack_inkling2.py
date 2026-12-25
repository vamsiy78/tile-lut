#!/usr/bin/env python3
"""
FlashInkling Zero-Temp-Disk HTTP Range-Streaming Packer (.ink2 v1)
Streams thinkingmachines/Inkling-2-Mini (NVFP4 + MXFP8 + BF16) directly from Hugging Face
into a single 4096-byte aligned zero-copy mmap container for Apple Silicon Metal 3/4.
"""
import argparse
import json
import math
import os
import struct
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

MAGIC = b"FLIK"
VERSION = 1
ALIGN = 4096

HF_URL = "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors"

# Optimal Gaussian Lloyd-Max codebooks (exact symmetric normal-float levels)
NF2_CB = np.array([-1.5104176, -0.4527800, 0.4527800, 1.5104176], dtype=np.float32)
NF3_CB = np.array([-2.1519456, -1.3439093, -0.7560053, -0.2450942,
                    0.2450942,  0.7560053,  1.3439093,  2.1519456], dtype=np.float32)

# FP4 E2M1 LUT (unsigned 4-bit nibble)
FP4_LUT = np.array([
     0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
], dtype=np.float32)

# FP8 E4M3FN LUT (256 entries)
FP8_LUT = np.zeros(256, dtype=np.float32)
for _b in range(256):
    _sgn = -1.0 if (_b & 0x80) else 1.0
    _exp = (_b >> 3) & 0xF
    _man = _b & 0x7
    if _exp == 0:
        _val = (_man / 8.0) * (2.0 ** -6)
    elif _exp == 15 and _man == 7:
        _val = 0.0
    else:
        _val = (1.0 + _man / 8.0) * (2.0 ** (_exp - 7))
    FP8_LUT[_b] = _sgn * _val


def align_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) & ~(a - 1)


def bf16_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape)


def fetch_range(url: str, start: int, end_inclusive: int, retries: int = 8) -> bytes:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "FlashInkling/1.0",
                    "Range": f"bytes={start}-{end_inclusive}",
                },
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = resp.read()
                expected = end_inclusive - start + 1
                if len(data) != expected:
                    raise IOError(f"Short read: got {len(data)}, expected {expected}")
                return data
        except Exception as e:
            last_err = e
            wait = min(2.0 * (attempt + 1), 15.0)
            print(f"  [retry {attempt+1}/{retries}] range {start}-{end_inclusive}: {e} (sleep {wait:.0f}s)", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Failed to fetch bytes {start}-{end_inclusive}: {last_err}")


class RemoteSafetensors:
    def __init__(self, url: str, meta_dir: Path):
        self.url = url
        hdr_path = meta_dir / "st_header.json"
        off_path = meta_dir / "st_data_offset.txt"
        if hdr_path.exists() and off_path.exists():
            self.hdr = json.loads(hdr_path.read_text())
            self.data_off = int(off_path.read_text().strip())
        else:
            hdr_len = struct.unpack("<Q", fetch_range(url, 0, 7))[0]
            hdr_bytes = fetch_range(url, 8, 8 + hdr_len - 1)
            hdr_path.write_bytes(hdr_bytes)
            self.data_off = 8 + hdr_len
            off_path.write_text(str(self.data_off))
            self.hdr = json.loads(hdr_bytes.decode())
        self.hdr.pop("__metadata__", None)

    def has(self, name: str) -> bool:
        return name in self.hdr

    def shape(self, name: str) -> list[int]:
        return self.hdr[name]["shape"]

    def read_tensor_f32(self, name: str) -> np.ndarray:
        meta = self.hdr[name]
        s0, s1 = meta["data_offsets"]
        raw = fetch_range(self.url, self.data_off + s0, self.data_off + s1 - 1)
        dt = meta["dtype"]
        sh = tuple(meta["shape"])
        if dt == "F32":
            return np.frombuffer(raw, dtype="<f4").reshape(sh).copy()
        if dt == "BF16":
            return bf16_bytes_to_f32(raw, sh)
        if dt == "F16":
            return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(sh)
        raise ValueError(f"Unsupported dtype {dt} for {name}")

    def read_slice_raw(self, name: str, elem_bytes: int, row0: int, nrows: int) -> bytes:
        meta = self.hdr[name]
        s0, _ = meta["data_offsets"]
        sh = meta["shape"]
        row_elems = int(math.prod(sh[1:])) if len(sh) > 1 else 1
        b0 = self.data_off + s0 + row0 * row_elems * elem_bytes
        b1 = b0 + nrows * row_elems * elem_bytes - 1
        return fetch_range(self.url, b0, b1)

    def read_experts_chunk_f32(self, prefix: str, e0: int, ne: int, deinterleave: bool) -> np.ndarray:
        """Fetch & dequantize [ne, R, C] expert weights (NVFP4 or MXFP8) directly to float32."""
        w_name = f"{prefix}_weight"
        s_name = f"{prefix}_weight_scale"
        a_name = f"{prefix}_weight_amax"
        d_name = f"{prefix}_weight_outer_scale_denominator"
        is_nvfp4 = self.has(a_name)
        sh = self.shape(w_name)
        R = sh[1]
        if is_nvfp4:
            C2 = sh[2]
            C = C2 * 2
            q_raw = np.frombuffer(self.read_slice_raw(w_name, 1, e0, ne), dtype=np.uint8).reshape(ne, R, C2)
            sc_raw = np.frombuffer(self.read_slice_raw(s_name, 1, e0, ne), dtype=np.uint8).reshape(ne, R, C // 16)
            amax = np.frombuffer(self.read_slice_raw(a_name, 4, e0, ne), dtype="<f4")
            denom = np.frombuffer(self.read_slice_raw(d_name, 4, 0, 1), dtype="<f4")[0]
            w = np.empty((ne, R, C), dtype=np.float32)
            w[:, :, 0::2] = FP4_LUT[q_raw & 0xF]
            w[:, :, 1::2] = FP4_LUT[q_raw >> 4]
            sf = FP8_LUT[sc_raw] * (amax / denom).reshape(ne, 1, 1)
            w = (w.reshape(ne, R, C // 16, 16) * sf[:, :, :, None]).reshape(ne, R, C)
        else:
            C = sh[2]
            q_raw = np.frombuffer(self.read_slice_raw(w_name, 1, e0, ne), dtype=np.uint8).reshape(ne, R, C)
            sc_raw = np.frombuffer(self.read_slice_raw(s_name, 1, e0, ne), dtype=np.uint8).reshape(ne, R, C // 32)
            e8m0 = np.where(sc_raw == 0, 0.0, np.ldexp(np.ones_like(sc_raw, dtype=np.float32), sc_raw.astype(np.int32) - 127))
            w = (FP8_LUT[q_raw].reshape(ne, R, C // 32, 32) * e8m0[:, :, :, None]).reshape(ne, R, C)

        if deinterleave:
            # Exact transformers Interleave(dim=1, inverse=False): even rows -> gate [0..R/2), odd rows -> up [R/2..R)
            w = w.reshape(ne, R // 2, 2, C).transpose(0, 2, 1, 3).reshape(ne, R, C)
        return np.ascontiguousarray(w)


# ---------------------------------------------------------------------------
# Fast Vectorized Quantizers (Exact Bit-Packed Metal Layouts)
# ---------------------------------------------------------------------------

def quantize_q4_g64_asym(W: np.ndarray) -> tuple[bytes, bytes, bytes]:
    """
    Asymmetric Q4 Group-64: W [..., K] (K % 64 == 0).
    Returns (q_u32_bytes, scale_f16_bytes, bias_f16_bytes).
    Deq: (float(nibble) * scale + bias). 8 nibbles per uint32 (LSB-first).
    """
    assert W.shape[-1] % 64 == 0
    orig = W.reshape(-1, 64).astype(np.float32, copy=False)
    mn = orig.min(axis=1, keepdims=True)
    mx = orig.max(axis=1, keepdims=True)
    sc = np.maximum((mx - mn) / 15.0, 1e-8).astype(np.float32)
    q = np.clip(np.rint((orig - mn) / sc), 0, 15).astype(np.uint32)
    # Pack 8 nibbles -> 1 uint32: shape [N_groups, 8, 8] -> [N_groups, 8]
    q8 = q.reshape(-1, 8, 8)
    packed = (
        q8[:, :, 0]
        | (q8[:, :, 1] << 4)
        | (q8[:, :, 2] << 8)
        | (q8[:, :, 3] << 12)
        | (q8[:, :, 4] << 16)
        | (q8[:, :, 5] << 20)
        | (q8[:, :, 6] << 24)
        | (q8[:, :, 7] << 28)
    ).astype("<u4")
    sc_h = sc.reshape(-1).astype("<f2")
    mn_h = mn.reshape(-1).astype("<f2")
    return packed.tobytes(), sc_h.tobytes(), mn_h.tobytes()


def quantize_nf2_g64(W: np.ndarray) -> tuple[bytes, bytes]:
    """
    NF2 Group-64: 2-bit Normal-Float codebook {-1.5104, -0.4528, +0.4528, +1.5104}.
    2 Lloyd-Max scale refinements using exact midpoint threshold 0.9816.
    Returns (q_u32_bytes [N_groups*4 u32], scale_f16_bytes [N_groups f16]).
    """
    assert W.shape[-1] % 64 == 0
    orig = W.reshape(-1, 64).astype(np.float32, copy=False)
    sc = np.sqrt(np.mean(orig * orig, axis=1, keepdims=True) + 1e-12)
    for _ in range(2):
        inv = 1.0 / np.maximum(sc, 1e-8)
        n = orig * inv
        hi = (np.abs(n) > 0.9815988).astype(np.uint8)
        idx = np.where(n >= 0.0, 2 + hi, 1 - hi)
        cv = NF2_CB[idx]
        sc = np.sum(orig * cv, axis=1, keepdims=True) / (np.sum(cv * cv, axis=1, keepdims=True) + 1e-12)
    # Final quantization with exact FP16 scale
    sc_h = sc.reshape(-1).astype("<f2")
    sc_f = sc_h.astype(np.float32)[:, None]
    n = orig / np.maximum(sc_f, 1e-8)
    hi = (np.abs(n) > 0.9815988).astype(np.uint32)
    idx = np.where(n >= 0.0, 2 + hi, 1 - hi).astype(np.uint32)

    # Pack 16 x 2-bit codes -> 1 uint32 (4 uint32 per group of 64)
    q16 = idx.reshape(-1, 4, 16)
    packed = np.zeros(q16.shape[:2], dtype=np.uint32)
    for k in range(16):
        packed |= q16[:, :, k] << (2 * k)
    return packed.astype("<u4").tobytes(), sc_h.tobytes()


def quantize_nf3_g64(W: np.ndarray) -> tuple[bytes, bytes, bytes]:
    """
    NF3 Group-64 with Bitplane 2+1 Packing (ZERO cross-word splits in Metal!):
      - lo2: uint32[N_groups * 4]  (16 x low-2-bit per uint32)
      - hi1: uint32[N_groups * 2]  (32 x high-1-bit per uint32)
      - s:   half[N_groups]        (1 FP16 scale per 64 weights)
    Exact 3.25 bpw (26 bytes / 64 weights), ~14.95 dB SQNR.
    """
    assert W.shape[-1] % 64 == 0
    orig = W.reshape(-1, 64).astype(np.float32, copy=False)
    sc = np.sqrt(np.mean(orig * orig, axis=1, keepdims=True) + 1e-12)
    for _ in range(2):
        inv = 1.0 / np.maximum(sc, 1e-8)
        n = orig * inv
        a = np.abs(n)
        mag = (a > 0.5005498).astype(np.uint8) + (a > 1.0499573).astype(np.uint8) + (a > 1.7479274).astype(np.uint8)
        idx = np.where(n >= 0.0, 4 + mag, 3 - mag)
        cv = NF3_CB[idx]
        sc = np.sum(orig * cv, axis=1, keepdims=True) / (np.sum(cv * cv, axis=1, keepdims=True) + 1e-12)
    # Final assignment against exact FP16 scale
    sc_h = sc.reshape(-1).astype("<f2")
    sc_f = sc_h.astype(np.float32)[:, None]
    n = orig / np.maximum(sc_f, 1e-8)
    a = np.abs(n)
    mag = (a > 0.5005498).astype(np.uint32) + (a > 1.0499573).astype(np.uint32) + (a > 1.7479274).astype(np.uint32)
    idx = np.where(n >= 0.0, 4 + mag, 3 - mag).astype(np.uint32)

    lo = (idx & 3).reshape(-1, 4, 16)
    lo_pk = np.zeros(lo.shape[:2], dtype=np.uint32)
    for k in range(16):
        lo_pk |= lo[:, :, k] << (2 * k)

    hi = (idx >> 2).reshape(-1, 2, 32)
    hi_pk = np.zeros(hi.shape[:2], dtype=np.uint32)
    for k in range(32):
        hi_pk |= hi[:, :, k] << k

    return lo_pk.astype("<u4").tobytes(), hi_pk.astype("<u4").tobytes(), sc_h.tobytes()


def dequantize_nf3_g64(lo_b: bytes, hi_b: bytes, s_b: bytes, shape: tuple[int, ...]) -> np.ndarray:
    ng = int(math.prod(shape)) // 64
    lo_pk = np.frombuffer(lo_b, dtype="<u4").reshape(ng, 4)
    hi_pk = np.frombuffer(hi_b, dtype="<u4").reshape(ng, 2)
    sc = np.frombuffer(s_b, dtype="<f2").astype(np.float32)[:, None]
    lo = np.empty((ng, 4, 16), dtype=np.uint32)
    for k in range(16):
        lo[:, :, k] = (lo_pk >> (2 * k)) & 3
    hi = np.empty((ng, 2, 32), dtype=np.uint32)
    for k in range(32):
        hi[:, :, k] = (hi_pk >> k) & 1
    idx = lo.reshape(ng, 64) | (hi.reshape(ng, 64) << 2)
    return (NF3_CB[idx] * sc).reshape(shape)


def dequantize_nf2_g64(q_b: bytes, s_b: bytes, shape: tuple[int, ...]) -> np.ndarray:
    ng = int(math.prod(shape)) // 64
    q_pk = np.frombuffer(q_b, dtype="<u4").reshape(ng, 4)
    sc = np.frombuffer(s_b, dtype="<f2").astype(np.float32)[:, None]
    idx = np.empty((ng, 4, 16), dtype=np.uint32)
    for k in range(16):
        idx[:, :, k] = (q_pk >> (2 * k)) & 3
    return (NF2_CB[idx.reshape(ng, 64)] * sc).reshape(shape)


def dequantize_q4_g64_asym(q_b: bytes, s_b: bytes, b_b: bytes, shape: tuple[int, ...]) -> np.ndarray:
    ng = int(math.prod(shape)) // 64
    q_pk = np.frombuffer(q_b, dtype="<u4").reshape(ng, 8)
    sc = np.frombuffer(s_b, dtype="<f2").astype(np.float32)[:, None]
    mn = np.frombuffer(b_b, dtype="<f2").astype(np.float32)[:, None]
    nib = np.empty((ng, 8, 8), dtype=np.float32)
    for k in range(8):
        nib[:, :, k] = ((q_pk >> (4 * k)) & 15).astype(np.float32)
    return (nib.reshape(ng, 64) * sc + mn).reshape(shape)


# ---------------------------------------------------------------------------
# Deterministic Container Layout Planner
# ---------------------------------------------------------------------------

def build_layout(tc: dict, nf3_layers: set[int]) -> dict:
    """Compute exact 4096-aligned offsets for global section + all 24 layers."""
    d = tc["hidden_size"]            # 2304
    nL = tc["num_hidden_layers"]     # 24
    nH = tc["num_attention_heads"]   # 24
    nKv = tc["num_key_value_heads"]  # 8
    hd = tc["head_dim"]              # 128
    qDim = nH * hd                   # 3072
    kvDim = nKv * hd                 # 1024
    dRel = tc["d_rel"]               # 16
    relExt = tc["rel_extent"]        # 1024
    V_emb = tc["vocab_size"]         # 201024
    V_lm = tc["unpadded_vocab_size"] # 200058
    nExp = tc["n_routed_experts"]    # 128
    inter = tc["intermediate_size"]  # 1152
    kConv = tc["sconv_kernel_size"]  # 4
    local_set = set(tc["local_layer_ids"])
    core_s = tc["loop_config"]["core_start"]
    core_e = tc["loop_config"]["core_end"]
    n_core = core_e - core_s         # 12
    g_rank = tc["loop_config"]["gate_rank"] # 64

    def q4_sizes(M, K):
        return M * (K // 8) * 4, M * (K // 64) * 2, M * (K // 64) * 2

    # Global section
    g = {}
    off = 0
    def add_g(name, nbytes):
        nonlocal off
        off = align_up(off, 64)
        g[name] = (off, nbytes)
        off += nbytes

    for pfx, M, K in [("emb", V_emb, d), ("lm", V_lm, d)]:
        sq, ss, sb = q4_sizes(M, K)
        add_g(f"{pfx}_q", sq); add_g(f"{pfx}_s", ss); add_g(f"{pfx}_b", sb)
    add_g("emb_norm", d * 4)
    add_g("final_norm", d * 4)
    add_g("ar_attn_q", nL * 3 * d * 4)
    add_g("ar_mlp_q", nL * d * 4)
    add_g("ar_out_q", d * 4)
    add_g("msg_q", n_core * 4 * d * 4)
    global_size = align_up(off, ALIGN)

    # Layer sections
    layers = []
    for l in range(nL):
        is_full = l not in local_set
        is_loop = core_s <= l < core_e
        exp_bits = 3 if l in nf3_layers else 2
        ld = {"layer": l, "is_full": is_full, "is_loop": is_loop, "exp_bits": exp_bits, "tensors": {}}
        loff = 0
        def add_l(name, nbytes):
            nonlocal loff
            loff = align_up(loff, 64)
            ld["tensors"][name] = (loff, nbytes)
            loff += nbytes

        # Norms (F32)
        for nm in ("q_norm", "k_norm", "v_norm", "mlp_norm"):
            add_l(nm, d * 4)
        # Attention Q4_G64 asymmetric matrices
        for nm, M, K in [
            ("wq", qDim, d), ("gate_attn", qDim, d),
            ("wk", kvDim, d), ("wv", kvDim, d),
            ("wo", d, qDim), ("wr", nH * dRel, d),
        ]:
            sq, ss, sb = q4_sizes(M, K)
            add_l(f"{nm}_q", sq); add_l(f"{nm}_s", ss); add_l(f"{nm}_b", sb)
        # Small attention weights
        add_l("sink_w", nH * d * 2)           # F16 [24, 2304]
        add_l("q_clip_s", nH * hd * 4)        # F32 [24, 128]
        add_l("rel_clip_s", nH * dRel * 4)    # F32 [24, 16]
        add_l("rel_proj", dRel * relExt * 4)  # F32 [16, 1024]
        # Short convolutions (lag-0 first, F32)
        add_l("k_sconv_w", kConv * kvDim * 4)
        add_l("v_sconv_w", kConv * kvDim * 4)
        add_l("attn_sconv_w", kConv * d * 4)
        add_l("mlp_sconv_w", kConv * d * 4)
        if is_full:
            add_l("k_sconv_wp", nKv * kConv * d * 2)  # F16 [32, 2304]
            add_l("v_sconv_wp", nKv * kConv * d * 2)  # F16 [32, 2304]
        # Loop controllers (F16)
        if is_loop:
            add_l("ctrl_down",   4 * g_rank * (2 * d) * 2)  # F16 [4, 64, 4608]
            add_l("ctrl_forget", 4 * d * g_rank * 2)        # F16 [4, 2304, 64]
            add_l("ctrl_gain",   4 * d * g_rank * 2)        # F16 [4, 2304, 64]
        # Router (F32 exact)
        add_l("router_w", nExp * d * 4)
        add_l("router_b", nExp * 4)
        # Routed Experts: w13 [128, 2*inter, d] and w2 [128, d, inter]
        for nm, M, K in [("w13", 2 * inter, d), ("w2", d, inter)]:
            ng_tot = nExp * M * (K // 64)
            add_l(f"{nm}_lo", ng_tot * 4 * 4)  # 4 u32 / group
            if exp_bits == 3:
                add_l(f"{nm}_hi", ng_tot * 2 * 4)  # 2 u32 / group
            add_l(f"{nm}_s", ng_tot * 2)       # 1 f16 / group

        ld["size"] = align_up(loff, ALIGN)
        layers.append(ld)

    # Header occupies first 64 KB (plenty for JSON layout table)
    HEADER_BYTES = 65536
    cur = HEADER_BYTES
    global_off = cur
    cur += global_size
    for ld in layers:
        ld["file_off"] = cur
        cur += ld["size"]

    return {
        "magic": MAGIC.decode(),
        "version": VERSION,
        "header_bytes": HEADER_BYTES,
        "total_bytes": cur,
        "config": {
            "d": d, "nL": nL, "nH": nH, "nKv": nKv, "hd": hd,
            "qDim": qDim, "kvDim": kvDim, "dRel": dRel, "relExt": relExt,
            "V_emb": V_emb, "V_lm": V_lm, "nExp": nExp, "topK": tc["num_experts_per_tok"],
            "inter": inter, "kConv": kConv, "swaWin": tc["sliding_window_size"],
            "nLayersPerBlock": tc["n_layers_per_attn_res_block"],
            "coreStart": core_s, "coreEnd": core_e, "numPasses": tc["loop_config"]["num_passes"],
            "gateRank": g_rank, "rmsEps": tc["rms_norm_eps"],
            "qkClip": tc["qk_l2_clip_threshold"], "relClip": tc["rel_l2_clip_threshold"],
            "logAlpha": tc["log_scaling_alpha"], "logFloor": tc["log_scaling_n_floor"],
            "gateSoftcap": tc["mlp_gate_softcap"], "upSoftcap": tc["mlp_up_softcap"],
            "finalSoftcap": tc["final_logit_softcapping"], "routeScale": tc["route_scale"],
        },
        "global_off": global_off,
        "global_size": global_size,
        "global_tensors": g,
        "layers": layers,
    }


def pwrite_at(fd: int, offset: int, data: bytes):
    mv = memoryview(data)
    written = 0
    while written < len(mv):
        n = os.pwrite(fd, mv[written:], offset + written)
        if n <= 0:
            raise IOError("pwrite returned 0")
        written += n


def pack_global(st: RemoteSafetensors, layout: dict, fd: int):
    t0 = time.time()
    base = layout["global_off"]
    gt = layout["global_tensors"]
    cfg = layout["config"]
    d, nL = cfg["d"], cfg["nL"]
    V_emb, V_lm = cfg["V_emb"], cfg["V_lm"]

    print("[Global] Streaming embed, lm_head, norms, attn_res, cross_pass_queries...", flush=True)

    # Stream embed & unembed in 16,384-row chunks (peak RAM < 150 MB!)
    for pfx, tname, V in [
        ("emb", "model.llm.embed.weight", V_emb),
        ("lm",  "model.llm.unembed.weight", V_lm),
    ]:
        q_off, _ = gt[f"{pfx}_q"]
        s_off, _ = gt[f"{pfx}_s"]
        b_off, _ = gt[f"{pfx}_b"]
        chunk = 16384
        for r0 in range(0, V, chunk):
            nr = min(chunk, V - r0)
            raw = st.read_slice_raw(tname, 2, r0, nr)
            w = bf16_bytes_to_f32(raw, (nr, d))
            qb, sb, bb = quantize_q4_g64_asym(w)
            pwrite_at(fd, base + q_off + r0 * (d // 8) * 4, qb)
            pwrite_at(fd, base + s_off + r0 * (d // 64) * 2, sb)
            pwrite_at(fd, base + b_off + r0 * (d // 64) * 2, bb)
        print(f"  packed {pfx} [{V}x{d}] Q4_G64 ({time.time()-t0:.1f}s)", flush=True)

    pwrite_at(fd, base + gt["emb_norm"][0], st.read_tensor_f32("model.llm.embed_norm.weight").astype("<f4").tobytes())
    pwrite_at(fd, base + gt["final_norm"][0], st.read_tensor_f32("model.llm.norm.weight").astype("<f4").tobytes())

    # Block Attention Residual queries: attn_queries.0..22 -> layer 1..23!
    ar_attn = np.zeros((nL, 3, d), dtype="<f4")
    for i in range(nL - 1):
        q = st.read_tensor_f32(f"model.llm.attn_res.attn_queries.{i}").astype("<f4")
        if q.ndim == 1:
            ar_attn[i + 1, 0, :] = q
        else:
            ar_attn[i + 1, :3, :] = q
    pwrite_at(fd, base + gt["ar_attn_q"][0], ar_attn.tobytes())

    ar_mlp = np.zeros((nL, d), dtype="<f4")
    for l in range(nL):
        ar_mlp[l] = st.read_tensor_f32(f"model.llm.attn_res.mlp_queries.{l}").astype("<f4")
    pwrite_at(fd, base + gt["ar_mlp_q"][0], ar_mlp.tobytes())

    pwrite_at(fd, base + gt["ar_out_q"][0], st.read_tensor_f32("model.llm.attn_res.output_query").astype("<f4").tobytes())

    # Merge middle_cycle_cross_pass_queries ([q, mlp]) + kv_queries ([k, v]) -> [12, 4, d] ([q, k, v, mlp])
    q_qm = st.read_tensor_f32("model.llm.middle_cycle_cross_pass_queries").reshape(-1, 2, d)
    q_kv = st.read_tensor_f32("model.llm.middle_cycle_cross_pass_kv_queries").reshape(-1, 2, d)
    merged = np.concatenate([q_qm[:, :1, :], q_kv, q_qm[:, 1:, :]], axis=1).astype("<f4")
    assert merged.shape == (12, 4, d)
    pwrite_at(fd, base + gt["msg_q"][0], merged.tobytes())
    print(f"[Global] Done in {time.time()-t0:.1f}s.", flush=True)


def pack_layer(st: RemoteSafetensors, layout: dict, l: int, fd: int, workers: int = 4):
    t0 = time.time()
    ld = layout["layers"][l]
    base = ld["file_off"]
    lt = ld["tensors"]
    is_full = ld["is_full"]
    is_loop = ld["is_loop"]
    exp_bits = ld["exp_bits"]
    cfg = layout["config"]
    d, inter, nExp = cfg["d"], cfg["inter"], cfg["nExp"]
    pfx = f"model.llm.layers.{l}"

    # 1) Norms
    if is_full:
        qn = st.read_tensor_f32(f"{pfx}.q_input_norm.weight")
        kn = st.read_tensor_f32(f"{pfx}.k_input_norm.weight")
        vn = st.read_tensor_f32(f"{pfx}.v_input_norm.weight")
    else:
        an = st.read_tensor_f32(f"{pfx}.attn_norm.weight")
        qn = kn = vn = an
    mn = st.read_tensor_f32(f"{pfx}.mlp_norm.weight")
    for nm, arr in [("q_norm", qn), ("k_norm", kn), ("v_norm", vn), ("mlp_norm", mn)]:
        pwrite_at(fd, base + lt[nm][0], arr.astype("<f4").tobytes())

    # 2) Attention Q4_G64 matrices
    for nm, tkey in [
        ("wq", "attn.wq_du.weight"),
        ("gate_attn", "attn.gate_attn.weight"),
        ("wk", "attn.wk_dv.weight"),
        ("wv", "attn.wv_dv.weight"),
        ("wo", "attn.wo_ud.weight"),
        ("wr", "attn.wr_du.weight"),
    ]:
        w = st.read_tensor_f32(f"{pfx}.{tkey}")
        qb, sb, bb = quantize_q4_g64_asym(w)
        pwrite_at(fd, base + lt[f"{nm}_q"][0], qb)
        pwrite_at(fd, base + lt[f"{nm}_s"][0], sb)
        pwrite_at(fd, base + lt[f"{nm}_b"][0], bb)

    # 3) Small attention tensors
    pwrite_at(fd, base + lt["sink_w"][0], st.read_tensor_f32(f"{pfx}.attn.attn_sink_proj.weight").astype("<f2").tobytes())
    pwrite_at(fd, base + lt["q_clip_s"][0], st.read_tensor_f32(f"{pfx}.attn.q_l2_clip.scale").astype("<f4").tobytes())
    pwrite_at(fd, base + lt["rel_clip_s"][0], st.read_tensor_f32(f"{pfx}.attn.rel_l2_clip.scale").astype("<f4").tobytes())
    pwrite_at(fd, base + lt["rel_proj"][0], st.read_tensor_f32(f"{pfx}.attn.rel_logits_proj.proj").astype("<f4").tobytes())

    # 4) Short Convolutions (unified lag-0-first [4, C] F32!)
    if is_full:
        ks = st.read_tensor_f32(f"{pfx}.attn.k_sconv.static_w")
        vs = st.read_tensor_f32(f"{pfx}.attn.v_sconv.static_w")
        pwrite_at(fd, base + lt["k_sconv_wp"][0], st.read_tensor_f32(f"{pfx}.attn.k_sconv.weight_proj").astype("<f2").tobytes())
        pwrite_at(fd, base + lt["v_sconv_wp"][0], st.read_tensor_f32(f"{pfx}.attn.v_sconv.weight_proj").astype("<f2").tobytes())
    else:
        # PyTorch Conv1d [C, 1, 4]: flip last axis so [0] is lag=0 (current token), transpose -> [4, C]
        ks = st.read_tensor_f32(f"{pfx}.attn.k_sconv.weight")[:, 0, ::-1].T.copy()
        vs = st.read_tensor_f32(f"{pfx}.attn.v_sconv.weight")[:, 0, ::-1].T.copy()
    asw = st.read_tensor_f32(f"{pfx}.attn_sconv.weight")[:, 0, ::-1].T.copy()
    msw = st.read_tensor_f32(f"{pfx}.mlp_sconv.weight")[:, 0, ::-1].T.copy()
    for nm, arr in [("k_sconv_w", ks), ("v_sconv_w", vs), ("attn_sconv_w", asw), ("mlp_sconv_w", msw)]:
        pwrite_at(fd, base + lt[nm][0], arr.astype("<f4").tobytes())

    # 5) Loop controllers (L6..17: order [q=attn, k, v, mlp])
    if is_loop:
        c_down, c_forg, c_gain = [], [], []
        for ck in ("attn", "k", "v", "mlp"):
            c_down.append(st.read_tensor_f32(f"{pfx}.controllers.{ck}.down_weight").astype("<f2"))
            c_forg.append(st.read_tensor_f32(f"{pfx}.controllers.{ck}.forget_weight").astype("<f2"))
            c_gain.append(st.read_tensor_f32(f"{pfx}.controllers.{ck}.gain_weight").astype("<f2"))
        pwrite_at(fd, base + lt["ctrl_down"][0], np.stack(c_down, axis=0).tobytes())
        pwrite_at(fd, base + lt["ctrl_forget"][0], np.stack(c_forg, axis=0).tobytes())
        pwrite_at(fd, base + lt["ctrl_gain"][0], np.stack(c_gain, axis=0).tobytes())

    # 6) Router (F32 exact)
    pwrite_at(fd, base + lt["router_w"][0], st.read_tensor_f32(f"{pfx}.mlp.gate.weight").astype("<f4").tobytes())
    pwrite_at(fd, base + lt["router_b"][0], st.read_tensor_f32(f"{pfx}.mlp.gate.bias").astype("<f4").tobytes())

    # 7) Routed Experts (streamed in 16-expert chunks concurrently, zero temp disk!)
    chunk_e = 16
    for nm, epfx, M, K, deint in [
        ("w13", f"{pfx}.mlp.experts.w13", 2 * inter, d, True),
        ("w2",  f"{pfx}.mlp.experts.w2",  d, inter, False),
    ]:
        lo_off = base + lt[f"{nm}_lo"][0]
        s_off = base + lt[f"{nm}_s"][0]
        hi_off = base + lt[f"{nm}_hi"][0] if exp_bits == 3 else 0
        ng_per_exp = M * (K // 64)

        def proc_chunk(e0: int):
            ne = min(chunk_e, nExp - e0)
            w = st.read_experts_chunk_f32(epfx, e0, ne, deinterleave=deint)
            if exp_bits == 3:
                lo_b, hi_b, s_b = quantize_nf3_g64(w)
                return e0, lo_b, hi_b, s_b
            else:
                lo_b, s_b = quantize_nf2_g64(w)
                return e0, lo_b, None, s_b

        starts = list(range(0, nExp, chunk_e))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for e0, lo_b, hi_b, s_b in ex.map(proc_chunk, starts):
                pwrite_at(fd, lo_off + e0 * ng_per_exp * 16, lo_b)
                if hi_b is not None:
                    pwrite_at(fd, hi_off + e0 * ng_per_exp * 8, hi_b)
                pwrite_at(fd, s_off + e0 * ng_per_exp * 2, s_b)

    dt = time.time() - t0
    tag = "NF3_G64" if exp_bits == 3 else "NF2_G64"
    kind = f"{'FULL' if is_full else 'SWA '}{' LOOP' if is_loop else '     '}"
    print(f"  [L{l:02d} {kind} {tag}] packed {ld['size']/1e6:6.1f} MB in {dt:5.1f}s", flush=True)


def run_selftest(meta_dir: Path):
    print("=== FlashInkling Packer Self-Test (Bitplane NF3/NF2/Q4 + Live HF Range) ===")
    tc = json.loads((meta_dir / "config.json").read_text())["text_config"]
    nf3_layers = set(range(6, 18)) | set(range(20, 24))
    layout = build_layout(tc, nf3_layers)
    print(f"Planned .ink2 container: {layout['total_bytes']/1e9:.3f} GB ({layout['total_bytes']/(1024**3):.2f} GiB)")
    print(f"  Global section: {layout['global_size']/1e6:.1f} MB | Layers: 24 (16 NF3_G64 + 8 NF2_G64)")

    st = RemoteSafetensors(HF_URL, meta_dir)
    t0 = time.time()
    w6 = st.read_experts_chunk_f32("model.llm.layers.6.mlp.experts.w13", 0, 4, deinterleave=True)
    dt_dl = time.time() - t0
    print(f"  Streamed 4 L6 NVFP4 experts -> shape {w6.shape} in {dt_dl:.2f}s (std={w6.std():.5f})")

    t1 = time.time()
    lo3, hi3, s3 = quantize_nf3_g64(w6)
    rec3 = dequantize_nf3_g64(lo3, hi3, s3, w6.shape)
    dt_q3 = time.time() - t1
    cos3 = float(np.sum(w6 * rec3) / (np.linalg.norm(w6) * np.linalg.norm(rec3)))
    sqnr3 = float(10.0 * np.log10(np.mean(w6**2) / np.mean((w6 - rec3)**2)))
    print(f"  NF3_G64 Bitplane 2+1: Cos={cos3:.5f} SQNR={sqnr3:.2f} dB | {dt_q3:.2f}s for 4 experts (~{dt_q3*48:.1f}s/layer)")

    lo2, s2 = quantize_nf2_g64(w6)
    rec2 = dequantize_nf2_g64(lo2, s2, w6.shape)
    cos2 = float(np.sum(w6 * rec2) / (np.linalg.norm(w6) * np.linalg.norm(rec2)))
    sqnr2 = float(10.0 * np.log10(np.mean(w6**2) / np.mean((w6 - rec2)**2)))
    print(f"  NF2_G64             : Cos={cos2:.5f} SQNR={sqnr2:.2f} dB")

    q4, s4, b4 = quantize_q4_g64_asym(w6[0])
    rec4 = dequantize_q4_g64_asym(q4, s4, b4, w6[0].shape)
    cos4 = float(np.sum(w6[0] * rec4) / (np.linalg.norm(w6[0]) * np.linalg.norm(rec4)))
    sqnr4 = float(10.0 * np.log10(np.mean(w6[0]**2) / np.mean((w6[0] - rec4)**2)))
    print(f"  Q4_G64 Asymmetric   : Cos={cos4:.5f} SQNR={sqnr4:.2f} dB")
    assert cos3 > 0.983 and cos2 > 0.939 and cos4 > 0.995
    print("SELF-TEST PASSED.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="models/inkling2_meta")
    ap.add_argument("--out", default="/Users/vamsiy/Documents/GitHub/test_speed/flash_inkling2_mini.ink2")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    meta_dir = Path(args.meta)
    if args.selftest:
        run_selftest(meta_dir)
        return

    tc = json.loads((meta_dir / "config.json").read_text())["text_config"]
    nf3_layers = set(range(6, 18)) | set(range(20, 24))
    layout = build_layout(tc, nf3_layers)
    out_path = Path(args.out)
    prog_path = out_path.with_suffix(".ink2.progress.json")

    done = set()
    if prog_path.exists() and out_path.exists() and out_path.stat().st_size == layout["total_bytes"]:
        done = set(json.loads(prog_path.read_text()))
        print(f"Resuming {out_path} ({len(done)}/25 sections already packed).", flush=True)
    else:
        print(f"Creating {out_path} ({layout['total_bytes']/1e9:.3f} GB, zero temp disk)...", flush=True)

    fd = os.open(str(out_path), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        os.ftruncate(fd, layout["total_bytes"])
        # Write header (MAGIC + version + JSON len + JSON layout)
        hdr_json = json.dumps(layout, separators=(",", ":")).encode("utf-8")
        assert 16 + len(hdr_json) <= layout["header_bytes"], f"Header overflow: {len(hdr_json)}"
        hdr_blob = MAGIC + struct.pack("<III", VERSION, len(hdr_json), layout["header_bytes"]) + hdr_json
        hdr_blob += b"\x00" * (layout["header_bytes"] - len(hdr_blob))
        pwrite_at(fd, 0, hdr_blob)

        st = RemoteSafetensors(HF_URL, meta_dir)
        t_start = time.time()

        if "global" not in done:
            pack_global(st, layout, fd)
            done.add("global")
            prog_path.write_text(json.dumps(sorted(done)))

        for l in range(tc["num_hidden_layers"]):
            key = f"L{l:02d}"
            if key in done:
                print(f"  [{key}] already packed, skipping.", flush=True)
                continue
            pack_layer(st, layout, l, fd, workers=args.workers)
            done.add(key)
            prog_path.write_text(json.dumps(sorted(done)))

        os.fsync(fd)
        if prog_path.exists():
            prog_path.unlink()
        print(f"\nCOMPLETE: {out_path} ({layout['total_bytes']/1e9:.3f} GB) in {(time.time()-t_start)/60:.1f} min!", flush=True)
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
