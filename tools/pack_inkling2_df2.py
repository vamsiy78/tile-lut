#!/usr/bin/env python3
"""
Zero-Temp-Disk HTTP Range-Streaming Packer for incoai/Inkling-2-Mini-DFlash2 (.df2i v1)
Packs 5-layer Qwen3 block-diffusion drafter into 4KB-aligned zero-copy mmap container:
  - Linear projections (fc, q/k/v/o, gate/up/down): Q4_G64 asymmetric (same exact layout as .ink2)
  - Dynamic 2-tap convs, norms, candidate_selector (trimmed to 200,058): exact FP16/FP32
"""
import argparse
import json
import os
import struct
import time
import urllib.request
from pathlib import Path

import numpy as np

MAGIC = b"DF2I"
VERSION = 1
ALIGN = 4096
DF_URL = "https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/resolve/main/model.safetensors"


def align_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) & ~(a - 1)


def fetch_range(url: str, start: int, end_inc: int, retries: int = 8) -> bytes:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "FlashInkling/2.0", "Range": f"bytes={start}-{end_inc}"},
            )
            with urllib.request.urlopen(req, timeout=90) as r:
                data = r.read()
                if len(data) != end_inc - start + 1:
                    raise IOError(f"Short read {len(data)} vs {end_inc - start + 1}")
                return data
        except Exception as e:
            last_err = e
            time.sleep(min(2.0 * (attempt + 1), 12.0))
    raise RuntimeError(f"Failed range {start}-{end_inc}: {last_err}")


def bf16_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)


def quantize_q4_g64_asym(W: np.ndarray) -> tuple[bytes, bytes, bytes]:
    assert W.shape[-1] % 64 == 0
    orig = W.reshape(-1, 64).astype(np.float32, copy=False)
    mn = orig.min(axis=1, keepdims=True)
    mx = orig.max(axis=1, keepdims=True)
    sc = np.maximum((mx - mn) / 15.0, 1e-8).astype(np.float32)
    q = np.clip(np.rint((orig - mn) / sc), 0, 15).astype(np.uint32)
    q8 = q.reshape(-1, 8, 8)
    packed = (
        q8[:, :, 0] | (q8[:, :, 1] << 4) | (q8[:, :, 2] << 8) | (q8[:, :, 3] << 12)
        | (q8[:, :, 4] << 16) | (q8[:, :, 5] << 20) | (q8[:, :, 6] << 24) | (q8[:, :, 7] << 28)
    ).astype("<u4")
    return packed.tobytes(), sc.reshape(-1).astype("<f2").tobytes(), mn.reshape(-1).astype("<f2").tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="/Users/vamsiy/Documents/GitHub/tile-lut/models/inkling2_meta")
    ap.add_argument("--out", default="/Users/vamsiy/Documents/GitHub/test_speed/dflash2_inkling2.df2")
    args = ap.parse_args()

    t0 = time.time()
    meta_dir = Path(args.meta)
    df_cfg = json.loads((meta_dir / "dflash2_config.json").read_text())
    dc = df_cfg["dflash_config"]
    V_lm = 200058  # valid unpadded vocab size

    hdr_len = struct.unpack("<Q", fetch_range(DF_URL, 0, 7))[0]
    hdr = json.loads(fetch_range(DF_URL, 8, 8 + hdr_len - 1).decode())
    hdr.pop("__metadata__", None)
    data_off = 8 + hdr_len

    def read_f32(name: str, rows_limit: int | None = None) -> np.ndarray:
        m = hdr[name]
        s0, s1 = m["data_offsets"]
        sh = list(m["shape"])
        if rows_limit is not None and rows_limit < sh[0]:
            row_bytes = (s1 - s0) // sh[0]
            s1 = s0 + rows_limit * row_bytes
            sh[0] = rows_limit
        raw = fetch_range(DF_URL, data_off + s0, data_off + s1 - 1)
        if m["dtype"] == "BF16":
            return bf16_to_f32(raw, tuple(sh))
        if m["dtype"] == "F32":
            return np.frombuffer(raw, dtype="<f4").reshape(tuple(sh)).copy()
        if m["dtype"] == "F16":
            return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(tuple(sh))
        raise ValueError(m["dtype"])

    tensors = {}
    blobs = []
    cur = 65536  # 64KB header

    def add_blob(name: str, data: bytes):
        nonlocal cur
        cur = align_up(cur, 64)
        tensors[name] = [cur, len(data)]
        blobs.append((cur, data))
        cur += len(data)

    def add_q4(prefix: str, st_name: str):
        w = read_f32(st_name)
        qb, sb, bb = quantize_q4_g64_asym(w)
        add_blob(f"{prefix}_q", qb)
        add_blob(f"{prefix}_s", sb)
        add_blob(f"{prefix}_b", bb)

    print("Streaming DFlash-2 globals (fc, norms, candidate_selector)...", flush=True)
    add_q4("fc", "fc.weight")
    add_blob("hidden_norm", read_f32("hidden_norm.weight").astype("<f4").tobytes())
    add_blob("norm", read_f32("norm.weight").astype("<f4").tobytes())
    add_blob("sel_hproj", read_f32("candidate_selector.hidden_projection.weight").astype("<f2").tobytes())
    add_blob("sel_pred", read_f32("candidate_selector.predecessor_codebook", rows_limit=V_lm).astype("<f2").tobytes())
    add_blob("sel_succ", read_f32("candidate_selector.successor_codebook", rows_limit=V_lm).astype("<f2").tobytes())

    nL = df_cfg["num_hidden_layers"]
    for l in range(nL):
        print(f"  Streaming DFlash-2 layer {l}/{nL-1}...", flush=True)
        p = f"layers.{l}"
        add_blob(f"L{l}_in_norm", read_f32(f"{p}.input_layernorm.weight").astype("<f4").tobytes())
        add_blob(f"L{l}_post_norm", read_f32(f"{p}.post_attention_layernorm.weight").astype("<f4").tobytes())
        add_blob(f"L{l}_q_norm", read_f32(f"{p}.self_attn.q_norm.weight").astype("<f4").tobytes())
        add_blob(f"L{l}_k_norm", read_f32(f"{p}.self_attn.k_norm.weight").astype("<f4").tobytes())
        add_blob(f"L{l}_aconv_base", read_f32(f"{p}.attention_conv.base_kernel").astype("<f4").tobytes())
        add_blob(f"L{l}_aconv_proj", read_f32(f"{p}.attention_conv.kernel_projection.weight").astype("<f2").tobytes())
        add_blob(f"L{l}_mconv_base", read_f32(f"{p}.mlp_conv.base_kernel").astype("<f4").tobytes())
        add_blob(f"L{l}_mconv_proj", read_f32(f"{p}.mlp_conv.kernel_projection.weight").astype("<f2").tobytes())
        for nm, sub in [
            ("q", "self_attn.q_proj.weight"), ("k", "self_attn.k_proj.weight"),
            ("v", "self_attn.v_proj.weight"), ("o", "self_attn.o_proj.weight"),
            ("gate", "mlp.gate_proj.weight"), ("up", "mlp.up_proj.weight"), ("down", "mlp.down_proj.weight"),
        ]:
            add_q4(f"L{l}_{nm}", f"{p}.{sub}")

    total_bytes = align_up(cur, ALIGN)
    layout = {
        "magic": MAGIC.decode(),
        "version": VERSION,
        "total_bytes": total_bytes,
        "config": {
            "d": df_cfg["hidden_size"],
            "nL": nL,
            "nH": df_cfg["num_attention_heads"],
            "nKv": df_cfg["num_key_value_heads"],
            "hd": df_cfg["head_dim"],
            "inter": df_cfg["intermediate_size"],
            "rmsEps": df_cfg["rms_norm_eps"],
            "ropeTheta": df_cfg["rope_parameters"]["rope_theta"],
            "swaWin": df_cfg["sliding_window"],
            "blockSize": dc["block_size"],
            "convGroup": dc["conv_group_size"],
            "convK": dc["conv_kernel_size"],
            "maskId": dc["mask_token_id"],
            "selRank": dc["selector_rank"],
            "selTopK": dc["selector_top_k"],
            "softcap": dc["final_logit_softcapping"],
            "tapIds": dc["target_layer_ids"],
            "V_lm": V_lm,
        },
        "tensors": tensors,
    }

    hdr_json = json.dumps(layout, separators=(",", ":")).encode()
    assert 16 + len(hdr_json) <= 65536
    out_path = Path(args.out)
    fd = os.open(str(out_path), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.ftruncate(fd, total_bytes)
        hb = MAGIC + struct.pack("<III", VERSION, len(hdr_json), 65536) + hdr_json
        hb += b"\x00" * (65536 - len(hb))
        os.pwrite(fd, hb, 0)
        for off, blob in blobs:
            os.pwrite(fd, blob, off)
        os.fsync(fd)
    finally:
        os.close(fd)
    print(f"COMPLETE: {out_path} ({total_bytes/1e6:.1f} MB) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
