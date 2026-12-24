#!/usr/bin/env python3
"""
Stream ONLY Q/K/V/O attention weights from Qwen/Qwen3-30B-A3B-Instruct-2507 via HTTP Range
requests and pack them into a 509.6 MB Group-32 symmetric INT4 sidecar (F3AQ v1).
Matches Flash3b-LUT's lm_head_int4 packing bit-for-bit:
  - 8 nibbles per uint32 (biased +8 -> int(nibble) - 8 in [-7, +7])
  - 1 FP16 scale per 32 input weights
"""
import argparse
import json
import struct
import time
from collections import defaultdict
from pathlib import Path

import urllib.request
import numpy as np
from huggingface_hub import hf_hub_download, hf_hub_url

try:
    import httpx
except ImportError:
    httpx = None

REPO_ID = "Qwen/Qwen3-30B-A3B-Instruct-2507"
PROJS = [
    ("q_proj", 4096, 2048),
    ("k_proj", 512, 2048),
    ("v_proj", 512, 2048),
    ("o_proj", 2048, 4096),
]


def http_range(sess, url: str, start: int, end_inclusive: int) -> bytes:
    expected = end_inclusive - start + 1
    last_err = None
    for attempt in range(5):
        try:
            if sess is not None:
                r = sess.get(url, headers={"Range": f"bytes={start}-{end_inclusive}"})
                if r.status_code in (200, 206) and len(r.content) == expected:
                    return r.content
                last_err = f"status={r.status_code} len={len(r.content)}!={expected}"
            else:
                req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end_inclusive}"})
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = resp.read()
                    if len(data) == expected:
                        return data
                    last_err = f"len={len(data)}!={expected}"
        except Exception as e:
            last_err = repr(e)
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Range fetch failed ({start}-{end_inclusive}) for {url}: {last_err}")


def bf16_bytes_to_f32(raw: bytes, shape: tuple[int, int]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape)


def quantize_g32_sym_int4(w: np.ndarray) -> tuple[bytes, bytes, float]:
    out_f, in_f = w.shape
    assert in_f % 32 == 0
    wg = w.reshape(out_f, in_f // 32, 32)
    max_abs = np.max(np.abs(wg), axis=2, keepdims=True)
    sc = np.maximum(max_abs / 7.0, 1e-8).astype(np.float16)
    sc_f32 = sc.astype(np.float32)

    q = np.clip(np.rint(wg / sc_f32), -7, 7).astype(np.int32)
    # Reconstruction cosine check
    w_hat = (q.astype(np.float32) * sc_f32).reshape(out_f, in_f)
    cos = float(np.sum(w * w_hat) / (np.linalg.norm(w) * np.linalg.norm(w_hat) + 1e-12))

    # Pack 8 nibbles (biased +8) per uint32 little-endian
    u = (q + 8).astype(np.uint32).reshape(out_f, in_f // 8, 8)
    pk = (
        u[:, :, 0]
        | (u[:, :, 1] << 4)
        | (u[:, :, 2] << 8)
        | (u[:, :, 3] << 12)
        | (u[:, :, 4] << 16)
        | (u[:, :, 5] << 20)
        | (u[:, :, 6] << 24)
        | (u[:, :, 7] << 28)
    )
    return pk.astype("<u4").tobytes(), sc.astype("<f2").tobytes(), cos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        default="/Users/vamsiy/Documents/GitHub/test_speed/flash3b_qwen3_30b_attn_q4.bin",
    )
    args = ap.parse_args()
    out_path = Path(args.out)

    nL, d, qOut, kvOut, gs = 48, 2048, 4096, 512, 32
    layer_stride = sum(out_f * (in_f // 2) + out_f * (in_f // gs) * 2 for _, out_f, in_f in PROJS)
    assert layer_stride == 10_616_832, f"unexpected stride {layer_stride}"

    index_path = hf_hub_download(REPO_ID, "model.safetensors.index.json")
    wmap = json.loads(Path(index_path).read_text())["weight_map"]

    # Map each shard -> list of (layer, proj_idx, tensor_name, out_f, in_f)
    by_shard = defaultdict(list)
    for l in range(nL):
        for p_idx, (pname, out_f, in_f) in enumerate(PROJS):
            tname = f"model.layers.{l}.self_attn.{pname}.weight"
            assert tname in wmap, f"Missing {tname}"
            by_shard[wmap[tname]].append((l, p_idx, tname, out_f, in_f))

    # Offsets within a layer
    proj_offsets = []
    cur = 0
    for _, out_f, in_f in PROJS:
        q_bytes = out_f * (in_f // 2)
        s_bytes = out_f * (in_f // gs) * 2
        proj_offsets.append((cur, cur + q_bytes, q_bytes, s_bytes))
        cur += q_bytes + s_bytes

    total_bytes = 256 + nL * layer_stride
    print(f"Building {out_path} ({total_bytes/1e6:.2f} MB) from {len(by_shard)} HF shards via HTTP Range...", flush=True)

    # Pre-allocate output file with 256-byte header
    header = struct.pack("<4sIIIIIIII", b"F3AQ", 1, nL, d, qOut, kvOut, gs, layer_stride, 0)
    header = header.ljust(256, b"\x00")
    with open(out_path, "wb") as f:
        f.write(header)
        f.truncate(total_bytes)

    sess = httpx.Client(follow_redirects=True, timeout=120.0) if httpx is not None else None
    cos_by_proj = defaultdict(list)
    t0 = time.time()
    done = 0

    with open(out_path, "r+b") as f:
        for s_idx, shard in enumerate(sorted(by_shard.keys()), 1):
            url = hf_hub_url(REPO_ID, shard)
            # Fetch safetensors header length + JSON header
            hdr_len = struct.unpack("<Q", http_range(sess, url, 0, 7))[0]
            hdr_json = json.loads(http_range(sess, url, 8, 8 + hdr_len - 1).decode("utf-8"))
            data_base = 8 + hdr_len

            items = by_shard[shard]
            for l, p_idx, tname, out_f, in_f in items:
                meta = hdr_json[tname]
                assert meta["dtype"] == "BF16", f"Unexpected dtype {meta['dtype']} for {tname}"
                assert tuple(meta["shape"]) == (out_f, in_f), f"Shape mismatch {meta['shape']}"
                off0, off1 = meta["data_offsets"]
                raw = http_range(sess, url, data_base + off0, data_base + off1 - 1)
                w = bf16_bytes_to_f32(raw, (out_f, in_f))
                q_bytes_data, s_bytes_data, cos = quantize_g32_sym_int4(w)
                cos_by_proj[PROJS[p_idx][0]].append(cos)

                q_off, s_off, q_len, s_len = proj_offsets[p_idx]
                assert len(q_bytes_data) == q_len and len(s_bytes_data) == s_len
                base = 256 + l * layer_stride
                f.seek(base + q_off)
                f.write(q_bytes_data)
                f.seek(base + s_off)
                f.write(s_bytes_data)
                done += 1

            print(f"  [Shard {s_idx:2d}/{len(by_shard)}] {shard}: {done:3d}/192 tensors packed ({time.time()-t0:5.1f}s)", flush=True)

    print("\n=== Sidecar Build Complete ===")
    for pname, _, _ in PROJS:
        cs = cos_by_proj[pname]
        print(f"  {pname:6s}: mean_cos={np.mean(cs):.6f}  min_cos={np.min(cs):.6f}")
    print(f"File: {out_path} ({out_path.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
