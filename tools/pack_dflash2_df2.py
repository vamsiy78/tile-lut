#!/usr/bin/env python3
"""
Pack pseudonym's 4-bit DFlash-2 safetensors (1.87 GB) into a 4KB-aligned, zero-copy mmap
binary (DF2M v1) with 32x64 tile-major 4-bit weights + fused half2(scale, bias) + native FP16
dynamic convs, norms, and candidate selector codebooks.
"""
import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np

PAGE = 4096


def cached_snap(repo_id: str) -> Path:
    base = Path.home() / ".cache/huggingface/hub" / ("models--" + repo_id.replace("/", "--")) / "snapshots"
    snaps = sorted([d for d in base.iterdir() if d.is_dir()], key=lambda d: d.stat().st_mtime, reverse=True)
    assert snaps, f"No cached snapshot for {repo_id}"
    return snaps[0]


def load_st_raw(path: Path) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    out = {}
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        base = 8 + hlen
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            off0, off1 = meta["data_offsets"]
            f.seek(base + off0)
            out[k] = (meta["dtype"], tuple(meta["shape"]), f.read(off1 - off0))
    return out


def to_f32(dt: str, shape: tuple[int, ...], raw: bytes) -> np.ndarray:
    if dt == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
    if dt == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
    if dt == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape)
    raise ValueError(f"Unexpected float dtype {dt}")


def pack_q4_tm(st, prefix: str, verify: bool = False) -> tuple[bytes, bytes]:
    dt_w, sh_w, raw_w = st[f"{prefix}.weight"]
    dt_s, sh_s, raw_s = st[f"{prefix}.scales"]
    dt_b, sh_b, raw_b = st[f"{prefix}.biases"]
    assert dt_w == "U32", f"Expected U32 for {prefix}.weight, got {dt_w}"

    M, k8 = sh_w
    K = k8 * 8
    ng = K // 64
    assert M % 64 == 0 and K % 64 == 0 and sh_s == (M, ng) and sh_b == (M, ng)

    w_u32 = np.frombuffer(raw_w, dtype="<u4").reshape(M, k8)
    s_f16 = to_f32(dt_s, sh_s, raw_s).astype("<f2")
    b_f16 = to_f32(dt_b, sh_b, raw_b).astype("<f2")

    # 32x64 tile-major:
    #   q_tm  [M//32, ng, 32, 8] uint32 (each tile = 1024B contiguous)
    #   sb_tm [M//32, ng, 32, 2] float16 (half2(scale, bias), each tile = 128B contiguous)
    q_tm = np.ascontiguousarray(w_u32.reshape(M // 32, 32, ng, 8).transpose(0, 2, 1, 3))
    sb = np.stack([s_f16, b_f16], axis=-1)  # [M, ng, 2]
    sb_tm = np.ascontiguousarray(sb.reshape(M // 32, 32, ng, 2).transpose(0, 2, 1, 3))

    if verify:
        # Check first 64 rows bit-exact vs flat MLX affine q4
        w_ref = np.empty((64, K), dtype=np.float32)
        s_ref = s_f16[:64].astype(np.float32)
        b_ref = b_f16[:64].astype(np.float32)
        for j in range(k8):
            pk = w_u32[:64, j]
            g = j >> 3
            for sub in range(8):
                nib = ((pk >> (4 * sub)) & 0xF).astype(np.float32)
                w_ref[:, j * 8 + sub] = nib * s_ref[:, g] + b_ref[:, g]

        w_dec = np.empty((64, K), dtype=np.float32)
        for mt in range(2):
            for g in range(ng):
                sc = sb_tm[mt, g, :, 0].astype(np.float32)
                bi = sb_tm[mt, g, :, 1].astype(np.float32)
                for j8 in range(8):
                    pk = q_tm[mt, g, :, j8]
                    for sub in range(8):
                        nib = ((pk >> (4 * sub)) & 0xF).astype(np.float32)
                        w_dec[mt * 32 : (mt + 1) * 32, g * 64 + j8 * 8 + sub] = nib * sc + bi
        err = float(np.max(np.abs(w_ref - w_dec)))
        assert err == 0.0, f"Q4 TM mismatch on {prefix}: {err}"
        print(f"  [Verify {prefix:28s} ({M}x{K})] TM-Q4 bit-exact err={err:.1e}", flush=True)

    return q_tm.astype("<u4").tobytes(), sb_tm.astype("<f2").tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/Users/vamsiy/Documents/GitHub/test_speed/dflash2_puli15.df2")
    args = ap.parse_args()
    out_path = Path(args.out)

    df_dir = cached_snap("seudonym/Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit")
    cfg = json.loads((df_dir / "config.json").read_text())
    print("=== DFlash-2 config.json ===")
    print(json.dumps(cfg, indent=2))

    t0 = time.time()
    st = load_st_raw(df_dir / "model.safetensors")
    nL = cfg["num_hidden_layers"]

    # Global blob: fc (TM-Q4), hidden_norm (F32), norm (F32), candidate_selector (F16)
    gbuf = bytearray()
    goffs = {}

    def put(buf: bytearray, offs: dict, name: str, data: bytes, align: int = 128):
        pad = (align - (len(buf) % align)) % align
        if pad:
            buf.extend(b"\x00" * pad)
        offs[name] = len(buf)
        buf.extend(data)

    fc_q, fc_sb = pack_q4_tm(st, "fc", verify=True)
    put(gbuf, goffs, "fc_q", fc_q, 128)
    put(gbuf, goffs, "fc_sb", fc_sb, 128)
    put(gbuf, goffs, "hidden_norm", to_f32(*st["hidden_norm.weight"]).astype("<f4").tobytes(), 64)
    put(gbuf, goffs, "norm", to_f32(*st["norm.weight"]).astype("<f4").tobytes(), 64)
    put(gbuf, goffs, "cs_hproj", to_f32(*st["candidate_selector.hidden_projection.weight"]).astype("<f2").tobytes(), 128)
    put(gbuf, goffs, "cs_pred", to_f32(*st["candidate_selector.predecessor_codebook.weight"]).astype("<f2").tobytes(), 128)
    put(gbuf, goffs, "cs_succ", to_f32(*st["candidate_selector.successor_codebook.weight"]).astype("<f2").tobytes(), 128)
    if len(gbuf) % PAGE:
        gbuf.extend(b"\x00" * (PAGE - len(gbuf) % PAGE))

    def build_layer(l: int, verify: bool = False):
        buf = bytearray()
        offs = {}
        lp = f"layers.{l}"

        for name, key in [
            ("in_norm", f"{lp}.input_layernorm.weight"),
            ("post_norm", f"{lp}.post_attention_layernorm.weight"),
            ("q_norm", f"{lp}.self_attn.q_norm.weight"),
            ("k_norm", f"{lp}.self_attn.k_norm.weight"),
            ("attn_conv_base", f"{lp}.attention_conv.base_kernel"),
            ("mlp_conv_base", f"{lp}.mlp_conv.base_kernel"),
        ]:
            put(buf, offs, name, to_f32(*st[key]).astype("<f4").tobytes(), 64)

        for name, key in [
            ("attn_conv_proj", f"{lp}.attention_conv.kernel_projection.weight"),
            ("mlp_conv_proj", f"{lp}.mlp_conv.kernel_projection.weight"),
        ]:
            put(buf, offs, name, to_f32(*st[key]).astype("<f2").tobytes(), 128)

        for short, sub in [
            ("q", "self_attn.q_proj"),
            ("k", "self_attn.k_proj"),
            ("v", "self_attn.v_proj"),
            ("o", "self_attn.o_proj"),
            ("mg", "mlp.gate_proj"),
            ("mu", "mlp.up_proj"),
            ("md", "mlp.down_proj"),
        ]:
            q_b, sb_b = pack_q4_tm(st, f"{lp}.{sub}", verify=verify)
            put(buf, offs, f"{short}_q", q_b, 128)
            put(buf, offs, f"{short}_sb", sb_b, 128)

        if len(buf) % PAGE:
            buf.extend(b"\x00" * (PAGE - len(buf) % PAGE))
        return bytes(buf), offs

    l0, layer_offs = build_layer(0, verify=True)
    layer_stride = len(l0)
    global_off = PAGE
    layers_off = global_off + len(gbuf)

    df_cfg = cfg["dflash_config"]
    rope = cfg.get("rope_parameters") or {}
    meta = {
        "format": "DF2M-v1",
        "nL": nL,
        "d": cfg["hidden_size"],
        "inter": cfg["intermediate_size"],
        "nH": cfg["num_attention_heads"],
        "nKv": cfg["num_key_value_heads"],
        "hd": cfg["head_dim"],
        "V": cfg["vocab_size"],
        "rms_norm_eps": cfg["rms_norm_eps"],
        "sliding_window": cfg["sliding_window"],
        "is_causal": cfg.get("is_causal"),
        "rope_theta": rope.get("rope_theta", cfg.get("rope_theta", 500000.0)),
        "rope_parameters": rope,
        "block_size": df_cfg["block_size"],
        "mask_token_id": df_cfg["mask_token_id"],
        "target_layer_ids": df_cfg["target_layer_ids"],
        "conv_kernel_size": df_cfg["conv_kernel_size"],
        "conv_group_size": df_cfg["conv_group_size"],
        "selector_rank": df_cfg["selector_rank"],
        "selector_top_k": df_cfg["selector_top_k"],
        "global_off": global_off, "global_size": len(gbuf),
        "layers_off": layers_off, "layer_stride": layer_stride,
        "global_offs": goffs, "layer_offs": layer_offs,
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    assert len(meta_bytes) <= PAGE - 16
    hdr = (struct.pack("<4sIII", b"DF2M", 1, len(meta_bytes), 0) + meta_bytes).ljust(PAGE, b"\x00")

    with open(out_path, "wb") as f:
        f.write(hdr)
        f.write(gbuf)
        f.write(l0)
        for l in range(1, nL):
            blob, offs = build_layer(l, verify=False)
            assert len(blob) == layer_stride and offs == layer_offs
            f.write(blob)

    print(f"\nDONE! {out_path} ({out_path.stat().st_size/1e9:.3f} GB | layer_stride={layer_stride/1e6:.2f} MB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
