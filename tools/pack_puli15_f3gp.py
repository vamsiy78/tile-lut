#!/usr/bin/env python3
"""
Pack LoyalAI/Loyal-Puli-1.5-30B (55 safetensors shards) into a single zero-copy mmap
binary (F3GP v1, ~7.03 GB) with 29-byte self-contained 128-weight ternary superblocks.

128-weight superblock layout (29 bytes, 1.8125 b/w, zero division/modulo in Metal):
  - Bytes 0..27: 4 pairs of 16-weight gain groups (7 bytes per pair = 32 weights):
      For pair (gA = weights 0..15, gB = weights 16..31):
        byte 0: base-3 of (gA[0], gA[1], gA[2], gA[3], gA[12])
        byte 1: base-3 of (gA[4], gA[5], gA[6], gA[7], gA[13])
        byte 2: base-3 of (gA[8], gA[9], gA[10], gA[11], gA[14])
        byte 3: base-3 of (gB[0], gB[1], gB[2], gB[3], gB[12])
        byte 4: base-3 of (gB[4], gB[5], gB[6], gB[7], gB[13])
        byte 5: base-3 of (gB[8], gB[9], gB[10], gB[11], gB[14])
        byte 6: (gA_w15+1) | (gA_gain<<2) | ((gB_w15+1)<<4) | (gB_gain<<6)
  - Byte 28: raw uint8 log2 scale code s (scale = exp2((s - 128) / 24))
"""
import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np

PAGE = 4096
GAIN_LUT = np.array([0.62, 0.86, 1.12, 1.48], dtype=np.float32)


def align_up(x: int, a: int = PAGE) -> int:
    return (x + a - 1) // a * a


def cached_snap(repo_id: str) -> Path:
    base = Path.home() / ".cache/huggingface/hub" / ("models--" + repo_id.replace("/", "--")) / "snapshots"
    snaps = sorted([d for d in base.iterdir() if d.is_dir()], key=lambda d: d.stat().st_mtime, reverse=True)
    assert snaps, f"No cached snapshot for {repo_id}"
    return snaps[0]


def load_st(path: Path) -> dict[str, np.ndarray]:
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
            raw = f.read(off1 - off0)
            dt = meta["dtype"]
            shape = tuple(meta["shape"])
            if dt == "U8":
                arr = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
            elif dt == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).reshape(shape)
            elif dt == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16)
                arr = (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
            elif dt == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
            else:
                raise ValueError(f"Unsupported dtype {dt} for {k}")
            out[k] = arr
    return out


# Precompute 256 -> 5 base-3 digits in {0, 1, 2} (where 0=-1, 1=0, 2=+1)
_D0 = np.arange(256, dtype=np.uint8)
_UNPACK5 = np.stack(
    [_D0 % 3, (_D0 // 3) % 3, (_D0 // 9) % 3, (_D0 // 27) % 3, (_D0 // 81) % 3],
    axis=1,
)  # [256, 5] uint8


def pack_ternary_29b(q_flat: np.ndarray, g_raw: np.ndarray, s_raw: np.ndarray, M: int, K: int) -> bytes:
    """Repack flat base-3 q + g + s into [M, K//128, 29] uint8 superblocks."""
    assert K % 128 == 0
    nb = K // 128

    # Unpack flat base-3 bytes -> [M, nb, 4, 2, 16] digits in {0,1,2}
    trits = _UNPACK5[q_flat].reshape(-1)[: M * K].reshape(M, nb, 4, 2, 16)

    # Unpack 2-bit gains: g_raw [M, K//64], 4 gains per byte -> [M, nb, 4, 2]
    g_u8 = g_raw.reshape(M, nb, 2)
    gains = np.empty((M, nb, 8), dtype=np.uint8)
    gains[:, :, 0] = g_u8[:, :, 0] & 3
    gains[:, :, 1] = (g_u8[:, :, 0] >> 2) & 3
    gains[:, :, 2] = (g_u8[:, :, 0] >> 4) & 3
    gains[:, :, 3] = (g_u8[:, :, 0] >> 6) & 3
    gains[:, :, 4] = g_u8[:, :, 1] & 3
    gains[:, :, 5] = (g_u8[:, :, 1] >> 2) & 3
    gains[:, :, 6] = (g_u8[:, :, 1] >> 4) & 3
    gains[:, :, 7] = (g_u8[:, :, 1] >> 6) & 3
    gains = gains.reshape(M, nb, 4, 2)

    out = np.empty((M, nb, 29), dtype=np.uint8)

    def enc5(t, i0, i1, i2, i3, i4):
        return (
            t[..., i0].astype(np.uint16)
            + 3 * t[..., i1].astype(np.uint16)
            + 9 * t[..., i2].astype(np.uint16)
            + 27 * t[..., i3].astype(np.uint16)
            + 81 * t[..., i4].astype(np.uint16)
        ).astype(np.uint8)

    for p in range(4):
        tA = trits[:, :, p, 0, :]  # [M, nb, 16]
        tB = trits[:, :, p, 1, :]  # [M, nb, 16]
        base = p * 7
        out[:, :, base + 0] = enc5(tA, 0, 1, 2, 3, 12)
        out[:, :, base + 1] = enc5(tA, 4, 5, 6, 7, 13)
        out[:, :, base + 2] = enc5(tA, 8, 9, 10, 11, 14)
        out[:, :, base + 3] = enc5(tB, 0, 1, 2, 3, 12)
        out[:, :, base + 4] = enc5(tB, 4, 5, 6, 7, 13)
        out[:, :, base + 5] = enc5(tB, 8, 9, 10, 11, 14)
        out[:, :, base + 6] = (
            tA[:, :, 15]
            | (gains[:, :, p, 0] << 2)
            | (tB[:, :, 15] << 4)
            | (gains[:, :, p, 1] << 6)
        )

    out[:, :, 28] = s_raw.reshape(M, nb)
    return out.tobytes()


def verify_roundtrip(q_flat, g_raw, s_raw, r_raw, M, K, packed_bytes):
    """Bit-exact check of 29-byte superblock decode vs codec.py on 64 rows."""
    nb = K // 128
    # Reference decode (first 64 rows)
    trits_ref = _UNPACK5[q_flat].reshape(-1)[: 64 * K].reshape(64, K).astype(np.float32) - 1.0
    g_u8 = g_raw[:64]
    gi = np.stack([(g_u8 >> (2 * i)) & 3 for i in range(4)], axis=-1).reshape(64, K // 16)
    gains_ref = GAIN_LUT[gi].repeat(16, axis=1)
    sc_ref = (np.exp2((s_raw[:64].astype(np.float32) - 128.0) / 24.0) * r_raw[:64].astype(np.float32)).repeat(128, axis=1)
    w_ref = trits_ref * gains_ref * sc_ref

    # Superblock decode (exact Metal logic)
    sb = np.frombuffer(packed_bytes, dtype=np.uint8).reshape(M, nb, 29)[:64]
    w_dec = np.empty((64, nb, 128), dtype=np.float32)
    sc_dec = np.exp2((sb[:, :, 28].astype(np.float32) - 128.0) / 24.0) * r_raw[:64].astype(np.float32)
    for p in range(4):
        base = p * 7
        meta = sb[:, :, base + 6]
        for half_idx, (b_off, m_shift) in enumerate([(0, 0), (3, 4)]):
            d0 = _UNPACK5[sb[:, :, base + b_off + 0]].astype(np.float32) - 1.0
            d1 = _UNPACK5[sb[:, :, base + b_off + 1]].astype(np.float32) - 1.0
            d2 = _UNPACK5[sb[:, :, base + b_off + 2]].astype(np.float32) - 1.0
            w15 = ((meta >> m_shift) & 3).astype(np.float32) - 1.0
            g_idx = (meta >> (m_shift + 2)) & 3
            gain = GAIN_LUT[g_idx]
            grp_off = (p * 2 + half_idx) * 16
            blk = np.empty((64, nb, 16), dtype=np.float32)
            blk[:, :, 0:4] = d0[:, :, 0:4]
            blk[:, :, 4:8] = d1[:, :, 0:4]
            blk[:, :, 8:12] = d2[:, :, 0:4]
            blk[:, :, 12] = d0[:, :, 4]
            blk[:, :, 13] = d1[:, :, 4]
            blk[:, :, 14] = d2[:, :, 4]
            blk[:, :, 15] = w15
            w_dec[:, :, grp_off : grp_off + 16] = blk * (gain * sc_dec)[:, :, None]
    w_dec = w_dec.reshape(64, K)
    max_err = float(np.max(np.abs(w_ref - w_dec)))
    assert max_err < 1e-6, f"Roundtrip mismatch: max_err={max_err}"
    return max_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        default="/Users/vamsiy/Documents/GitHub/test_speed/flash_puli15.f3gp",
    )
    args = ap.parse_args()
    out_path = Path(args.out)

    puli_dir = cached_snap("LoyalAI/Loyal-Puli-1.5-30B")
    cfg = json.loads((puli_dir / "config.json").read_text())["text_config"]
    nL = cfg["num_hidden_layers"]
    d = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    nH = cfg["num_attention_heads"]
    nKv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    V = cfg["vocab_size"]
    q_dim = nH * hd
    kv_dim = nKv * hd

    print(f"Packing Loyal-Puli-1.5-30B from {puli_dir} -> {out_path}", flush=True)
    t0 = time.time()

    sc_all = load_st(puli_dir / "scales.st")
    emb_st = load_st(puli_dir / "embedding.st")
    head_st = load_st(puli_dir / "head.st")

    # Helper to align-append blobs into a bytearray and return (offset, size)
    def build_layer_blob(l: int, verify: bool = False) -> tuple[bytes, dict[str, int]]:
        st = load_st(puli_dir / f"layer-{l:02d}.st")
        buf = bytearray()
        offs = {}

        def put(name: str, data: bytes, align: int = 64):
            pad = (align - (len(buf) % align)) % align
            if pad:
                buf.extend(b"\x00" * pad)
            offs[name] = len(buf)
            buf.extend(data)

        # 4 centered norms (add +1.0 here so engine uses weight directly!) stored as F32
        for nname in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            w = (sc_all[f"{l}.{nname}.weight"] + 1.0).astype("<f4")
            put(nname, w.tobytes(), 64)

        # 6 ternary projections: q, attn_gate, o, mlp_gate, mlp_up, mlp_down
        tern_specs = [
            ("q", "self_attn.q_proj", q_dim, d),
            ("ag", "self_attn.gate_proj", q_dim, d),
            ("o", "self_attn.o_proj", d, q_dim),
            ("mg", "mlp.gate_proj", inter, d),
            ("mu", "mlp.up_proj", inter, d),
            ("md", "mlp.down_proj", d, inter),
        ]
        for short, full, M, K in tern_specs:
            q_flat = st[f"{full}.weight.q"]
            g_raw = st[f"{full}.weight.g"]
            r_raw = st[f"{full}.weight.r"]
            s_raw = sc_all[f"{l}.{full}.weight.s"]
            d_raw = sc_all[f"{l}.{full}.weight.d"]
            packed = pack_ternary_29b(q_flat, g_raw, s_raw, M, K)
            if verify:
                err = verify_roundtrip(q_flat, g_raw, s_raw, r_raw, M, K, packed)
                print(f"  [Verify L{l} {short:2s} ({M}x{K})] bit-exact roundtrip max_err={err:.2e}", flush=True)
            put(f"{short}_sb", packed, 64)
            put(f"{short}_r", r_raw.reshape(-1).astype("<f4").tobytes(), 64)
            put(f"{short}_d", d_raw.reshape(-1).astype("<f4").tobytes(), 64)

        # 2 4-bit projections: k_proj, v_proj ([256, 3328] U8 + [256, 104] F16 + [6656] F32 d)
        for short, full in [("k", "self_attn.k_proj"), ("v", "self_attn.v_proj")]:
            put(f"{short}_q", st[f"{full}.weight.q"].astype(np.uint8).tobytes(), 64)
            put(f"{short}_s", sc_all[f"{l}.{full}.weight.s"].astype("<f2").tobytes(), 64)
            put(f"{short}_d", sc_all[f"{l}.{full}.weight.d"].reshape(-1).astype("<f4").tobytes(), 64)

        # Pad layer blob to 4096-byte page boundary so each layer can be zero-copy mmap'd
        rem = len(buf) % PAGE
        if rem:
            buf.extend(b"\x00" * (PAGE - rem))
        return bytes(buf), offs

    # Build global section: embed (3-bit) + final norm (F32, NOT centered) + lm_head (4-bit)
    gbuf = bytearray()
    goffs = {}

    def put_g(name: str, data: bytes, align: int = 64):
        pad = (align - (len(gbuf) % align)) % align
        if pad:
            gbuf.extend(b"\x00" * pad)
        goffs[name] = len(gbuf)
        gbuf.extend(data)

    put_g("emb_q", emb_st["model.language_model.embed_tokens.weight.q"].astype(np.uint8).tobytes(), 64)
    put_g("emb_s", emb_st["model.language_model.embed_tokens.weight.s"].astype("<f2").tobytes(), 64)
    put_g("emb_d", emb_st["model.language_model.embed_tokens.weight.d"].reshape(-1).astype("<f4").tobytes(), 64)
    put_g("final_norm", head_st["model.language_model.norm.weight"].astype("<f4").tobytes(), 64)
    put_g("lm_q", head_st["lm_head.weight.q"].astype(np.uint8).tobytes(), 64)
    put_g("lm_s", head_st["lm_head.weight.s"].astype("<f2").tobytes(), 64)
    put_g("lm_d", head_st["lm_head.weight.d"].reshape(-1).astype("<f4").tobytes(), 64)
    if len(gbuf) % PAGE:
        gbuf.extend(b"\x00" * (PAGE - len(gbuf) % PAGE))

    # Build layer 0 first to lock exact layer_stride & offsets, and run bit-exact verification
    l0_blob, layer_offs = build_layer_blob(0, verify=True)
    layer_stride = len(l0_blob)
    global_off = PAGE  # Header occupies 4096 bytes
    layers_off = global_off + len(gbuf)

    meta = {
        "format": "F3GP-v1",
        "model": "LoyalAI/Loyal-Puli-1.5-30B",
        "nL": nL,
        "d": d,
        "inter": inter,
        "nH": nH,
        "nKv": nKv,
        "hd": hd,
        "V": V,
        "sliding_window": cfg["sliding_window"],
        "rms_norm_eps": cfg["rms_norm_eps"],
        "post_norm_eps": cfg["post_norm_eps"],
        "qk_scale_factor": cfg["qk_scale_factor"],
        "output_multiplier": cfg["output_multiplier"],
        "final_logit_softcapping": cfg["final_logit_softcapping"],
        "layer_rope_theta": cfg["layer_rope_theta"],
        "layer_types": cfg["layer_types"],
        "global_off": global_off,
        "global_size": len(gbuf),
        "layers_off": layers_off,
        "layer_stride": layer_stride,
        "global_offs": goffs,
        "layer_offs": layer_offs,
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    assert len(meta_bytes) <= PAGE - 16, f"Header JSON too large: {len(meta_bytes)}"
    hdr = struct.pack("<4sIII", b"F3GP", 1, len(meta_bytes), 0) + meta_bytes
    hdr = hdr.ljust(PAGE, b"\x00")

    total_est = layers_off + nL * layer_stride
    print(f"Writing {out_path} ({total_est/1e9:.3f} GB | layer_stride={layer_stride/1e6:.2f} MB)...", flush=True)

    with open(out_path, "wb") as f:
        f.write(hdr)
        f.write(gbuf)
        f.write(l0_blob)
        for l in range(1, nL):
            blob, offs = build_layer_blob(l, verify=False)
            assert len(blob) == layer_stride and offs == layer_offs
            f.write(blob)
            if (l + 1) % 8 == 0 or l == nL - 1:
                print(f"  Packed layer {l+1:2d}/{nL} ({time.time()-t0:5.1f}s)", flush=True)

    print(f"\nDONE! {out_path} ({out_path.stat().st_size/1e9:.3f} GB) packed in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
