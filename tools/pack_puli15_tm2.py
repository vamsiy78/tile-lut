#!/usr/bin/env python3
"""
Pack LoyalAI/Loyal-Puli-1.5-30B into zero-copy mmap F3GP v2 (32x64 Tile-Major 2-bit as_type<half4>, ~8.38 GB).

Ternary packing per matrix [M, K] (M % 64 == 0, K % 128 == 0):
  - q_tm  [M//32, K//64, 32, 4] uint32:
      Each uint32 holds 16 weights w[0..15] in natural order via shifts:
        [14, 30, 12, 28,  10, 26, 8, 24,  6, 22, 4, 20,  2, 18, 0, 16]
      Code map: -1 -> 3 (0xC000 = -2.0h), 0 -> 0 (0x0000 = 0.0h), +1 -> 1 (0x4000 = +2.0h)
      So as_type<half4>(uint2(u << s0, u << s1) & 0xC000C000u) unpacks w[0..15]*2.0 directly!
  - gs_tm [M//32, K//128, 32] uint32:
      Low 16 bits:  8 x 2-bit gain indices for the 8 chunks of 16 weights in the 128-weight block
      High 16 bits: FP16 bit pattern of exp2((s - 128) / 24)
"""
import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np

PAGE = 4096
GAIN_HALF = np.array([0.31, 0.43, 0.56, 0.74], dtype=np.float32)  # pre-halved to cancel +-2.0h
GAIN_ORIG = np.array([0.62, 0.86, 1.12, 1.48], dtype=np.float32)
SHIFTS = [14, 30, 12, 28, 10, 26, 8, 24, 6, 22, 4, 20, 2, 18, 0, 16]

_D0 = np.arange(256, dtype=np.uint8)
_UNPACK5 = np.stack(
    [_D0 % 3, (_D0 // 3) % 3, (_D0 // 9) % 3, (_D0 // 27) % 3, (_D0 // 81) % 3],
    axis=1,
)  # [256, 5] uint8 in {0, 1, 2} -> map 0(-1)->3, 1(0)->0, 2(+1)->1
_CODE_MAP = np.array([3, 0, 1], dtype=np.uint32)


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
            dt, shape = meta["dtype"], tuple(meta["shape"])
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


def pack_ternary_tm2(q_flat: np.ndarray, g_raw: np.ndarray, s_raw: np.ndarray, M: int, K: int) -> tuple[np.ndarray, np.ndarray]:
    assert M % 64 == 0 and K % 128 == 0
    ng, nb = K // 64, K // 128

    # 1) Unpack flat base-3 -> [M, K//16, 16] mapped to {3, 0, 1}
    trits = _UNPACK5[q_flat].reshape(-1)[: M * K].reshape(M, K // 16, 16)
    codes = _CODE_MAP[trits]  # uint32 [M, K//16, 16]
    u = np.zeros((M, K // 16), dtype=np.uint32)
    for idx, sh in enumerate(SHIFTS):
        u |= codes[:, :, idx] << np.uint32(sh)

    # Reshape to 32x64 tile-major: [M//32, 32, K//64, 4] -> [M//32, K//64, 32, 4]
    q_tm = np.ascontiguousarray(u.reshape(M // 32, 32, ng, 4).transpose(0, 2, 1, 3))

    # 2) Pack gains (2 bytes/128w -> low 16b) + FP16 exp2((s-128)/24) (high 16b) -> [M//32, K//128, 32] uint32
    g_u16 = np.ascontiguousarray(g_raw.reshape(M, nb, 2)).view(np.uint16).reshape(M, nb).astype(np.uint32)
    s_f16 = np.exp2((s_raw.reshape(M, nb).astype(np.float32) - 128.0) / 24.0).astype(np.float16)
    s_u16 = s_f16.view(np.uint16).astype(np.uint32)
    gs = g_u16 | (s_u16 << np.uint32(16))
    gs_tm = np.ascontiguousarray(gs.reshape(M // 32, 32, nb).transpose(0, 2, 1))
    return q_tm, gs_tm


def verify_roundtrip(q_flat, g_raw, s_raw, r_raw, M, K, q_tm, gs_tm):
    ng, nb = K // 64, K // 128
    # Reference decode (first 64 rows)
    trits_ref = _UNPACK5[q_flat].reshape(-1)[: 64 * K].reshape(64, K).astype(np.float32) - 1.0
    g_u8 = g_raw[:64]
    gi = np.stack([(g_u8 >> (2 * i)) & 3 for i in range(4)], axis=-1).reshape(64, K // 16)
    gains_ref = GAIN_ORIG[gi].repeat(16, axis=1)
    s_f16 = np.exp2((s_raw[:64].astype(np.float32) - 128.0) / 24.0).astype(np.float16).astype(np.float32)
    sc_ref = (s_f16 * r_raw[:64].astype(np.float32)).repeat(128, axis=1)
    w_ref = trits_ref * gains_ref * sc_ref

    # Tile-major Metal decode (first 2 tiles = 64 rows)
    w_dec = np.empty((64, K), dtype=np.float32)
    for mt in range(2):
        for g in range(ng):
            m_word = gs_tm[mt, g >> 1, :]  # [32]
            sc = (m_word >> 16).astype(np.uint16).view(np.float16).astype(np.float32)  # [32]
            for chunk in range(4):
                u = q_tm[mt, g, :, chunk]  # [32]
                gsh = ((g & 1) * 4 + chunk) * 2
                gain = GAIN_HALF[(m_word >> gsh) & 3] * sc  # [32]
                col0 = g * 64 + chunk * 16
                for grp, (s0, s1) in enumerate([(0, 2), (4, 6), (8, 10), (12, 14)]):
                    a = (u << s0) & np.uint32(0xC000C000)
                    b = (u << s1) & np.uint32(0xC000C000)
                    h4 = np.stack([a, b], axis=-1).view(np.float16).reshape(32, 4).astype(np.float32)
                    w_dec[mt * 32 : (mt + 1) * 32, col0 + grp * 4 : col0 + grp * 4 + 4] = h4 * gain[:, None]
    w_dec *= r_raw[:64].astype(np.float32)
    max_err = float(np.max(np.abs(w_ref - w_dec)))
    assert max_err < 1e-5, f"TM2 roundtrip mismatch: max_err={max_err}"
    return max_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/Users/vamsiy/Documents/GitHub/test_speed/flash_puli15_tm2.f3gp")
    args = ap.parse_args()
    out_path = Path(args.out)

    puli_dir = cached_snap("LoyalAI/Loyal-Puli-1.5-30B")
    cfg = json.loads((puli_dir / "config.json").read_text())["text_config"]
    nL, d, inter = cfg["num_hidden_layers"], cfg["hidden_size"], cfg["intermediate_size"]
    nH, nKv, hd, V = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["vocab_size"]
    q_dim, kv_dim = nH * hd, nKv * hd

    print(f"Packing Loyal-Puli-1.5-30B (F3GP v2 Tile-Major 2-bit) -> {out_path}", flush=True)
    t0 = time.time()
    sc_all = load_st(puli_dir / "scales.st")
    emb_st = load_st(puli_dir / "embedding.st")
    head_st = load_st(puli_dir / "head.st")

    def build_layer(l: int, verify: bool = False):
        st = load_st(puli_dir / f"layer-{l:02d}.st")
        buf = bytearray()
        offs = {}

        def put(name: str, data: bytes, align: int = 64):
            pad = (align - (len(buf) % align)) % align
            if pad:
                buf.extend(b"\x00" * pad)
            offs[name] = len(buf)
            buf.extend(data)

        for nname in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            put(nname, (sc_all[f"{l}.{nname}.weight"] + 1.0).astype("<f4").tobytes(), 64)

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
            q_tm, gs_tm = pack_ternary_tm2(q_flat, g_raw, s_raw, M, K)
            if verify:
                err = verify_roundtrip(q_flat, g_raw, s_raw, r_raw, M, K, q_tm, gs_tm)
                print(f"  [Verify L{l} {short:2s} ({M}x{K})] TM2 bit-exact max_err={err:.2e}", flush=True)
            put(f"{short}_q", q_tm.astype("<u4").tobytes(), 128)
            put(f"{short}_gs", gs_tm.astype("<u4").tobytes(), 128)
            put(f"{short}_r", r_raw.reshape(-1).astype("<f4").tobytes(), 64)
            put(f"{short}_d", d_raw.reshape(-1).astype("<f4").tobytes(), 64)

        for short, full in [("k", "self_attn.k_proj"), ("v", "self_attn.v_proj")]:
            put(f"{short}_q", st[f"{full}.weight.q"].astype(np.uint8).tobytes(), 64)
            put(f"{short}_s", sc_all[f"{l}.{full}.weight.s"].astype("<f2").tobytes(), 64)
            put(f"{short}_d", sc_all[f"{l}.{full}.weight.d"].reshape(-1).astype("<f4").tobytes(), 64)

        if len(buf) % PAGE:
            buf.extend(b"\x00" * (PAGE - len(buf) % PAGE))
        return bytes(buf), offs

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

    l0_blob, layer_offs = build_layer(0, verify=True)
    layer_stride = len(l0_blob)
    global_off = PAGE
    layers_off = global_off + len(gbuf)

    meta = {
        "format": "F3GP-v2-TM2",
        "model": "LoyalAI/Loyal-Puli-1.5-30B",
        "nL": nL, "d": d, "inter": inter, "nH": nH, "nKv": nKv, "hd": hd, "V": V,
        "sliding_window": cfg["sliding_window"],
        "rms_norm_eps": cfg["rms_norm_eps"],
        "post_norm_eps": cfg["post_norm_eps"],
        "qk_scale_factor": cfg["qk_scale_factor"],
        "output_multiplier": cfg["output_multiplier"],
        "final_logit_softcapping": cfg["final_logit_softcapping"],
        "layer_rope_theta": cfg["layer_rope_theta"],
        "layer_types": cfg["layer_types"],
        "global_off": global_off, "global_size": len(gbuf),
        "layers_off": layers_off, "layer_stride": layer_stride,
        "global_offs": goffs, "layer_offs": layer_offs,
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    assert len(meta_bytes) <= PAGE - 16
    hdr = (struct.pack("<4sIII", b"F3GP", 2, len(meta_bytes), 0) + meta_bytes).ljust(PAGE, b"\x00")

    print(f"Writing {out_path} ({(layers_off + nL * layer_stride)/1e9:.3f} GB | layer_stride={layer_stride/1e6:.2f} MB)...", flush=True)
    with open(out_path, "wb") as f:
        f.write(hdr)
        f.write(gbuf)
        f.write(l0_blob)
        for l in range(1, nL):
            blob, offs = build_layer(l, verify=False)
            assert len(blob) == layer_stride and offs == layer_offs
            f.write(blob)
            if (l + 1) % 8 == 0 or l == nL - 1:
                print(f"  Packed layer {l+1:2d}/{nL} ({time.time()-t0:5.1f}s)", flush=True)

    print(f"\nDONE! {out_path} ({out_path.stat().st_size/1e9:.3f} GB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
