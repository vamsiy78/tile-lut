#!/usr/bin/env python3
"""
FlashTitan-320B (.titan v1) Production Streaming Layer-by-Layer Packer for zai-org/GLM-5.3-Flash
  - Block-512 FWHT uniformly across ALL GLM-5.3-Flash dims (512, 1536, 2048, 4096, 8192, 12288, 16384)
  - Always-Active Core (KDA / MLA / Dense MLP / Shared Expert): Q3_U (3.00 b/w)
  - Sensitive small tensors (mHC, Router, KPool Indexer, MLA kv_b_proj, Norms): Exact FP16 / FP32
  - Routed MoE Experts (288/layer): Q2_U (2.00 b/w), exact 4096B page-aligned stride = 6,307,840 B/expert
    -> Single zero-copy pread(F_NOCACHE) straight into Metal MTLBuffer RAM ring!
  - Supports:
      --layers 3                 (immediate real Layer-3 pack from local shards + PyTorch ref)
      --layers 0-44 --resume --cleanup-shards   (full 45-layer streaming pack across 62 shards)
"""
import argparse, json, math, os, struct, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from huggingface_hub import hf_hub_download

REPO = "zai-org/GLM-5.3-Flash"
EXPERT_STRIDE = 6_307_840  # 3 * 2,097,152 (codes) + 4096 + 4096 + 8192 (scales) = 1540 * 4096 B

def dequant_fp8(w_fp8: torch.Tensor, s_inv: torch.Tensor | None) -> torch.Tensor:
    w = w_fp8.to(torch.float32)
    if s_inv is None:
        return w
    s = s_inv.to(torch.float32)
    M, K = w.shape; sm, sk = s.shape
    return w * s.repeat_interleave(math.ceil(M / sm), 0)[:M, :].repeat_interleave(math.ceil(K / sk), 1)[:, :K]

def fwht_b512_torch(x: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    assert orig[-1] % 512 == 0, f"K={orig[-1]} not divisible by 512"
    y = x.reshape(-1, 512)
    h = 1
    while h < 512:
        y = y.reshape(-1, 512 // (2 * h), 2, h)
        a, b = y[..., 0, :], y[..., 1, :]
        y = torch.stack([a + b, a - b], dim=-2).reshape(-1, 512)
        h <<= 1
    return (y * (512.0 ** -0.5)).reshape(orig)

def pack_q2u_torch(W: torch.Tensor, signs: torch.Tensor):
    """
    Quantize [M, K] -> Q2_U (2.00 b/w, byte-interleaved uint32 [M, K//16]) + rowSc (FP16 [M]).
    Decoded: (q - 1.5) * rowSc, q in {0,1,2,3}. Optimal step for N(0,1) = 0.9957 * rms.
    """
    M, K = W.shape
    Wr = fwht_b512_torch(W * signs.unsqueeze(0))
    rms = torch.sqrt(Wr.pow(2).mean(dim=1) + 1e-12)
    sc_f16 = torch.clamp((rms * 0.9957).to(torch.float16), min=1e-5)
    sc_f32 = sc_f16.to(torch.float32)
    q = torch.clamp(torch.round(Wr / sc_f32.unsqueeze(1) + 1.5), 0, 3).to(torch.int32)

    # Bit-exact uchar4 byte-interleaved packing on MPS/CPU:
    g = q.reshape(M, K // 16, 4, 4)
    b = g[:, :, 0, :] | (g[:, :, 1, :] << 2) | (g[:, :, 2, :] << 4) | (g[:, :, 3, :] << 6)
    w = b[:, :, 0] | (b[:, :, 1] << 8) | (b[:, :, 2] << 16) | (b[:, :, 3] << 24)
    codes_u32 = w.cpu().numpy().astype(np.uint32)
    sc_np = sc_f16.cpu().numpy().astype(np.float16)

    # Exact reconstruction for parity reference (only computed when requested)
    Wr_hat = (q.to(torch.float32) - 1.5) * sc_f32.unsqueeze(1)
    return codes_u32, sc_np, Wr_hat

def pack_q3u_torch(W: torch.Tensor, signs: torch.Tensor):
    """
    Quantize [M, K] -> Q3_U (3.00 b/w, byte-interleaved uint32 [M, (K//32)*3]) + rowSc (FP16 [M]).
    Decoded: (lo2 + 4*hi1 - 3.5) * rowSc, q in {0..7}. Optimal step for N(0,1) = 0.5860 * rms.
    """
    M, K = W.shape
    Wr = fwht_b512_torch(W * signs.unsqueeze(0))
    rms = torch.sqrt(Wr.pow(2).mean(dim=1) + 1e-12)
    sc_f16 = torch.clamp((rms * 0.5860).to(torch.float16), min=1e-5)
    sc_f32 = sc_f16.to(torch.float32)
    q = torch.clamp(torch.round(Wr / sc_f32.unsqueeze(1) + 3.5), 0, 7).to(torch.int32)

    lo = q & 3
    hi = (q >> 2) & 1
    lg = lo.reshape(M, K // 32, 2, 4, 4)
    lb = lg[:, :, :, 0, :] | (lg[:, :, :, 1, :] << 2) | (lg[:, :, :, 2, :] << 4) | (lg[:, :, :, 3, :] << 6)
    lw = lb[:, :, :, 0] | (lb[:, :, :, 1] << 8) | (lb[:, :, :, 2] << 16) | (lb[:, :, :, 3] << 24)

    hg = hi.reshape(M, K // 32, 8, 4)
    hb = torch.zeros((M, K // 32, 4), dtype=torch.int32, device=W.device)
    for grp in range(8):
        hb |= hg[:, :, grp, :] << grp
    hw = hb[:, :, 0] | (hb[:, :, 1] << 8) | (hb[:, :, 2] << 16) | (hb[:, :, 3] << 24)

    out = torch.empty((M, K // 32, 3), dtype=torch.int32, device=W.device)
    out[:, :, 0] = lw[:, :, 0]
    out[:, :, 1] = lw[:, :, 1]
    out[:, :, 2] = hw
    codes_u32 = out.reshape(M, (K // 32) * 3).cpu().numpy().astype(np.uint32)
    sc_np = sc_f16.cpu().numpy().astype(np.float16)

    Wr_hat = (q.to(torch.float32) - 3.5) * sc_f32.unsqueeze(1)
    return codes_u32, sc_np, Wr_hat

class CoreBlobWriter:
    def __init__(self):
        self.blobs = []
        self.off = 0
        self.meta = {}

    def add(self, name: str, arr: np.ndarray):
        raw = np.ascontiguousarray(arr).tobytes()
        pad = (64 - (self.off % 64)) % 64
        if pad:
            self.blobs.append(b"\x00" * pad)
            self.off += pad
        self.meta[name] = self.off
        self.blobs.append(raw)
        self.off += len(raw)

    def write(self, path: Path, extra_header: dict):
        hdr = {**extra_header, "offsets": self.meta}
        hb = json.dumps(hdr).encode("utf-8")
        prefix = struct.pack("<4sIII", b"TITC", 1, len(hb), 0)
        htot = len(prefix) + len(hb)
        dstart = ((htot + 4095) // 4096) * 4096
        with open(path, "wb") as f:
            f.write(prefix); f.write(hb); f.write(b"\x00" * (dstart - htot))
            for b in self.blobs:
                f.write(b)
        return path.stat().st_size


def pack_int4_g32_np(W: torch.Tensor, chunk_rows: int = 16384):
    """Chunked Group-32 symmetric INT4 ([-7..7], < 400 MB peak RAM for 154880x4096 tables)."""
    V, D = W.shape
    packed = np.empty((V, D // 2), dtype=np.uint8)
    scales = np.empty((V, D // 32), dtype=np.float16)
    for r0 in range(0, V, chunk_rows):
        r1 = min(r0 + chunk_rows, V)
        g = W[r0:r1].to(torch.float32).reshape(r1 - r0, D // 32, 32)
        sc = torch.clamp((g.abs().amax(dim=2) / 7.0).to(torch.float16), min=1e-6)
        q = torch.clamp(torch.round(g / sc.to(torch.float32).unsqueeze(2)), -7, 7).to(torch.int32) + 8
        q2 = q.reshape(r1 - r0, D // 2, 2)
        packed[r0:r1] = (q2[:, :, 0] | (q2[:, :, 1] << 4)).to(torch.uint8).numpy()
        scales[r0:r1] = sc.numpy().astype(np.float16)
    return packed, scales

def pack_globals_fn(wm: dict, shard_dir: Path, out_dir: Path, cleanup: bool, remaining_shards: set, resume: bool = False):
    gp = out_dir / "globals.titan"
    if resume and gp.exists():
        print(f"  [Globals] Already packed ({gp.stat().st_size / (1024*1024):.1f} MB), skipping (--resume).")
        return
    lm_key = next(k for k in wm if k.endswith("lm_head.weight"))
    emb_key = next(k for k in wm if k.endswith("embed_tokens.weight"))
    norm_key = "model.language_model.norm.weight" if "model.language_model.norm.weight" in wm else next(k for k in wm if k.endswith(".norm.weight"))
    keys = {"embed": emb_key, "norm": norm_key, "lm": lm_key}
    shs = sorted(set(wm[k] for k in keys.values() if k in wm))
    handles = {}
    for sh in shs:
        lp = shard_dir / sh
        if not lp.exists():
            print(f"  [Globals] Downloading {sh} ...")
            hf_hub_download(REPO, sh, local_dir=str(shard_dir))
        handles[sh] = safe_open(str(lp), framework="pt", device="cpu")
    cw = CoreBlobWriter()
    emb_q, emb_s = pack_int4_g32_np(handles[wm[keys["embed"]]].get_tensor(keys["embed"]))
    lm_q,  lm_s  = pack_int4_g32_np(handles[wm[keys["lm"]]].get_tensor(keys["lm"]))
    fnorm        = handles[wm[keys["norm"]]].get_tensor(keys["norm"]).float().numpy().astype(np.float32)
    cw.add("embed_q4", emb_q); cw.add("embed_sc", emb_s)
    cw.add("lm_q4",    lm_q);  cw.add("lm_sc",    lm_s)
    cw.add("final_norm", fnorm)
    sz = cw.write(gp, {"vocab_size": int(emb_q.shape[0]), "d": int(emb_q.shape[1] * 2)})
    print(f"  [Globals] Packed {gp} ({sz / (1024*1024):.1f} MB)")
    if cleanup:
        handles.clear()
        for sh in shs:
            if sh not in remaining_shards:
                lp = shard_dir / sh
                if lp.exists(): lp.unlink()

def parse_layers(spec: str, n_layers: int):
    if spec == "all":
        return list(range(n_layers))
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="3", help="Layer list/range (e.g. '3', '0-3', 'all')")
    ap.add_argument("--out_dir", default="models/glm53_titan")
    ap.add_argument("--meta_dir", default="models/glm53_meta")
    ap.add_argument("--shard_dir", default="models/glm53_shards")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--cleanup_shards", action="store_true", help="Delete shards once no remaining layer needs them")
    ap.add_argument("--make_ref", action="store_true", help="Save exact PyTorch parity ref for Layer 3")
    ap.add_argument("--pack_globals", action="store_true", help="Pack embed_tokens + final_norm + lm_head (INT4 g32)")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    meta_dir = Path(args.meta_dir)
    shard_dir = Path(args.shard_dir); shard_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "core").mkdir(exist_ok=True)
    (out_dir / "experts").mkdir(exist_ok=True)

    cfg = json.loads((meta_dir / "config.json").read_text())["text_config"]
    idx = json.loads((meta_dir / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    nL = int(cfg["num_hidden_layers"])
    layers = parse_layers(args.layers, nL)

    # Precompute which shards are needed by which remaining layers (for safe --cleanup_shards)
    layer_shards = {}
    for l in layers:
        pref = f"model.language_model.layers.{l}."
        layer_shards[l] = sorted(set(v for k, v in wm.items() if k.startswith(pref)))
    # Order layers by first shard filename so boundary shards are freed immediately (~10.7 GB max temp!)
    layers = sorted(layers, key=lambda l: (layer_shards[l][0] if layer_shards[l] else "", l))

    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "format": "TITAN_V1", "repo": REPO, "expert_stride": EXPERT_STRIDE, "completed_layers": [], "text_config": cfg
    }

    print(f"=== FlashTitan-320B (.titan v1) Packer | Device: {dev} | Layers: {layers} ===")
    # Startup sweep: remove any orphaned shards already on disk that no remaining unpacked layer needs
    if args.cleanup_shards:
        pending_layers = [l for l in layers if not (args.resume and l in manifest["completed_layers"])]
        needed_now = set().union(*(layer_shards[l] for l in pending_layers)) if pending_layers else set()
        if args.pack_globals and not (args.resume and (out_dir / "globals.titan").exists()):
            needed_now.update(wm[k] for k in wm if k.endswith(("embed_tokens.weight", "lm_head.weight", "language_model.norm.weight")))
        for fp in shard_dir.glob("model-*.safetensors"):
            if fp.name not in needed_now:
                fp.unlink()
                print(f"  [Startup Cleanup] Deleted unneeded shard {fp.name}")

    for idx_l, l in enumerate(layers):
        core_path = out_dir / "core" / f"layer_{l:02d}.core"
        exp_path  = out_dir / "experts" / f"layer_{l:02d}.experts"
        is_moe = (cfg["mlp_layer_types"][l] == "sparse")
        is_kda = (cfg["layer_types"][l] == "linear_attention")

        if args.resume and l in manifest["completed_layers"] and core_path.exists() and (not is_moe or exp_path.exists()):
            print(f"  [L{l:02d}] Already packed (--resume), skipping.")
            continue

        t0 = time.time()
        shs = layer_shards[l]
        handles = {}
        for sh in shs:
            local_p = shard_dir / sh
            if not local_p.exists():
                print(f"  [L{l:02d}] Downloading {sh} ...")
                hf_hub_download(REPO, sh, local_dir=str(shard_dir))
            handles[sh] = safe_open(str(local_p), framework="pt", device="cpu")

        pref = f"model.language_model.layers.{l}."
        def get_t(sub: str) -> torch.Tensor:
            k = pref + sub
            return handles[wm[k]].get_tensor(k)
        def get_fp8(sub_w: str) -> torch.Tensor:
            w = get_t(sub_w)
            ks = pref + sub_w + "_scale_inv"
            s = handles[wm[ks]].get_tensor(ks) if ks in wm else None
            return dequant_fp8(w, s).to(dev)

        rng = np.random.default_rng(args.seed + l * 1009)
        def mk_sgn(dim: int):
            arr = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=dim)
            return torch.from_numpy(arr).to(dev), arr.astype(np.float16)

        cw = CoreBlobWriter()

        # 1. mHC (Attn + FFN) + Norms
        for tag in ("attn", "ffn"):
            cw.add(f"hc_{tag}_fn",    get_t(f"hc_{tag}_fn").float().numpy().astype(np.float16))
            cw.add(f"hc_{tag}_base",  get_t(f"hc_{tag}_base").float().numpy().astype(np.float32))
            cw.add(f"hc_{tag}_scale", get_t(f"hc_{tag}_scale").float().numpy().astype(np.float32))
        cw.add("in_norm",   get_t("input_layernorm.weight").float().numpy().astype(np.float32))
        cw.add("post_norm", get_t("post_attention_layernorm.weight").float().numpy().astype(np.float32))

        # 2. Attention Core (Q3_U 3.0 b/w for large projections, FP16 for small/sensitive)
        ref_q_mats = {}
        if is_kda:
            s4096_t, s4096_h = mk_sgn(4096)
            s8192_t, s8192_h = mk_sgn(8192)
            cw.add("s_attn_4096", s4096_h); cw.add("s_attn_8192", s8192_h)
            for nm, s_t in [("q_proj", s4096_t), ("k_proj", s4096_t), ("v_proj", s4096_t), ("o_proj", s8192_t)]:
                c, sc, Wr_hat = pack_q3u_torch(get_fp8(f"self_attn.{nm}.weight"), s_t)
                cw.add(f"attn_{nm}_q3", c); cw.add(f"attn_{nm}_sc", sc)
                if args.make_ref:
                    ref_q_mats["kda_" + nm] = (fwht_b512_torch(Wr_hat) * s_t.unsqueeze(0)).cpu()
            for nm in ("f_a_proj.weight", "f_b_proj.weight", "g_a_proj.weight", "g_b_proj.weight", "b_proj.weight"):
                cw.add("attn_" + nm.replace(".", "_"), get_t(f"self_attn.{nm}").float().numpy().astype(np.float16))
            for nm in ("q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight", "A_log", "dt_bias", "o_norm.weight"):
                cw.add("attn_" + nm.replace(".", "_"), get_t(f"self_attn.{nm}").float().numpy().astype(np.float32))
        else:
            # KPool-DSA + Absorbed NoPE MLA
            s4096_t, s4096_h = mk_sgn(4096)
            s1536_t, s1536_h = mk_sgn(1536)
            s16384_t, s16384_h = mk_sgn(16384)
            cw.add("s_mla_4096", s4096_h); cw.add("s_mla_1536", s1536_h); cw.add("s_mla_16384", s16384_h)
            for nm, k_t, s_t in [
                ("q_a_proj", "q_a_proj.weight", s4096_t),
                ("q_b_proj", "q_b_proj.weight", s1536_t),
                ("kv_a_proj", "kv_a_proj_with_mqa.weight", s4096_t),
                ("o_proj", "o_proj.weight", s16384_t),
            ]:
                W_orig = get_fp8(f"self_attn.{k_t}")
                c, sc, Wr_hat = pack_q3u_torch(W_orig, s_t)
                cw.add(f"mla_{nm}_q3", c); cw.add(f"mla_{nm}_sc", sc)
                if args.make_ref:
                    ref_q_mats[nm] = (fwht_b512_torch(Wr_hat) * s_t.unsqueeze(0)).cpu()
            cw.add("mla_q_a_norm",  get_t("self_attn.q_a_layernorm.weight").float().numpy().astype(np.float32))
            cw.add("mla_kv_a_norm", get_t("self_attn.kv_a_layernorm.weight").float().numpy().astype(np.float32))
            # Split kv_b_proj [32768, 512] -> WK [64, 256, 512] & WV [64, 256, 512] exact FP16!
            kvb = get_t("self_attn.kv_b_proj.weight").float().view(64, 512, 512)
            cw.add("mla_WK_f16", kvb[:, :256, :].contiguous().numpy().astype(np.float16))
            cw.add("mla_WV_f16", kvb[:, 256:, :].contiguous().numpy().astype(np.float16))
            # KPool Indexer (tiny: ~14 MB FP16/FP32)
            for nm in ("wq_b.weight", "wk.weight", "weights_proj.weight", "index_kpool_compress_gate"):
                cw.add("idx_" + nm.replace(".", "_"), get_t(f"self_attn.indexer.{nm}").float().numpy().astype(np.float16))
            for nm in ("k_norm.weight", "k_norm.bias", "index_kpool_compress_ape"):
                cw.add("idx_" + nm.replace(".", "_"), get_t(f"self_attn.indexer.{nm}").float().numpy().astype(np.float32))

        # 3. FFN / MoE Core + 288 Routed Experts -> layer_XX.experts
        s_mlp4096_t, s_mlp4096_h = mk_sgn(4096)
        cw.add("s_mlp_4096", s_mlp4096_h)

        if not is_moe:
            s12288_t, s12288_h = mk_sgn(12288)
            cw.add("s_mlp_12288", s12288_h)
            for nm, s_t in [("gate_proj", s_mlp4096_t), ("up_proj", s_mlp4096_t), ("down_proj", s12288_t)]:
                c, sc, Wr_hat = pack_q3u_torch(get_fp8(f"mlp.{nm}.weight"), s_t)
                cw.add(f"dense_{nm}_q3", c); cw.add(f"dense_{nm}_sc", sc)
                if args.make_ref:
                    ref_q_mats["dense_" + nm] = (fwht_b512_torch(Wr_hat) * s_t.unsqueeze(0)).cpu()
        else:
            s_mlp2048_t, s_mlp2048_h = mk_sgn(2048)
            cw.add("s_mlp_2048", s_mlp2048_h)
            cw.add("router_W_f16", get_t("mlp.gate.weight").float().numpy().astype(np.float16))
            cw.add("router_bias",  get_t("mlp.gate.e_score_correction_bias").float().numpy().astype(np.float32))

            # Shared expert in Q3_U (3.0 b/w)
            for nm, s_t in [("gate_proj", s_mlp4096_t), ("up_proj", s_mlp4096_t), ("down_proj", s_mlp2048_t)]:
                c, sc, Wr_hat = pack_q3u_torch(get_fp8(f"mlp.shared_experts.{nm}.weight"), s_t)
                cw.add(f"shared_{nm}_q3", c); cw.add(f"shared_{nm}_sc", sc)
                if args.make_ref:
                    ref_q_mats["shared_" + nm] = (fwht_b512_torch(Wr_hat) * s_t.unsqueeze(0)).cpu()

            # Pack all 288 routed experts -> exact 6,307,840 B/expert APFS-aligned file!
            t_exp = time.time()
            n_exp = int(cfg["n_routed_experts"])
            ref_experts_q = {}
            with open(exp_path, "wb") as ef:
                for e in range(n_exp):
                    gc, gs, gw_h = pack_q2u_torch(get_fp8(f"mlp.experts.{e}.gate_proj.weight"), s_mlp4096_t)
                    uc, us, uw_h = pack_q2u_torch(get_fp8(f"mlp.experts.{e}.up_proj.weight"),   s_mlp4096_t)
                    dc, ds, dw_h = pack_q2u_torch(get_fp8(f"mlp.experts.{e}.down_proj.weight"), s_mlp2048_t)
                    rec = gc.tobytes() + uc.tobytes() + dc.tobytes() + gs.tobytes() + us.tobytes() + ds.tobytes()
                    assert len(rec) == EXPERT_STRIDE, f"Stride mismatch: {len(rec)}"
                    ef.write(rec)
                    if args.make_ref and e in (0, 1): # Keep tiny memory; full active set recomputed below!
                        pass
                    if (e + 1) % 72 == 0:
                        print(f"    [L{l:02d}] Packed {e+1:3d}/{n_exp} routed experts ({time.time()-t_exp:.1f}s)")

        core_bytes = cw.write(core_path, {
            "layer_idx": l, "is_kda": is_kda, "is_moe": is_moe,
            "d": 4096, "moe_inter": 2048, "dense_inter": 12288, "n_experts": 288, "top_k": 8,
            "expert_stride": EXPERT_STRIDE, "swiglu_limit": 10.0, "routed_scale": 2.5,
            "rms_eps": 1e-5, "hc_eps": 1e-6, "sinkhorn_iters": 20,
        })

        # Optional: Save full-layer PyTorch parity reference (raw FP8 + exact quantized Q3_U/Q2_U!)
        if args.make_ref and (not is_kda) and is_moe:
            print(f"  [L{l:02d}] Generating full-layer PyTorch parity reference (T=4, raw FP8 + quantized) ...")
            torch.manual_seed(777)
            H_in = torch.randn(1, 4, 4, 4096) * 0.4

            def run_mhc_pre(H, tag):
                fn = get_t(f"hc_{tag}_fn").float().to(torch.float16).float()
                bs = get_t(f"hc_{tag}_base").float()
                sc = get_t(f"hc_{tag}_scale").float()
                fl = H.view(1, 4, -1).float()
                fl = fl * torch.rsqrt(fl.pow(2).mean(-1, keepdim=True) + 1e-5)
                pr = F.linear(fl, fn)
                pw, pow_, cw_ = pr.split([4, 4, 16], dim=-1)
                pb, pob, cb_  = bs.split([4, 4, 16])
                pre  = torch.sigmoid(pw * sc[0] + pb) + 1e-6
                post = 2.0 * torch.sigmoid(pow_ * sc[1] + pob)
                comb = torch.softmax(cw_.view(1, 4, 4, 4) * sc[2] + cb_.view(4, 4), dim=-1) + 1e-6
                comb = comb / (comb.sum(dim=-2, keepdim=True) + 1e-6)
                for _ in range(19):
                    comb = comb / (comb.sum(dim=-1, keepdim=True) + 1e-6)
                    comb = comb / (comb.sum(dim=-2, keepdim=True) + 1e-6)
                x = (pre.unsqueeze(-1) * H).sum(dim=2)
                return post, comb, x

            def rms(x, w): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * w

            def run_full_layer(quantized: bool):
                H = H_in.clone()
                post, comb, x = run_mhc_pre(H, "attn")
                xn = rms(x, get_t("input_layernorm.weight").float())
                qa_w  = ref_q_mats["q_a_proj"]  if quantized else get_fp8("self_attn.q_a_proj.weight").cpu()
                qb_w  = ref_q_mats["q_b_proj"]  if quantized else get_fp8("self_attn.q_b_proj.weight").cpu()
                kva_w = ref_q_mats["kv_a_proj"] if quantized else get_fp8("self_attn.kv_a_proj_with_mqa.weight").cpu()
                o_w   = ref_q_mats["o_proj"]    if quantized else get_fp8("self_attn.o_proj.weight").cpu()
                kvb_w = get_t("self_attn.kv_b_proj.weight").float().to(torch.float16).float()

                qr  = rms(F.linear(xn, qa_w),  get_t("self_attn.q_a_layernorm.weight").float())
                Q   = F.linear(qr, qb_w).view(1, 4, 64, 256).transpose(1, 2)
                cKV = rms(F.linear(xn, kva_w), get_t("self_attn.kv_a_layernorm.weight").float())
                kvE = F.linear(cKV, kvb_w).view(1, 4, 64, 512).transpose(1, 2)
                Ke, Ve = kvE.split([256, 256], dim=-1)
                scores = torch.matmul(Q, Ke.transpose(-1, -2)) * (256 ** -0.5)
                cmask = torch.triu(torch.full((4, 4), float("-inf")), diagonal=1)
                ao = torch.matmul(F.softmax(scores + cmask, dim=-1), Ve).transpose(1, 2).reshape(1, 4, 16384)
                y_attn = F.linear(ao, o_w)
                H = post.unsqueeze(-1) * y_attn.unsqueeze(-2) + torch.matmul(comb.transpose(-1, -2), H)

                post2, comb2, x2 = run_mhc_pre(H, "ffn")
                xn2 = rms(x2, get_t("post_attention_layernorm.weight").float())
                # Router
                rw = get_t("mlp.gate.weight").float().to(torch.float16).float()
                rb = get_t("mlp.gate.e_score_correction_bias").float()
                sg = torch.sigmoid(F.linear(xn2[0], rw))
                t_idx = torch.topk(sg + rb, k=8, dim=-1).indices # [4, 8]
                t_w = sg.gather(1, t_idx)
                t_w = (t_w / (t_w.sum(dim=-1, keepdim=True) + 1e-20)) * 2.5

                # Shared expert
                sg_w = ref_q_mats["shared_gate_proj"] if quantized else get_fp8("mlp.shared_experts.gate_proj.weight").cpu()
                su_w = ref_q_mats["shared_up_proj"]   if quantized else get_fp8("mlp.shared_experts.up_proj.weight").cpu()
                sd_w = ref_q_mats["shared_down_proj"] if quantized else get_fp8("mlp.shared_experts.down_proj.weight").cpu()
                def mlp_fn(xx, wg, wu, wd):
                    g = F.linear(xx, wg).clamp(max=10.0)
                    u = F.linear(xx, wu).clamp(min=-10.0, max=10.0)
                    return F.linear(F.silu(g) * u, wd)

                y_mlp = mlp_fn(xn2[0], sg_w, su_w, sd_w)
                # Routed experts (reconstruct active experts on-the-fly)
                uniq_e = sorted(set(t_idx.reshape(-1).tolist()))
                e_cache = {}
                for e in uniq_e:
                    Wg = get_fp8(f"mlp.experts.{e}.gate_proj.weight")
                    Wu = get_fp8(f"mlp.experts.{e}.up_proj.weight")
                    Wd = get_fp8(f"mlp.experts.{e}.down_proj.weight")
                    if quantized:
                        _, _, g_h = pack_q2u_torch(Wg, s_mlp4096_t)
                        _, _, u_h = pack_q2u_torch(Wu, s_mlp4096_t)
                        _, _, d_h = pack_q2u_torch(Wd, s_mlp2048_t)
                        e_cache[e] = (
                            (fwht_b512_torch(g_h) * s_mlp4096_t.unsqueeze(0)).cpu(),
                            (fwht_b512_torch(u_h) * s_mlp4096_t.unsqueeze(0)).cpu(),
                            (fwht_b512_torch(d_h) * s_mlp2048_t.unsqueeze(0)).cpu(),
                        )
                    else:
                        e_cache[e] = (Wg.cpu(), Wu.cpu(), Wd.cpu())
                for t in range(4):
                    for k in range(8):
                        e = int(t_idx[t, k].item())
                        wg, wu, wd = e_cache[e]
                        y_mlp[t] += t_w[t, k] * mlp_fn(xn2[0, t], wg, wu, wd)

                H = post2.unsqueeze(-1) * y_mlp.unsqueeze(0).unsqueeze(-2) + torch.matmul(comb2.transpose(-1, -2), H)
                return H[0], t_idx

            with torch.no_grad():
                H_fp8, idx_fp8 = run_full_layer(quantized=False)
                H_q,   idx_q   = run_full_layer(quantized=True)
            cos_q_fp8 = F.cosine_similarity(H_fp8.reshape(1, -1), H_q.reshape(1, -1)).item()
            ref_p = out_dir / f"layer_{l:02d}.ref.npz"
            np.savez(
                ref_p,
                H_in=H_in[0].numpy().astype(np.float32),
                H_out_q=H_q.numpy().astype(np.float32),
                H_out_fp8=H_fp8.numpy().astype(np.float32),
                router_idx_q=idx_q.numpy().astype(np.int32),
            )
            print(f"  [L{l:02d}] Saved {ref_p} | Full-Layer Quantized (Q3_U+Q2_U) vs Raw FP8 Cosine = {cos_q_fp8:.4f}!")


        # Optional: Save full-layer PyTorch parity reference for KDA + Dense layers (e.g. Layer 0)
        if args.make_ref and is_kda and (not is_moe):
            from transformers.models.glm5_next.modeling_glm5_next import recurrent_kimi_delta_attention
            print(f"  [L{l:02d}] Generating full-layer KDA+Dense PyTorch parity reference (T=4, raw + quantized) ...")
            torch.manual_seed(777)
            H_in = torch.randn(1, 4, 4, 4096) * 0.4

            def run_mhc_pre_k(H, tag):
                fn = get_t(f"hc_{tag}_fn").float().to(torch.float16).float()
                bs = get_t(f"hc_{tag}_base").float()
                sc = get_t(f"hc_{tag}_scale").float()
                fl = H.view(1, 4, -1).float()
                fl = fl * torch.rsqrt(fl.pow(2).mean(-1, keepdim=True) + 1e-5)
                pr = F.linear(fl, fn)
                pw, pow_, cw_ = pr.split([4, 4, 16], dim=-1)
                pb, pob, cb_  = bs.split([4, 4, 16])
                pre  = torch.sigmoid(pw * sc[0] + pb) + 1e-6
                post = 2.0 * torch.sigmoid(pow_ * sc[1] + pob)
                comb = torch.softmax(cw_.view(1, 4, 4, 4) * sc[2] + cb_.view(4, 4), dim=-1) + 1e-6
                comb = comb / (comb.sum(dim=-2, keepdim=True) + 1e-6)
                for _ in range(19):
                    comb = comb / (comb.sum(dim=-1, keepdim=True) + 1e-6)
                    comb = comb / (comb.sum(dim=-2, keepdim=True) + 1e-6)
                x = (pre.unsqueeze(-1) * H).sum(dim=2)
                return post, comb, x

            def rms_k(x, w): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * w
            def f16_t(sub): return get_t(sub).float().to(torch.float16).float()

            def run_kda_layer(quantized: bool):
                H = H_in.clone()
                post, comb, x = run_mhc_pre_k(H, "attn")
                xn = rms_k(x, get_t("input_layernorm.weight").float())
                qw = ref_q_mats["kda_q_proj"] if quantized else get_fp8("self_attn.q_proj.weight").cpu()
                kw = ref_q_mats["kda_k_proj"] if quantized else get_fp8("self_attn.k_proj.weight").cpu()
                vw = ref_q_mats["kda_v_proj"] if quantized else get_fp8("self_attn.v_proj.weight").cpu()
                ow = ref_q_mats["kda_o_proj"] if quantized else get_fp8("self_attn.o_proj.weight").cpu()

                def conv_silu(inp, w_sub):
                    w = get_t(w_sub).float().reshape(8192, 1, 4)
                    y = F.conv1d(inp.transpose(1, 2), w, padding=3, groups=8192)[:, :, :4]
                    return F.silu(y).transpose(1, 2).view(1, 4, 64, 128)

                q_c = conv_silu(F.linear(xn, qw), "self_attn.q_conv1d.weight")
                k_c = conv_silu(F.linear(xn, kw), "self_attn.k_conv1d.weight")
                v_c = conv_silu(F.linear(xn, vw), "self_attn.v_conv1d.weight")

                f_p = F.linear(F.linear(xn, f16_t("self_attn.f_a_proj.weight")), f16_t("self_attn.f_b_proj.weight"))
                g_fg = -5.0 * torch.sigmoid(
                    torch.exp(get_t("self_attn.A_log").float()).view(1, 1, 64, 1) *
                    (f_p + get_t("self_attn.dt_bias").float()).view(1, 4, 64, 128)
                )
                beta = torch.sigmoid(F.linear(xn, f16_t("self_attn.b_proj.weight")))
                core, _ = recurrent_kimi_delta_attention(
                    q_c, k_c, v_c, g=g_fg, beta=beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True
                )
                gate = F.linear(F.linear(xn, f16_t("self_attn.g_a_proj.weight")), f16_t("self_attn.g_b_proj.weight")).view(1, 4, 64, 128)
                ao = (rms_k(core, get_t("self_attn.o_norm.weight").float()) * torch.sigmoid(gate)).reshape(1, 4, 8192)
                y_attn = F.linear(ao, ow)
                H = post.unsqueeze(-1) * y_attn.unsqueeze(-2) + torch.matmul(comb.transpose(-1, -2), H)

                post2, comb2, x2 = run_mhc_pre_k(H, "ffn")
                xn2 = rms_k(x2, get_t("post_attention_layernorm.weight").float())
                dg = ref_q_mats["dense_gate_proj"] if quantized else get_fp8("mlp.gate_proj.weight").cpu()
                du = ref_q_mats["dense_up_proj"]   if quantized else get_fp8("mlp.up_proj.weight").cpu()
                dd = ref_q_mats["dense_down_proj"] if quantized else get_fp8("mlp.down_proj.weight").cpu()
                y_mlp = F.linear(F.silu(F.linear(xn2, dg).clamp(max=10.0)) * F.linear(xn2, du).clamp(min=-10.0, max=10.0), dd)
                H = post2.unsqueeze(-1) * y_mlp.unsqueeze(-2) + torch.matmul(comb2.transpose(-1, -2), H)
                return H[0]

            with torch.no_grad():
                H_fp8 = run_kda_layer(quantized=False)
                H_q   = run_kda_layer(quantized=True)
            cos_q_fp8 = F.cosine_similarity(H_fp8.reshape(1, -1), H_q.reshape(1, -1)).item()
            ref_p = out_dir / f"layer_{l:02d}.ref.npz"
            np.savez(ref_p, H_in=H_in[0].numpy().astype(np.float32), H_out_q=H_q.numpy().astype(np.float32), H_out_fp8=H_fp8.numpy().astype(np.float32))
            print(f"  [L{l:02d}] Saved {ref_p} | Full-Layer KDA+Dense Quantized vs Raw Cosine = {cos_q_fp8:.4f}!")

        if l not in manifest["completed_layers"]:
            manifest["completed_layers"].append(l)
            manifest["completed_layers"].sort()
        manifest_path.write_text(json.dumps(manifest, indent=2))

        exp_mb = exp_path.stat().st_size / (1024 * 1024) if exp_path.exists() else 0.0
        print(f"  [L{l:02d}] DONE in {time.time()-t0:.1f}s | Core={core_bytes/(1024*1024):.1f} MB | Experts={exp_mb:.1f} MB")

        # Safe shard cleanup when streaming all 45 layers
        if args.cleanup_shards:
            handles.clear()
            future_shards = set()
            for fl in layers[idx_l + 1:]:
                future_shards.update(layer_shards[fl])
            if args.pack_globals and not (args.resume and (out_dir / "globals.titan").exists()):
                future_shards.update(wm[k] for k in wm if k.endswith(("embed_tokens.weight", "lm_head.weight", "language_model.norm.weight")))
            for sh in shs:
                if sh not in future_shards:
                    p = shard_dir / sh
                    if p.exists():
                        p.unlink()
                        print(f"    [Cleanup] Deleted finished shard {sh}")

    if args.pack_globals:
        pack_globals_fn(wm, shard_dir, out_dir, args.cleanup_shards, set(), resume=args.resume)

if __name__ == "__main__":
    main()
