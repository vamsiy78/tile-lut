#!/usr/bin/env python3
"""
Phase 4 M4.2b (Completed): Chunked Real-Weight Codec Shootout + Single-Expert SVD +
Exact 45-Layer Parameter Accounting on zai-org/GLM-5.3-Flash (using local Layer-3 shards).
"""
import json, math, time
from pathlib import Path
from collections import defaultdict
import torch
import torch.nn.functional as F
from safetensors import safe_open

META_DIR = Path("models/glm53_meta")
SHARD_DIR = Path("models/glm53_shards")

def dequant_fp8_block(w_fp8: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    w = w_fp8.to(torch.float32)
    s = scale_inv.to(torch.float32)
    M, K = w.shape
    sm, sk = s.shape
    s_exp = s.repeat_interleave(math.ceil(M / sm), dim=0)[:M, :].repeat_interleave(math.ceil(K / sk), dim=1)[:, :K]
    return w * s_exp

def fwht_b1024_torch(x: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    y = x.reshape(-1, 1024)
    h = 1
    while h < 1024:
        y = y.reshape(-1, 1024 // (2 * h), 2, h)
        a, b = y[..., 0, :], y[..., 1, :]
        y = torch.stack([a + b, a - b], dim=-2).reshape(-1, 1024)
        h <<= 1
    return (y * (1.0 / 32.0)).reshape(orig)

def train_basis_mps(X_blocks: torch.Tensor, n_atoms: int, iters: int = 12) -> torch.Tensor:
    dev = X_blocks.device
    Xn = F.normalize(X_blocks, dim=-1)
    U = Xn[torch.randperm(Xn.shape[0], device=dev)[:n_atoms]].clone()
    bs = 32768
    for _ in range(iters):
        acc = torch.zeros_like(U)
        cnt = torch.zeros(n_atoms, device=dev)
        for s0 in range(0, Xn.shape[0], bs):
            xb = Xn[s0:s0 + bs]
            dots = xb @ U.T
            _, bi = dots.abs().max(dim=1)
            sg = torch.where(dots.gather(1, bi.unsqueeze(1)).squeeze(1) >= 0, 1.0, -1.0)
            acc.index_add_(0, bi, xb * sg.unsqueeze(1))
            cnt.index_add_(0, bi, torch.ones_like(sg))
        dead = cnt < 0.5
        if dead.any():
            acc[dead] = Xn[torch.randint(0, Xn.shape[0], (int(dead.sum().item()),), device=dev)]
        U = F.normalize(acc, dim=-1)
    return U.to(torch.float16).to(torch.float32)

def eval_holo_chunked(W: torch.Tensor, U: torch.Tensor, D: int, signs: torch.Tensor, chunk: int = 65536):
    """Chunked TileLUT-Holo (64KB/128KB L2 basis, 4-bit signed mag -> 2.00 b/w @ D=8, 1.00 b/w @ D=16)."""
    M, K = W.shape
    W_rot = fwht_b1024_torch(W * signs.unsqueeze(0))
    rms = torch.sqrt(W_rot.pow(2).mean(dim=1, keepdim=True) + 1e-12)
    Wn = (W_rot / rms).reshape(-1, D)
    N = Wn.shape[0]

    # Calibrate 8 positive magnitude quantiles on first chunk
    d0 = Wn[:min(chunk, N)] @ U.T
    c0 = d0.abs().max(dim=1).values
    pos8 = torch.quantile(c0, torch.linspace(0.06, 0.94, 8, device=W.device))

    Q_blk = torch.empty_like(Wn)
    for s0 in range(0, N, chunk):
        xb = Wn[s0:s0 + chunk]
        dots = xb @ U.T
        _, atom = dots.abs().max(dim=1)
        c = dots.gather(1, atom.unsqueeze(1)).squeeze(1)
        mi = (c.abs().unsqueeze(1) - pos8.unsqueeze(0)).abs().argmin(dim=1)
        cq = torch.where(c >= 0, pos8[mi], -pos8[mi])
        Q_blk[s0:s0 + chunk] = cq.unsqueeze(1) * U[atom]

    Q = Q_blk.reshape(M, K) * rms
    err = (W_rot - Q).pow(2).sum().item()
    sig = W_rot.pow(2).sum().item()
    return 10.0 * math.log10(sig / max(err, 1e-12)), 100.0 * err / sig

def eval_ecsq_rans(W: torch.Tensor, signs: torch.Tensor, delta: float, max_k: int = 4):
    """Exact ECSQ + Warp-rANS entropy (header=0.15 b/w)."""
    W_rot = fwht_b1024_torch(W * signs.unsqueeze(0))
    rms = torch.sqrt(W_rot.pow(2).mean(dim=1, keepdim=True) + 1e-12)
    Wn = W_rot / rms
    qi = torch.clamp(torch.round(Wn / delta), -max_k, max_k).to(torch.int64) + max_k
    n_lvl = 2 * max_k + 1
    cnts = torch.bincount(qi.reshape(-1), minlength=n_lvl).float()
    sums = torch.zeros(n_lvl, device=W.device)
    sums.index_add_(0, qi.reshape(-1), Wn.reshape(-1))
    cents = torch.where(cnts > 0, sums / torch.clamp(cnts, min=1.0), torch.zeros_like(cnts))
    Q = cents[qi] * rms
    probs = cnts / cnts.sum()
    p_nz = probs[probs > 0]
    ent = -(p_nz * torch.log2(p_nz)).sum().item()
    p0 = probs[max_k].item() * 100.0
    err = (W_rot - Q).pow(2).sum().item()
    sig = W_rot.pow(2).sum().item()
    return 10.0 * math.log10(sig / max(err, 1e-12)), 100.0 * err / sig, ent + 0.15, p0

def main():
    dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    idx = json.loads((META_DIR / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]

    # 1. Exact tensor breakdown across all 62 shards by category
    cats = defaultdict(int)
    for k in wm:
        if ".vision." in k or "visual" in k: cats["vision"] += 1
        elif "layers.45." in k:              cats["mtp_layer45"] += 1
        elif ".experts." in k:               cats["routed_experts_42L"] += 1
        elif ".shared_experts." in k:        cats["shared_experts_42L"] += 1
        elif "embed" in k or "lm_head" in k: cats["embed_lm_head"] += 1
        elif any(f"layers.{i}." in k for i in (0, 1, 2)): cats["dense_layers_0_2"] += 1
        else:                                cats["attn_mhc_norm_42L"] += 1
    print("=== [1] Tensor Count Breakdown Across All 62 Shards ===")
    for k, v in sorted(cats.items(), key=lambda x: -x[1]):
        print(f"  {k:22s}: {v:6d} tensors")

    l3_shards = sorted(set(v for k, v in wm.items() if k.startswith("model.language_model.layers.3.")))
    handles = {sh: safe_open(str(SHARD_DIR / sh), framework="pt", device="cpu") for sh in l3_shards}
    def get_t(key: str) -> torch.Tensor:
        return handles[wm[key]].get_tensor(key)

    torch.manual_seed(2026)
    sgn_4096 = torch.where(torch.rand(4096, device=dev) > 0.5, 1.0, -1.0)
    sgn_2048 = torch.where(torch.rand(2048, device=dev) > 0.5, 1.0, -1.0)

    print("\n=== [2] Single-Expert SVD Spectrum & Direct Codec Shootout (Real GLM-5.3-Flash Layer 3) ===")
    for proj, sgn_v in [("gate_proj", sgn_4096), ("up_proj", sgn_4096), ("down_proj", sgn_2048)]:
        mats = []
        for e in range(4):
            W = dequant_fp8_block(
                get_t(f"model.language_model.layers.3.mlp.experts.{e}.{proj}.weight"),
                get_t(f"model.language_model.layers.3.mlp.experts.{e}.{proj}.weight_scale_inv"),
            ).to(dev)
            mats.append(W)
        W0 = mats[0]

        # Check intra-expert SVD spectrum (is a single expert low-rank?)
        S = torch.linalg.svdvals(W0.cpu())
        s2 = S.pow(2); tot = s2.sum().item()
        r512  = 100.0 * s2[:512].sum().item() / tot
        r1024 = 100.0 * s2[:1024].sum().item() / tot

        # Kurtosis before & after Block-1024 FWHT
        kurt_raw = (W0.pow(4).mean() / (W0.pow(2).mean().pow(2) + 1e-12)).item()
        W0_r = fwht_b1024_torch(W0 * sgn_v.unsqueeze(0))
        kurt_rot = (W0_r.pow(4).mean() / (W0_r.pow(2).mean().pow(2) + 1e-12)).item()

        # Train 64 KB D=8 (N=4096) & 128 KB D=16 (N=4096) bases on 4 experts
        stack = torch.stack(mats, dim=0)
        W_rs = fwht_b1024_torch(stack * sgn_v.view(1, 1, -1))
        W_rs = W_rs / torch.sqrt(W_rs.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
        U_d8  = train_basis_mps(W_rs.reshape(-1, 8)[:262144],  n_atoms=4096, iters=12)
        U_d16 = train_basis_mps(W_rs.reshape(-1, 16)[:262144], n_atoms=4096, iters=12)

        sq_h8,  mse_h8  = eval_holo_chunked(W0, U_d8,  D=8,  signs=sgn_v)
        sq_h16, mse_h16 = eval_holo_chunked(W0, U_d16, D=16, signs=sgn_v)
        sq_t12, mse_t12, bw_t12, z12 = eval_ecsq_rans(W0, sgn_v, delta=2.10, max_k=1) # ~1.20 b/w sparse ternary
        sq_t15, mse_t15, bw_t15, z15 = eval_ecsq_rans(W0, sgn_v, delta=1.40, max_k=1) # ~1.55 b/w optimal ternary
        sq_q21, mse_q21, bw_q21, z21 = eval_ecsq_rans(W0, sgn_v, delta=1.05, max_k=2) # ~2.15 b/w quinary ECSQ-5
        sq_e28, mse_e28, bw_e28, z28 = eval_ecsq_rans(W0, sgn_v, delta=0.70, max_k=4) # ~2.85 b/w ECSQ-9

        def disk_gb(bw): return 3.95 + (304.41 * bw / 8.0)
        def hot_exps(bw): return int(7200.0 / (25.166 * bw / 8.0))

        print(f"\n  [{proj:9s} {list(W0.shape)}] Kurtosis: raw={kurt_raw:5.2f} -> FWHT={kurt_rot:4.2f} | SVD energy: R512={r512:4.1f}% R1024={r1024:4.1f}%")
        print(f"    ECSQ-9  Warp-rANS ({bw_e28:4.2f} b/w -> {disk_gb(bw_e28):5.1f} GB, {hot_exps(bw_e28):4d} RAM exps): SQNR={sq_e28:5.2f} dB (RTN MSE={mse_e28:5.2f}%)")
        print(f"    Quinary Warp-rANS ({bw_q21:4.2f} b/w -> {disk_gb(bw_q21):5.1f} GB, {hot_exps(bw_q21):4d} RAM exps): SQNR={sq_q21:5.2f} dB (RTN MSE={mse_q21:5.2f}%)")
        print(f"    Holo D=8 (64KB L2) (2.00 b/w -> {disk_gb(2.00):5.1f} GB, {hot_exps(2.00):4d} RAM exps): SQNR={sq_h8:5.2f} dB (RTN MSE={mse_h8:5.2f}%)")
        print(f"    Ternary Warp-rANS ({bw_t15:4.2f} b/w -> {disk_gb(bw_t15):5.1f} GB, {hot_exps(bw_t15):4d} RAM exps): SQNR={sq_t15:5.2f} dB (RTN MSE={mse_t15:5.2f}%, z={z15:4.1f}%)")
        print(f"    SparseTer rANS    ({bw_t12:4.2f} b/w -> {disk_gb(bw_t12):5.1f} GB, {hot_exps(bw_t12):4d} RAM exps): SQNR={sq_t12:5.2f} dB (RTN MSE={mse_t12:5.2f}%, z={z12:4.1f}%)")
        print(f"    Holo D=16 (128KB)  (1.00 b/w -> {disk_gb(1.00):5.1f} GB, {hot_exps(1.00):4d} RAM exps): SQNR={sq_h16:5.2f} dB (RTN MSE={mse_h16:5.2f}%)")

if __name__ == "__main__":
    main()
