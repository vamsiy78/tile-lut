#!/usr/bin/env python3
"""
Phase 4 M4.3: Exact PyTorch (transformers.models.glm5_next) <-> Native Metal Parity Verifier
Uses REAL zai-org/GLM-5.3-Flash Layer-3 weights already cached in models/glm53_shards/!
"""
import json, math, subprocess
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
from transformers.models.glm5_next.modeling_glm5_next import (
    Glm5NextTextHyperConnection,
    Glm5NextTextForgetGate,
    Glm5NextTextRMSNormGated,
    Glm5NextTextTopkRouter,
    Glm5NextTextIndexer,
    Glm5NextTextAttention,
    recurrent_kimi_delta_attention,
)

META_DIR  = Path("models/glm53_meta")
SHARD_DIR = Path("models/glm53_shards")
TMP_DIR   = Path("/tmp/glm5_next_m43")
TMP_DIR.mkdir(parents=True, exist_ok=True)

def dequant_fp8(w_fp8: torch.Tensor, s_inv: torch.Tensor) -> torch.Tensor:
    w, s = w_fp8.to(torch.float32), s_inv.to(torch.float32)
    M, K = w.shape; sm, sk = s.shape
    return w * s.repeat_interleave(math.ceil(M / sm), 0)[:M, :].repeat_interleave(math.ceil(K / sk), 1)[:, :K]

def fwht_b1024(x: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    y = x.reshape(-1, 1024)
    h = 1
    while h < 1024:
        y = y.reshape(-1, 1024 // (2 * h), 2, h)
        a, b = y[..., 0, :], y[..., 1, :]
        y = torch.stack([a + b, a - b], dim=-2).reshape(-1, 1024)
        h <<= 1
    return (y * (1.0 / 32.0)).reshape(orig)

def save_f32(t: torch.Tensor, name: str):
    t.detach().cpu().to(torch.float32).contiguous().numpy().tofile(TMP_DIR / name)

def load_f32(name: str, shape):
    return torch.from_numpy(np.fromfile(TMP_DIR / name, dtype=np.float32).reshape(shape))

def metrics(name: str, ref: torch.Tensor, got: torch.Tensor):
    r, g = ref.reshape(-1).float(), got.reshape(-1).float()
    cos = F.cosine_similarity(r.unsqueeze(0), g.unsqueeze(0)).item()
    mx  = (r - g).abs().max().item()
    rel = (r - g).norm().item() / (r.norm().item() + 1e-12)
    print(f"  {name:34s} | Cosine = {cos:.6f} | RelErr = {rel:.6f} | MaxAbsErr = {mx:.6f}")

def main():
    torch.manual_seed(42)
    cfg_dict = json.loads((META_DIR / "config.json").read_text())["text_config"]
    cfg = Glm5NextTextConfig(**cfg_dict)
    wm = json.loads((META_DIR / "model.safetensors.index.json").read_text())["weight_map"]
    l3_shards = sorted(set(v for k, v in wm.items() if k.startswith("model.language_model.layers.3.")))
    handles = {sh: safe_open(str(SHARD_DIR / sh), framework="pt", device="cpu") for sh in l3_shards}
    def get_t(k): return handles[wm[k]].get_tensor(k)

    # =========================================================================
    # [1] 4-Stream mHC (REAL Layer-3 hc_attn_* weights)
    # =========================================================================
    mhc = Glm5NextTextHyperConnection(cfg).eval()
    with torch.no_grad():
        mhc.fn.copy_(get_t("model.language_model.layers.3.hc_attn_fn").float())
        mhc.base.copy_(get_t("model.language_model.layers.3.hc_attn_base").float())
        mhc.scale.copy_(get_t("model.language_model.layers.3.hc_attn_scale").float())

    H_in = torch.randn(1, 4, 4, 4096) * 0.5
    block_y = torch.randn(1, 4, 4096) * 0.3
    with torch.no_grad():
        post_ref, comb_ref, x_ref = mhc(H_in)
        H_out_ref = post_ref.unsqueeze(-1) * block_y.unsqueeze(-2) + torch.matmul(comb_ref.transpose(-1, -2), H_in)

    save_f32(H_in[0], "mhc_H.bin")
    save_f32(mhc.fn, "mhc_fn.bin")
    save_f32(mhc.base, "mhc_base.bin")
    save_f32(mhc.scale, "mhc_scale.bin")
    save_f32(block_y[0], "mhc_blockY.bin")

    # =========================================================================
    # [2] KDA Linear Attention (64 heads x 128x128 FP32, T=12 multi-step)
    # =========================================================================
    T_kda, H_kda, Dh_kda = 12, 64, 128
    C_kda = H_kda * Dh_kda
    q_in = torch.randn(1, T_kda, C_kda) * 0.4
    k_in = torch.randn(1, T_kda, C_kda) * 0.4
    v_in = torch.randn(1, T_kda, C_kda) * 0.4
    wq_c = torch.randn(C_kda, 1, 4) * 0.3
    wk_c = torch.randn(C_kda, 1, 4) * 0.3
    wv_c = torch.randn(C_kda, 1, 4) * 0.3

    def ref_conv1d(x, w):
        xt = x.transpose(1, 2) # [1, C, T]
        y = F.conv1d(xt, w, padding=3, groups=C_kda)[:, :, :T_kda]
        return F.silu(y).transpose(1, 2)

    q_c = ref_conv1d(q_in, wq_c).view(1, T_kda, H_kda, Dh_kda)
    k_c = ref_conv1d(k_in, wk_c).view(1, T_kda, H_kda, Dh_kda)
    v_c = ref_conv1d(v_in, wv_c).view(1, T_kda, H_kda, Dh_kda)

    f_proj  = torch.randn(1, T_kda, C_kda) * 0.5
    dt_bias = torch.randn(C_kda) * 0.5
    A_log   = torch.randn(H_kda) * 0.3 - 1.0
    g_ref   = (-5.0 * torch.sigmoid(torch.exp(A_log).view(1, 1, H_kda, 1) * (f_proj + dt_bias).view(1, T_kda, H_kda, Dh_kda)))
    beta_ref = torch.sigmoid(torch.randn(1, T_kda, H_kda))

    with torch.no_grad():
        core_ref, state_ref = recurrent_kimi_delta_attention(
            q_c, k_c, v_c, g=g_ref, beta=beta_ref, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True
        )
        o_norm = Glm5NextTextRMSNormGated(Dh_kda, eps=cfg.rms_norm_eps)
        o_norm.weight.data.normal_(1.0, 0.2)
        gate_kda = torch.randn(1, T_kda, H_kda, Dh_kda) * 0.5
        kda_out_ref = o_norm(core_ref, gate_kda)

    save_f32(q_in[0], "kda_qIn.bin"); save_f32(k_in[0], "kda_kIn.bin"); save_f32(v_in[0], "kda_vIn.bin")
    save_f32(wq_c.squeeze(1), "kda_wqC.bin"); save_f32(wk_c.squeeze(1), "kda_wkC.bin"); save_f32(wv_c.squeeze(1), "kda_wvC.bin")
    save_f32(f_proj[0], "kda_fProj.bin"); save_f32(dt_bias, "kda_dtBias.bin"); save_f32(A_log, "kda_Alog.bin")
    save_f32(beta_ref[0], "kda_beta.bin"); save_f32(gate_kda[0], "kda_gate.bin"); save_f32(o_norm.weight, "kda_oNormW.bin")

    # =========================================================================
    # [3] KPool-DSA Indexer + Absorbed NoPE MLA (REAL Layer-3 self_attn.* weights!)
    # =========================================================================
    T_mla = 32
    x_mla = torch.randn(1, T_mla, 4096) * 0.5
    p_l3 = "model.language_model.layers.3.self_attn."

    # Load real Layer-3 projections
    qa_w = dequant_fp8(get_t(p_l3 + "q_a_proj.weight"), get_t(p_l3 + "q_a_proj.weight_scale_inv"))
    qa_n = get_t(p_l3 + "q_a_layernorm.weight").float()
    qb_w = dequant_fp8(get_t(p_l3 + "q_b_proj.weight"), get_t(p_l3 + "q_b_proj.weight_scale_inv"))
    kva_w = dequant_fp8(get_t(p_l3 + "kv_a_proj_with_mqa.weight"), get_t(p_l3 + "kv_a_proj_with_mqa.weight_scale_inv"))
    kva_n = get_t(p_l3 + "kv_a_layernorm.weight").float()
    kvb_w = get_t(p_l3 + "kv_b_proj.weight").float() # [32768, 512] = [64, 512, 512]

    def rmsnorm_ref(x, w, eps=1e-5):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

    with torch.no_grad():
        q_resid = rmsnorm_ref(F.linear(x_mla, qa_w), qa_n)            # [1, 32, 1536]
        Q_ref   = F.linear(q_resid, qb_w).view(1, T_mla, 64, 256)     # [1, 32, 64, 256]
        cKV_ref = rmsnorm_ref(F.linear(x_mla, kva_w), kva_n)          # [1, 32, 512]

        # Real Layer-3 KPool-4 Indexer
        idx_wqb = get_t(p_l3 + "indexer.wq_b.weight").float()
        idx_wk  = get_t(p_l3 + "indexer.wk.weight").float()
        idx_knw = get_t(p_l3 + "indexer.k_norm.weight").float()
        idx_knb = get_t(p_l3 + "indexer.k_norm.bias").float()
        idx_wp  = get_t(p_l3 + "indexer.weights_proj.weight").float()
        idx_ape = get_t(p_l3 + "indexer.index_kpool_compress_ape").float()
        idx_cg  = get_t(p_l3 + "indexer.index_kpool_compress_gate").float()

        kp_q = F.linear(q_resid, idx_wqb).view(1, T_mla, 32, 128)
        kp_k = F.layer_norm(F.linear(x_mla, idx_wk), (128,), idx_knw, idx_knb, eps=1e-6)
        kp_g = F.linear(x_mla, idx_cg)
        kp_w = F.linear(x_mla, idx_wp)

        # Compress groups of 4
        nG = T_mla // 4
        k_grp = kp_k.view(1, nG, 4, 128)
        g_grp = kp_g.view(1, nG, 4, 128)
        w_grp = (g_grp + idx_ape.view(1, 1, 4, 128)).softmax(dim=2)
        kpool_ref = (w_grp * k_grp).sum(dim=2) # [1, nG, 128]

        # Score groups
        sc_raw = torch.matmul(kp_q, kpool_ref.transpose(-1, -2).unsqueeze(1)) # [1, 32, 32, nG]
        sc_relu = F.relu(sc_raw * (128 ** -0.5))
        kp_scores_ref = torch.matmul((kp_w * (32 ** -0.5)).unsqueeze(-2), sc_relu).squeeze(-2) # [1, 32, nG]

        # Build sparse top-3 groups (=12 tokens) + tail (<=3) = 15 indices per query
        budget_g = 3
        topk_idx = torch.full((T_mla, budget_g * 4 + 3), -1, dtype=torch.int32)
        for t in range(T_mla):
            cg = (t + 1) // 4
            if cg > 0:
                sc_t = kp_scores_ref[0, t, :cg]
                k_take = min(cg, budget_g)
                gs = torch.topk(sc_t, k=k_take).indices
                pos = 0
                for g in gs.tolist():
                    for j in range(4):
                        topk_idx[t, pos] = g * 4 + j; pos += 1
            for j in range(cg * 4, t + 1):
                topk_idx[t, budget_g * 4 + (j - cg * 4)] = j

        # Official Expanded-KV Reference Attention (exact Glm5NextTextAttention math!)
        kv_exp = F.linear(cKV_ref, kvb_w).view(1, T_mla, 64, 512).transpose(1, 2) # [1, 64, 32, 512]
        K_exp, V_exp = kv_exp.split([256, 256], dim=-1)                           # [1, 64, 32, 256]
        Q_t = Q_ref.transpose(1, 2)                                               # [1, 64, 32, 256]
        attn_logits = torch.matmul(Q_t, K_exp.transpose(-1, -2)) * (256 ** -0.5)  # [1, 64, 32, 32]
        mask = torch.full((T_mla, T_mla), float("-inf"))
        for t in range(T_mla):
            for idx_v in topk_idx[t].tolist():
                if idx_v >= 0: mask[t, idx_v] = 0.0
        attn_probs = F.softmax(attn_logits + mask.view(1, 1, T_mla, T_mla), dim=-1)
        mla_out_ref = torch.matmul(attn_probs, V_exp).transpose(1, 2).contiguous() # [1, 32, 64, 256]

        # Split kvb_w into WK[64, 256, 512] and WV[64, 256, 512] for Absorbed Metal kernel!
        kvb_h = kvb_w.view(64, 512, 512)
        WK_h, WV_h = kvb_h[:, :256, :].contiguous(), kvb_h[:, 256:, :].contiguous()

    save_f32(kp_k[0], "kp_keys.bin"); save_f32(kp_g[0], "kp_gates.bin"); save_f32(idx_ape, "kp_ape.bin")
    save_f32(kp_q[0], "kp_q.bin"); save_f32(kp_w[0], "kp_w.bin")
    save_f32(Q_ref[0], "mla_Q.bin"); save_f32(cKV_ref[0], "mla_cKV.bin")
    save_f32(WK_h, "mla_WK.bin"); save_f32(WV_h, "mla_WV.bin")
    topk_idx.numpy().astype(np.int32).tofile(TMP_DIR / "mla_topkIdx.bin")

    # =========================================================================
    # [4] Real Layer-3 Top-8 Router + Real Layer-3 Sign-Abs-VQ8-256 Expert!
    # =========================================================================
    router = Glm5NextTextTopkRouter(cfg).eval()
    with torch.no_grad():
        router.weight.copy_(get_t("model.language_model.layers.3.mlp.gate.weight").float())
        router.e_score_correction_bias.copy_(get_t("model.language_model.layers.3.mlp.gate.e_score_correction_bias").float())
    rx = torch.randn(1, 4, 4096) * 0.5
    with torch.no_grad():
        _, rw_ref, ridx_ref = router(rx)

    save_f32(rx[0], "router_x.bin"); save_f32(router.weight, "router_W.bin"); save_f32(router.e_score_correction_bias, "router_b.bin")

    # Quantize real Layer-3 Expert #0 (gate, up, down) with Sign-Abs-VQ8-256 (4KB SRAM, 2.00 b/w)
    dev_mps = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    e_id = int(ridx_ref[0, 0].item())
    ep = f"model.language_model.layers.3.mlp.experts.{e_id}."
    Wg = dequant_fp8(get_t(ep + "gate_proj.weight"), get_t(ep + "gate_proj.weight_scale_inv")).to(dev_mps)
    Wu = dequant_fp8(get_t(ep + "up_proj.weight"),   get_t(ep + "up_proj.weight_scale_inv")).to(dev_mps)
    Wd = dequant_fp8(get_t(ep + "down_proj.weight"), get_t(ep + "down_proj.weight_scale_inv")).to(dev_mps)

    s4096 = torch.where(torch.rand(4096, device=dev_mps) > 0.5, 1.0, -1.0)
    s2048 = torch.where(torch.rand(2048, device=dev_mps) > 0.5, 1.0, -1.0)

    # Train universal 256x8 positive Gaussian codebook (4 KB FP16)
    g_samp = torch.randn(65536, 8, device=dev_mps).abs()
    cb = g_samp[:256].clone()
    for _ in range(15):
        d2 = cb.pow(2).sum(1).unsqueeze(0) - 2.0 * (g_samp @ cb.T)
        ii = d2.argmin(dim=1)
        acc = torch.zeros_like(cb); cnt = torch.zeros(256, device=dev_mps)
        acc.index_add_(0, ii, g_samp); cnt.index_add_(0, ii, torch.ones_like(ii, dtype=torch.float32))
        cb = torch.where(cnt.unsqueeze(1) > 0, acc / torch.clamp(cnt.unsqueeze(1), min=1.0), cb)
    cb_f16 = cb.to(torch.float16)
    cb_f32 = cb_f16.to(torch.float32)
    cb_sq  = cb_f32.pow(2).sum(1)

    def pack_savq8_256(W, sgn):
        M, K = W.shape
        Wr = fwht_b1024(W * sgn.unsqueeze(0))
        sc = torch.sqrt(Wr.pow(2).mean(dim=1) + 1e-12).to(torch.float16)
        Wn = (Wr / sc.to(torch.float32).unsqueeze(1)).reshape(-1, 8)
        Wa = Wn.abs()
        # Chunked nearest-neighbor
        idx_all = torch.empty(Wa.shape[0], dtype=torch.int32, device=W.device)
        for s0 in range(0, Wa.shape[0], 65536):
            xb = Wa[s0:s0 + 65536]
            d2 = cb_sq.unsqueeze(0) - 2.0 * (xb @ cb_f32.T)
            idx_all[s0:s0 + 65536] = d2.argmin(dim=1).to(torch.int32)
        sgn_bits = (Wn < 0).to(torch.int32)
        powers = (1 << torch.arange(8, device=W.device, dtype=torch.int32))
        s_byte = (sgn_bits * powers.unsqueeze(0)).sum(dim=1)
        codes = (idx_all | (s_byte << 8)).reshape(M, K // 8).cpu().numpy().astype(np.uint16)
        # Reconstruct exact FP16-decoded matrix for bit-parity reference
        Q = torch.where(Wn < 0, -1.0, 1.0) * cb_f32[idx_all]
        Wr_hat = Q.reshape(M, K) * sc.to(torch.float32).unsqueeze(1)
        W_hat = fwht_b1024(Wr_hat) * sgn.unsqueeze(0)
        return codes, sc.cpu().numpy().astype(np.float16), W_hat.cpu()

    g_c, g_s, Wg_hat = pack_savq8_256(Wg, s4096)
    u_c, u_s, Wu_hat = pack_savq8_256(Wu, s4096)
    d_c, d_s, Wd_hat = pack_savq8_256(Wd, s2048)

    ex_x = rx[0, 0] # [4096]
    def run_mlp(x, wg, wu, wd):
        g = F.linear(x, wg).clamp(max=10.0)
        u = F.linear(x, wu).clamp(min=-10.0, max=10.0)
        return F.linear(F.silu(g) * u, wd)

    with torch.no_grad():
        exp_fp8_ref = run_mlp(ex_x, Wg.cpu(), Wu.cpu(), Wd.cpu())
        exp_vq_ref  = run_mlp(ex_x, Wg_hat, Wu_hat, Wd_hat)

    save_f32(ex_x, "exp_x.bin")
    cb_f16.cpu().numpy().tofile(TMP_DIR / "exp_cb256.bin")
    s4096.cpu().to(torch.float16).numpy().tofile(TMP_DIR / "exp_s4096.bin")
    s2048.cpu().to(torch.float16).numpy().tofile(TMP_DIR / "exp_s2048.bin")
    g_c.tofile(TMP_DIR / "exp_gCode.bin"); g_s.tofile(TMP_DIR / "exp_gSc.bin")
    u_c.tofile(TMP_DIR / "exp_uCode.bin"); u_s.tofile(TMP_DIR / "exp_uSc.bin")
    d_c.tofile(TMP_DIR / "exp_dCode.bin"); d_s.tofile(TMP_DIR / "exp_dSc.bin")

    print("=== Running Native Metal M4.3 Kernels (bin/glm5_next_parity) ===")
    subprocess.run(["./bin/glm5_next_parity", str(TMP_DIR)], check=True)

    print("\n=== PyTorch (transformers glm5_next) <-> Native Metal Exact Parity Results ===")
    metrics("1a. mHC Collapsed Input X (L3)",   x_ref[0],    load_f32("mhc_outX_metal.bin", (4, 4096)))
    metrics("1b. mHC Sinkhorn Comb 4x4 (L3)",   comb_ref[0], load_f32("mhc_outComb_metal.bin", (4, 4, 4)))
    metrics("1c. mHC Mixed 4-Stream H (L3)",    H_out_ref[0],load_f32("mhc_outH_metal.bin", (4, 4, 4096)))
    metrics("2a. KDA T=12 Output (64x128)",     kda_out_ref[0], load_f32("kda_out_metal.bin", (12, 64, 128)))
    metrics("2b. KDA Final FP32 State S",       state_ref[0],   load_f32("kda_state_metal.bin", (64, 128, 128)))
    metrics("3a. KPool-4 Compressed Keys (L3)", kpool_ref[0],   load_f32("kp_pool_metal.bin", (8, 128)))
    metrics("3b. KPool-4 Indexer Scores (L3)",  kp_scores_ref[0], load_f32("kp_scores_metal.bin", (32, 8)))
    metrics("3c. Absorbed vs Expanded MLA (L3)",mla_out_ref[0], load_f32("mla_out_metal.bin", (32, 64, 256)))

    ridx_m = np.fromfile(TMP_DIR / "router_idx_metal.bin", dtype=np.int32).reshape(4, 8)
    rw_m   = np.fromfile(TMP_DIR / "router_w_metal.bin",   dtype=np.float32).reshape(4, 8)
    # Compare sorted sets per token (top-8 may be unordered in PyTorch)
    exact_sets = sum(set(ridx_ref[t].tolist()) == set(ridx_m[t].tolist()) for t in range(4))
    w_match = []
    for t in range(4):
        rmap = dict(zip(ridx_ref[t].tolist(), rw_ref[t].tolist()))
        for e, w in zip(ridx_m[t].tolist(), rw_m[t].tolist()):
            w_match.append(abs(rmap.get(e, -1.0) - w))
    print(f"  {'4a. MoE Top-8 Router (L3, 288->8)':34s} | Exact Top-8 Set = {exact_sets}/4 | MaxWeightErr = {max(w_match):.6f}")

    exp_m = load_f32("exp_out_metal.bin", (4096,))
    metrics(f"5a. L3 Expert #{e_id} SAVQ8 Metal vs PT", exp_vq_ref,  exp_m)
    metrics(f"5b. L3 Expert #{e_id} SAVQ8 vs Raw FP8",  exp_fp8_ref, exp_m)

if __name__ == "__main__":
    main()
