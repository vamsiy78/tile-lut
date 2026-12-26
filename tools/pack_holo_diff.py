#!/usr/bin/env python3
"""
TileLUT-Holo + FlashDiff-Metal (.holo v1) Packer:
  - Trains ONE global 64 KB Cross-Layer Shared Basis U_global[4096, 8] (FP16) shared by ALL layers
  - Block-1024 Fast Walsh-Hadamard Transform (RHT) across all linear projections
  - MPS-accelerated Block-8 Vector-LDLQ (Reverse-Cholesky H = U D U^T)
  - 1 uint16 per 8 weights = EXACTLY 2.000 b/w:
      bits  0..11 (12b): atom index in U_global[0..4095] (64 KB L1/L2 hot!)
      bits 12..15 ( 4b): signed magnitude index in per-matrix mag16[16] (FP16)
  - Group-32 INT8 embeddings (+ LM head if untied)
"""
import argparse, json, math, os, struct, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MAG8_INIT = np.array([0.85, 1.35, 1.75, 2.10, 2.45, 2.85, 3.35, 4.10], dtype=np.float32)

def fwht_b1024_np(x: np.ndarray) -> np.ndarray:
    orig_shape = x.shape
    K = orig_shape[-1]
    assert K % 1024 == 0, f"K={K} must be multiple of 1024"
    y = x.astype(np.float32, copy=True).reshape(-1, 1024)
    h = 1
    while h < 1024:
        y = y.reshape(-1, 1024 // (2 * h), 2, h)
        a = y[..., 0, :].copy()
        b = y[..., 1, :]
        y[..., 0, :] = a + b
        y[..., 1, :] = a - b
        y = y.reshape(-1, 1024)
        h <<= 1
    y *= (1.0 / 32.0)
    return y.reshape(orig_shape)

def reverse_cholesky_u(H: np.ndarray, damp: float = 0.01) -> np.ndarray:
    K = H.shape[0]
    H64 = 0.5 * (H.astype(np.float64) + H.astype(np.float64).T)
    mean_d = float(np.mean(np.diag(H64)))
    if mean_d <= 0.0:
        mean_d = 1.0
    for mult in (1.0, 2.0, 5.0, 10.0, 50.0):
        try:
            Hd = H64 + (damp * mult * mean_d) * np.eye(K, dtype=np.float64)
            Lf = np.linalg.cholesky(Hd[::-1, ::-1])
            U_raw = Lf[::-1, ::-1]
            dv = np.diag(U_raw)
            return (U_raw / dv[None, :]).astype(np.float32)
        except np.linalg.LinAlgError:
            continue
    return np.eye(K, dtype=np.float32)

def train_global_basis(model, signs_per_layer, n_atoms=4096, iters=12, seed=2026):
    """Train ONE 64 KB sign-symmetric spherical K-Means basis U_global[4096, 8] across all layers."""
    t0 = time.time()
    dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    rng = np.random.default_rng(seed)

    samples = []
    for l, layer in enumerate(model.model.layers):
        for mod, sgn in [
            (layer.self_attn.q_proj, signs_per_layer[l]["attn"]),
            (layer.mlp.gate_proj,    signs_per_layer[l]["mlp"]),
            (layer.mlp.down_proj,    signs_per_layer[l]["down"]),
        ]:
            W = mod.weight.detach().numpy().astype(np.float32)
            r_idx = rng.choice(W.shape[0], size=min(128, W.shape[0]), replace=False)
            W_rot = fwht_b1024_np(W[r_idx] * sgn[None, :])
            W_rot /= (np.sqrt(np.mean(W_rot ** 2, axis=1, keepdims=True)) + 1e-8)
            samples.append(W_rot.reshape(-1, 8))
    X = np.concatenate(samples, axis=0)
    # Cap at 262,144 8D vectors for fast MPS spherical K-Means
    if X.shape[0] > 262144:
        X = X[rng.choice(X.shape[0], size=262144, replace=False)]
    X_t = torch.from_numpy(X).to(dev)
    X_norm = F.normalize(X_t, dim=-1)

    init_idx = torch.randperm(X_norm.shape[0], device=dev)[:n_atoms]
    U = X_norm[init_idx].clone()

    bs = 32768
    for it in range(iters):
        acc = torch.zeros_like(U)
        cnt = torch.zeros(n_atoms, device=dev)
        cos_sum = 0.0
        for s0 in range(0, X_norm.shape[0], bs):
            xb = X_norm[s0:s0 + bs]
            dots = xb @ U.T  # [bs, n_atoms]
            best_v, best_i = dots.abs().max(dim=1)
            sgn_v = torch.where(dots.gather(1, best_i.unsqueeze(1)).squeeze(1) >= 0, 1.0, -1.0)
            acc.index_add_(0, best_i, xb * sgn_v.unsqueeze(1))
            cnt.index_add_(0, best_i, torch.ones_like(sgn_v))
            cos_sum += float(best_v.sum().item())
        dead = (cnt < 0.5)
        if dead.any():
            n_dead = int(dead.sum().item())
            acc[dead] = X_norm[torch.randint(0, X_norm.shape[0], (n_dead,), device=dev)]
        U = F.normalize(acc, dim=-1)
    mean_cos = cos_sum / X_norm.shape[0]
    U_f16 = U.cpu().numpy().astype(np.float16)
    # Re-normalize in FP32 after FP16 rounding so decoder & packer match bit-for-bit!
    U_f32_exact = U_f16.astype(np.float32)
    print(f"Trained 64 KB Global Shared Basis U_global[{n_atoms}, 8] in {time.time()-t0:.1f}s on {dev} | Mean |cos|={mean_cos:.4f}")
    return U_f16, U_f32_exact

def quant_vec_ldlq(W_f32: np.ndarray, signs: np.ndarray, H_rot: np.ndarray,
                   U_t: torch.Tensor, U_sq: torch.Tensor, dev: torch.device):
    """
    MPS-accelerated Block-8 Vector-LDLQ using the 64 KB shared basis U_global[4096, 8].
    Encodes each 8-weight block into ONE uint16 (2.000 b/w):
      bits  0..11: atom index [0..4095]
      bits 12..15: index into mag16[16] (8 negative, 8 positive FP16 scales)
    """
    M, K = W_f32.shape
    nBlk = K // 8
    W_rot = fwht_b1024_np(W_f32 * signs[None, :])
    U_chol = reverse_cholesky_u(H_rot, damp=0.01)

    row_rms = np.sqrt(np.mean(W_rot ** 2, axis=1) + 1e-12)
    row_sc = np.maximum(row_rms.astype(np.float16), np.float16(1e-5))
    W_norm = (W_rot / row_sc.astype(np.float32)[:, None]).astype(np.float32)

    # Build 16-entry signed FP16 magnitude LUT (exact FP16 round-trip!)
    mag16_f16 = np.concatenate([-MAG8_INIT[::-1], MAG8_INIT]).astype(np.float16)
    mag16_f32 = mag16_f16.astype(np.float32)
    pos8_t = torch.from_numpy(mag16_f32[8:]).to(dev) # 8 positive levels (indices 8..15)
    neg8_t = torch.from_numpy(mag16_f32[:8]).to(dev) # 8 negative levels (indices 0..7)
    mag16_t = torch.from_numpy(mag16_f32).to(dev)

    W_orig_t = torch.from_numpy(W_norm).to(dev)
    W_til_t  = W_orig_t.clone()
    U_chol_t = torch.from_numpy(U_chol).to(dev)
    Q_norm_t = torch.empty_like(W_orig_t)
    codes_t  = torch.empty((M, nBlk), dtype=torch.int32, device=dev)

    # Note: U_t is [4096, 8] (exact FP16-decoded values), U_sq is ||u||^2 (~1.0)
    inv_usq = 1.0 / torch.clamp(U_sq, min=1e-6)
    row_ar = torch.arange(M, device=dev)

    for b in range(nBlk):
        c0 = b * 8
        c1 = c0 + 8
        wb = W_til_t[:, c0:c1]          # [M, 8]
        dots = wb @ U_t.T               # [M, 4096]
        # Exact optimal projection scalar c* = (w.u) / ||u||^2 -> max reduction (w.u)^2 / ||u||^2
        score = (dots * dots) * inv_usq.unsqueeze(0)
        atom = score.argmax(dim=1)      # [M]
        c_opt = dots[row_ar, atom] * inv_usq[atom]

        # Quantize c_opt to nearest entry in mag16_f32 (0..7 neg, 8..15 pos)
        mi = (c_opt.unsqueeze(1) - mag16_t.unsqueeze(0)).abs().argmin(dim=1) # [M] in 0..15
        cq = mag16_t[mi]
        qb = cq.unsqueeze(1) * U_t[atom] # [M, 8]

        Q_norm_t[:, c0:c1] = qb
        codes_t[:, b] = atom | (mi << 12)

        if c1 < K:
            eb = W_orig_t[:, c0:c1] - qb # [M, 8]
            W_til_t[:, c1:] += eb @ U_chol_t[c0:c1, c1:]

    Q_norm = Q_norm_t.cpu().numpy()
    codes = codes_t.cpu().numpy().astype(np.uint16)
    W_rot_hat = Q_norm * row_sc.astype(np.float32)[:, None]

    E = (W_rot - W_rot_hat).astype(np.float64)
    H64 = H_rot.astype(np.float64)
    err_H = float(np.sum((E @ H64) * E))
    sig_H = float(np.sum((W_rot.astype(np.float64) @ H64) * W_rot.astype(np.float64))) + 1e-12
    rel_mse = 100.0 * err_H / sig_H

    W_orig_hat = fwht_b1024_np(W_rot_hat) * signs[None, :]
    return codes, row_sc, mag16_f16, W_orig_hat, rel_mse

def quant_int8_g32(W_f32: np.ndarray):
    V, d = W_f32.shape
    g = W_f32.reshape(V, d // 32, 32)
    sc = (np.max(np.abs(g), axis=2) / 127.0).astype(np.float16)
    sc_f = np.maximum(sc.astype(np.float32), 1e-8)
    q = np.clip(np.rint(g / sc_f[:, :, None]), -127, 127).astype(np.int8).reshape(V, d)
    W_hat = (q.reshape(V, d // 32, 32).astype(np.float32) * sc.astype(np.float32)[:, :, None]).reshape(V, d)
    return q, sc, W_hat

def build_local_calibration(tok, n_seqs: int = 16, seq_len: int = 192):
    chunks = []
    for rel in ("README.md", "BENCHMARKS.md", "FORMATS.md",
                "tools/pack_qtip_sparse.py", "tools/pack_warp_rans.py",
                "lut/engines/flash_qtip_sparse.swift"):
        fp = Path(rel)
        if fp.exists():
            chunks.append(fp.read_text(errors="ignore")[:24000])
    corpus = "\n\n".join(chunks)
    ids = tok(corpus, add_special_tokens=False)["input_ids"]
    seqs = []
    stride = max(1, (len(ids) - seq_len) // max(1, n_seqs))
    for i in range(n_seqs):
        s0 = i * stride
        if s0 + seq_len <= len(ids):
            seqs.append(torch.tensor(ids[s0:s0 + seq_len], dtype=torch.long).unsqueeze(0))
    return seqs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_id")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cal_seqs", type=int, default=16)
    ap.add_argument("--seq_len", type=int, default=192)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

    print(f"Loading {args.model_id} ...")
    tok = AutoTokenizer.from_pretrained(args.model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.float32, local_files_only=True)
    model.eval()
    cfg = model.config

    nL = int(cfg.num_hidden_layers); d = int(cfg.hidden_size); inter = int(cfg.intermediate_size)
    nH = int(cfg.num_attention_heads); nKV = int(cfg.num_key_value_heads)
    hd = int(getattr(cfg, "head_dim", d // nH)); q_out = nH * hd; V = int(cfg.vocab_size)
    rms_eps = float(cfg.rms_norm_eps); rope_theta = float(getattr(cfg, "rope_theta", 1000000.0))
    tie = bool(getattr(cfg, "tie_word_embeddings", False))
    l0 = model.model.layers[0]
    has_qk_norm = hasattr(l0.self_attn, "q_norm") and (l0.self_attn.q_norm is not None)
    has_qkv_bias = (l0.self_attn.q_proj.bias is not None)

    print(f"Arch: L={nL} d={d} inter={inter} H={nH} KV={nKV} hd={hd} V={V} tie={tie} qk_norm={has_qk_norm}")
    print(f"TileLUT-Holo v1: ONE 64 KB Shared L2 Basis U[4096, 8] + Block-8 Vector-LDLQ (2.000 b/w) on {dev}")

    eval_text = (
        "import heapq\nfrom typing import Dict, List, Tuple\n\n"
        "def dijkstra(graph: Dict[int, List[Tuple[int, float]]], start: int) -> Dict[int, float]:\n"
        "    dist = {start: 0.0}\n    pq = [(0.0, start)]\n    while pq:\n"
        "        d, u = heapq.heappop(pq)\n        if d > dist.get(u, float('inf')): continue\n"
        "        for v, w in graph.get(u, []):\n            nd = d + w\n"
        "            if nd < dist.get(v, float('inf')):\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n"
        "    return dist\n\n"
        "Apple Silicon unified memory pairs LPDDR5X DRAM bandwidth with high-throughput AMX matrix units and on-die SRAM caches. "
        "When weights are rotated via a Fast Walsh-Hadamard Transform, outlier channels spread evenly across coordinates, allowing "
        "low-bit trellis quantization to approach the Gaussian rate-distortion limit without storing lookup tables. Combining this "
        "with dynamic SwiGLU neuron sparsity skips loading dead channels of the up and down projections directly from memory.\n"
    )
    eval_ids = tok(eval_text, return_tensors="pt")["input_ids"]
    with torch.no_grad():
        fp_logits = model(eval_ids).logits[:, :-1, :]
        fp_ppl = math.exp(F.cross_entropy(fp_logits.reshape(-1, V), eval_ids[:, 1:].reshape(-1)).item())
    print(f"FP32 Held-out Eval PPL = {fp_ppl:.3f} ({eval_ids.shape[1]} tok)")

    rng = np.random.default_rng(args.seed)
    signs_list = [{
        "attn": rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=d),
        "o":    rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=q_out),
        "mlp":  rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=d),
        "down": rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=inter),
    } for _ in range(nL)]

    # 1. Train ONE global 64 KB shared L2 basis across all layers
    U_f16, U_f32_exact = train_global_basis(model, signs_list, n_atoms=4096, iters=12, seed=args.seed)
    U_t  = torch.from_numpy(U_f32_exact).to(dev)
    U_sq = (U_t * U_t).sum(dim=1)

    cal_seqs = build_local_calibration(tok, args.cal_seqs, args.seq_len)

    blobs = []
    cur_off = 0
    def add_blob(arr: np.ndarray) -> int:
        nonlocal cur_off
        raw = np.ascontiguousarray(arr).tobytes()
        pad = (64 - (cur_off % 64)) % 64
        if pad:
            blobs.append(b"\x00" * pad); cur_off += pad
        off = cur_off
        blobs.append(raw); cur_off += len(raw)
        return off

    emb_w = model.model.embed_tokens.weight.detach().numpy().astype(np.float32)
    emb_q, emb_s, emb_hat = quant_int8_g32(emb_w)
    model.model.embed_tokens.weight.data.copy_(torch.from_numpy(emb_hat))

    mag16_global = np.concatenate([-MAG8_INIT[::-1], MAG8_INIT]).astype(np.float16)
    global_meta = {
        "u_global":   add_blob(U_f16),        # 64 KB shared across ALL layers!
        "mag16":      add_blob(mag16_global), # 32 B signed magnitude LUT
        "embed_q":    add_blob(emb_q),
        "embed_s":    add_blob(emb_s),
        "final_norm": add_blob(model.model.norm.weight.detach().numpy().astype(np.float32)),
    }
    if not tie:
        lm_w = model.lm_head.weight.detach().numpy().astype(np.float32)
        lm_q, lm_s, lm_hat = quant_int8_g32(lm_w)
        model.lm_head.weight.data.copy_(torch.from_numpy(lm_hat))
        global_meta["lm_q"] = add_blob(lm_q)
        global_meta["lm_s"] = add_blob(lm_s)

    hiddens, pos_embs = [], []
    with torch.no_grad():
        for sq in cal_seqs:
            h = model.model.embed_tokens(sq)
            pos_ids = torch.arange(sq.shape[1], dtype=torch.long).unsqueeze(0)
            hiddens.append(h)
            pos_embs.append(model.model.rotary_emb(h, pos_ids))

    layer_metas = []
    all_rmse = []
    for l, layer in enumerate(model.model.layers):
        tl = time.time()
        sg = signs_list[l]
        H_attn = np.zeros((d, d), dtype=np.float64)
        H_o    = np.zeros((q_out, q_out), dtype=np.float64)
        H_mlp  = np.zeros((d, d), dtype=np.float64)
        H_dn   = np.zeros((inter, inter), dtype=np.float64)
        n_tot  = 0

        def mk_h(H_acc, sgn_v, count_flag=False):
            def _h(m, inp, out):
                nonlocal n_tot
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).numpy().astype(np.float32)
                xr = fwht_b1024_np(x * sgn_v[None, :]).astype(np.float64)
                H_acc[:] += xr.T @ xr
                if count_flag: n_tot += x.shape[0]
            return _h

        hks = [
            layer.self_attn.q_proj.register_forward_hook(mk_h(H_attn, sg["attn"], True)),
            layer.self_attn.o_proj.register_forward_hook(mk_h(H_o,    sg["o"])),
            layer.mlp.gate_proj.register_forward_hook(mk_h(H_mlp,     sg["mlp"])),
            layer.mlp.down_proj.register_forward_hook(mk_h(H_dn,      sg["down"])),
        ]
        with torch.no_grad():
            for sq_h, pe in zip(hiddens, pos_embs):
                _ = layer(sq_h, position_embeddings=pe)
        for hk in hks: hk.remove()
        H_attn /= n_tot; H_o /= n_tot; H_mlp /= n_tot; H_dn /= n_tot

        lm = {
            "in_norm":   add_blob(layer.input_layernorm.weight.detach().numpy().astype(np.float32)),
            "post_norm": add_blob(layer.post_attention_layernorm.weight.detach().numpy().astype(np.float32)),
            "s_attn":    add_blob(sg["attn"].astype(np.float16)),
            "s_o":       add_blob(sg["o"].astype(np.float16)),
            "s_mlp":     add_blob(sg["mlp"].astype(np.float16)),
            "s_down":    add_blob(sg["down"].astype(np.float16)),
        }
        if has_qk_norm:
            lm["q_norm"] = add_blob(layer.self_attn.q_norm.weight.detach().numpy().astype(np.float32))
            lm["k_norm"] = add_blob(layer.self_attn.k_norm.weight.detach().numpy().astype(np.float32))
        if has_qkv_bias:
            lm["bq"] = add_blob(layer.self_attn.q_proj.bias.detach().numpy().astype(np.float32))
            lm["bk"] = add_blob(layer.self_attn.k_proj.bias.detach().numpy().astype(np.float32))
            lm["bv"] = add_blob(layer.self_attn.v_proj.bias.detach().numpy().astype(np.float32))

        for nm, mod, sgn_v, H_v in [
            ("wq",    layer.self_attn.q_proj, sg["attn"], H_attn),
            ("wk",    layer.self_attn.k_proj, sg["attn"], H_attn),
            ("wv",    layer.self_attn.v_proj, sg["attn"], H_attn),
            ("wo",    layer.self_attn.o_proj, sg["o"],    H_o),
            ("wgate", layer.mlp.gate_proj,    sg["mlp"],  H_mlp),
            ("wup",   layer.mlp.up_proj,      sg["mlp"],  H_mlp),
            ("wdown", layer.mlp.down_proj,    sg["down"], H_dn),
        ]:
            W = mod.weight.detach().numpy().astype(np.float32)
            codes, sc, _, W_hat, rmse = quant_vec_ldlq(W, sgn_v, H_v, U_t, U_sq, dev)
            mod.weight.data.copy_(torch.from_numpy(W_hat))
            lm[f"{nm}_idx"] = add_blob(codes)
            lm[f"{nm}_sc"]  = add_blob(sc)
            all_rmse.append(rmse)

        with torch.no_grad():
            for i in range(len(hiddens)):
                out_l = layer(hiddens[i], position_embeddings=pos_embs[i])
                hiddens[i] = out_l[0] if isinstance(out_l, tuple) else out_l

        layer_metas.append(lm)
        if l == 0 or (l + 1) % 7 == 0 or l == nL - 1:
            print(f"  L{l:02d}/{nL-1} ({time.time()-tl:4.2f}s) | Avg Vec-LDLQ H-RelMSE = {np.mean(all_rmse):.2f}%")

    print("\nEvaluating end-to-end TileLUT-Holo PyTorch model on held-out eval text ...")
    with torch.no_grad():
        q_logits = model(eval_ids).logits[:, :-1, :]
        q_ppl = math.exp(F.cross_entropy(q_logits.reshape(-1, V), eval_ids[:, 1:].reshape(-1)).item())
        cos_fp = F.cosine_similarity(fp_logits[0, -1].unsqueeze(0), q_logits[0, -1].unsqueeze(0)).item()
        t1_match = (q_logits.argmax(dim=-1) == fp_logits.argmax(dim=-1)).float().mean().item() * 100.0
    print(f"  TileLUT-Holo (64KB Basis, 2.00 b/w): PPL = {q_ppl:.3f} (FP32={fp_ppl:.3f}) | Last-tok cos = {cos_fp:.4f} | Top-1 vs FP32 = {t1_match:.1f}%")

    ref_ids = eval_ids[0, :16].numpy().astype(np.int32)
    with torch.no_grad():
        ref_out = model(eval_ids[:, :16]).logits[0].numpy().astype(np.float32)
    ref_path = str(Path(args.out).with_suffix(".ref.npz"))
    np.savez(ref_path, ids=ref_ids, last_logits=ref_out[-1], top5=np.argsort(-ref_out[-1])[:5].astype(np.int32))
    print(f"  Saved Metal parity reference: {ref_path} (Top-5={np.argsort(-ref_out[-1])[:5].tolist()})")

    header = {
        "model_id": args.model_id,
        "n_layers": nL, "d": d, "inter": inter, "n_heads": nH, "n_kv": nKV, "head_dim": hd,
        "vocab_size": V, "rms_eps": rms_eps, "rope_theta": rope_theta,
        "tie_word_embeddings": tie, "has_qk_norm": has_qk_norm, "has_qkv_bias": has_qkv_bias,
        "n_atoms": 4096, "atom_dim": 8, "bits_per_weight": 2.0,
        "global": global_meta, "layers": layer_metas,
    }
    h_bytes = json.dumps(header).encode("utf-8")
    prefix = struct.pack("<4sIII", b"HOLO", 1, len(h_bytes), 0)
    hdr_total = len(prefix) + len(h_bytes)
    data_start = ((hdr_total + 4095) // 4096) * 4096

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(prefix); f.write(h_bytes); f.write(b"\x00" * (data_start - hdr_total))
        for b in blobs: f.write(b)

    print(f"\nPacked {out_path} ({out_path.stat().st_size / (1024*1024):.1f} MB) in {time.time()-t0:.1f}s total.")

if __name__ == "__main__":
    main()
