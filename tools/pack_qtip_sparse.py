#!/usr/bin/env python3
"""
FlashQTIP-Sparse (.fqts v1) Packer with Full GPU Reverse-Cholesky U-LDLQ & Sequential Calibration:
  - Input-axis RHT + Column-Axis U-LDLQ (B=16, state-carried L=12 QTIP Viterbi) on Q, K, V, O, Gate, Up
  - Output-axis RHT + Row-Axis U-LDLQ (B=64 neurons, full-row L=12 QTIP Viterbi) on Neuron-Contiguous W_down^T
  - Sequential layer-by-layer activation propagation so Layer l+1 Hessian matches Layer l quantized output
  - Calibrated Weighted TEAL channel importance ch_imp[inter]
  - Group-32 INT8 embeddings (+ LM head if untied)
"""
import argparse, json, math, os, struct, subprocess, tempfile, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

QTIP_STD_RAW = 0.87973

def fwht_np(x: np.ndarray) -> np.ndarray:
    y = x.astype(np.float32, copy=True)
    n = y.shape[-1]
    assert (n & (n - 1)) == 0, f"FWHT dim {n} must be power of 2"
    h = 1
    while h < n:
        y = y.reshape(-1, n // (2 * h), 2, h)
        a = y[..., 0, :].copy()
        b = y[..., 1, :]
        y[..., 0, :] = a + b
        y[..., 1, :] = a - b
        y = y.reshape(x.shape)
        h <<= 1
    return y / math.sqrt(n)

def qtip_decode_np(packed_u32: np.ndarray, rows: int, K: int, kbits: int) -> np.ndarray:
    words_per_row = (K // 64) * kbits
    u = packed_u32.reshape(rows, words_per_row)
    n_steps = K // 2
    st = np.zeros(rows, dtype=np.uint32)
    out = np.empty((rows, K), dtype=np.float32)
    mask_sym = np.uint32((1 << kbits) - 1)
    shift_top = np.uint32(12 - kbits)
    for t in range(n_steps):
        bp = t * kbits
        wi, bi = bp >> 5, bp & 31
        sym = (u[:, wi] >> np.uint32(bi)) & mask_sym
        if bi + kbits > 32:
            sym |= (u[:, wi + 1] << np.uint32(32 - bi)) & mask_sym
        st = (st >> np.uint32(kbits)) | (sym << shift_top)
        x = (st * np.uint32(0x9E3779B1) + np.uint32(0x85EBCA6B)) & np.uint32(0xFFFFFFFF)
        h = (x & np.uint32(0x8FFF8FFF)) | np.uint32(0x30003000)
        out[:, 2*t]     = (h & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float32)
        out[:, 2*t + 1] = (h >> np.uint32(16)).astype(np.uint16).view(np.float16).astype(np.float32)
    return out

def reverse_cholesky_ud(H: np.ndarray, damp: float = 0.01):
    """Factorize H + damp*mean(diag)*I = U @ diag(D) @ U.T with unit upper-triangular U."""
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
            U = (U_raw / dv[None, :]).astype(np.float32)
            D = (dv ** 2).astype(np.float32)
            D = D / (np.mean(D) + 1e-12)
            return U, D
        except np.linalg.LinAlgError:
            continue
    return np.eye(K, dtype=np.float32), np.ones(K, dtype=np.float32)

def quant_col_ldlq(W_f32: np.ndarray, signs: np.ndarray, H_rot: np.ndarray,
                   kbits: int, blockB: int, qbin: str, td: str):
    rows, K = W_f32.shape
    W_rot = fwht_np(W_f32 * signs[None, :])
    U, D = reverse_cholesky_ud(H_rot, damp=0.01)

    # Row scale rounded to FP16 BEFORE LDLQ so error feedback is exact in FP16-scaled space
    row_rms = np.sqrt(np.mean(W_rot ** 2, axis=1) + 1e-12)
    row_sc = np.maximum((row_rms / QTIP_STD_RAW).astype(np.float16), np.float16(1e-5))
    W_norm = (W_rot / row_sc.astype(np.float32)[:, None]).astype(np.float32)

    w_p = os.path.join(td, "w.bin")
    u_p = os.path.join(td, "u.bin")
    d_p = os.path.join(td, "d.bin")
    o_p = os.path.join(td, "o.bin")
    W_norm.tofile(w_p); U.tofile(u_p); D.tofile(d_p)
    subprocess.run([qbin, "--col_ldlq", w_p, u_p, d_p, o_p, str(rows), str(K), str(kbits), str(blockB)], check=True)

    pk = np.fromfile(o_p, dtype=np.uint32)
    Q = qtip_decode_np(pk, rows, K, kbits)
    W_rot_hat = Q * row_sc.astype(np.float32)[:, None]

    # Measure true Hessian-weighted output RelMSE
    E = (W_rot - W_rot_hat).astype(np.float64)
    H64 = H_rot.astype(np.float64)
    err_H = float(np.sum((E @ H64) * E))
    sig_H = float(np.sum((W_rot.astype(np.float64) @ H64) * W_rot.astype(np.float64))) + 1e-12
    rel_mse = 100.0 * err_H / sig_H

    W_orig_hat = fwht_np(W_rot_hat) * signs[None, :]
    return pk, row_sc, W_orig_hat, rel_mse

def quant_down_row_ldlq(W_down_f32: np.ndarray, signs_out: np.ndarray, H_down: np.ndarray,
                        kbits: int, blockR: int, qbin: str, td: str):
    # W_down_f32: [d, inter] -> transpose to WdT [inter, d], output-axis RHT on d
    WdT = W_down_f32.T.astype(np.float32)
    inter, d = WdT.shape
    WdT_rot = fwht_np(WdT * signs_out[None, :])
    U_down, _ = reverse_cholesky_ud(H_down, damp=0.01)

    w_p  = os.path.join(td, "wd.bin")
    u_p  = os.path.join(td, "ud.bin")
    o_p  = os.path.join(td, "od.bin")
    sc_p = os.path.join(td, "sc.bin")
    WdT_rot.tofile(w_p); U_down.tofile(u_p)
    subprocess.run([qbin, "--row_ldlq", w_p, u_p, o_p, sc_p, str(inter), str(d), str(kbits), str(blockR)], check=True)

    pk = np.fromfile(o_p, dtype=np.uint32)
    row_sc = np.fromfile(sc_p, dtype=np.float16)
    Q = qtip_decode_np(pk, inter, d, kbits)
    WdT_rot_hat = Q * row_sc.astype(np.float32)[:, None]

    # Output MSE: tr((W_down - Q_down) H_down (W_down - Q_down)^T)
    E_T = (WdT_rot - WdT_rot_hat).astype(np.float64) # [inter, d]
    H64 = H_down.astype(np.float64)
    err_H = float(np.sum((H64 @ E_T) * E_T))
    sig_H = float(np.sum((H64 @ WdT_rot.astype(np.float64)) * WdT_rot.astype(np.float64))) + 1e-12
    rel_mse = 100.0 * err_H / sig_H

    WdT_orig_hat = fwht_np(WdT_rot_hat) * signs_out[None, :]
    return pk, row_sc, WdT_orig_hat.T.copy(), rel_mse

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
                "tools/pack_qtip_sparse.py", "lut/engines/flash_inkling2_dflash2.swift",
                "lut/training/convert.py"):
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
    ap.add_argument("--attn_bits", type=float, default=2.0, choices=[1.5, 2.0])
    ap.add_argument("--mlp_bits",  type=float, default=2.0, choices=[1.5, 2.0])
    ap.add_argument("--block_b",   type=int, default=16)
    ap.add_argument("--block_r",   type=int, default=64)
    ap.add_argument("--cal_seqs",  type=int, default=16)
    ap.add_argument("--seq_len",   type=int, default=192)
    ap.add_argument("--qbin", default="./bin/qtip_quant")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    attn_kb = 3 if args.attn_bits == 1.5 else 4
    mlp_kb  = 3 if args.mlp_bits  == 1.5 else 4
    t0 = time.time()

    print(f"Loading {args.model_id} ...")
    tok = AutoTokenizer.from_pretrained(args.model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.float32, local_files_only=True)
    model.eval()
    cfg = model.config

    nL = int(cfg.num_hidden_layers)
    d = int(cfg.hidden_size)
    inter = int(cfg.intermediate_size)
    nH = int(cfg.num_attention_heads)
    nKV = int(cfg.num_key_value_heads)
    hd = int(getattr(cfg, "head_dim", d // nH))
    q_out = nH * hd
    V = int(cfg.vocab_size)
    rms_eps = float(cfg.rms_norm_eps)
    rope_theta = float(getattr(cfg, "rope_theta", 1000000.0))
    tie = bool(getattr(cfg, "tie_word_embeddings", False))
    l0 = model.model.layers[0]
    has_qk_norm = hasattr(l0.self_attn, "q_norm") and (l0.self_attn.q_norm is not None)
    has_qkv_bias = (l0.self_attn.q_proj.bias is not None)

    print(f"Arch: L={nL} d={d} inter={inter} H={nH} KV={nKV} hd={hd} V={V} tie={tie} qk_norm={has_qk_norm}")
    print(f"U-LDLQ QTIP: Attn={args.attn_bits:.1f} b/w, MLP={args.mlp_bits:.1f} b/w, colB={args.block_b}, rowB={args.block_r}")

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

    cal_seqs = build_local_calibration(tok, args.cal_seqs, args.seq_len)
    n_cal_tok = sum(x.shape[1] for x in cal_seqs)
    print(f"Local calibration set: {len(cal_seqs)} seqs x {args.seq_len} = {n_cal_tok} tokens")

    blobs = []
    cur_off = 0
    def add_blob(arr: np.ndarray) -> int:
        nonlocal cur_off
        raw = np.ascontiguousarray(arr).tobytes()
        pad = (64 - (cur_off % 64)) % 64
        if pad:
            blobs.append(b"\x00" * pad)
            cur_off += pad
        off = cur_off
        blobs.append(raw)
        cur_off += len(raw)
        return off

    emb_w = model.model.embed_tokens.weight.detach().numpy().astype(np.float32)
    emb_q, emb_s, emb_hat = quant_int8_g32(emb_w)
    model.model.embed_tokens.weight.data.copy_(torch.from_numpy(emb_hat))

    global_meta = {
        "embed_q": add_blob(emb_q),
        "embed_s": add_blob(emb_s),
        "final_norm": add_blob(model.model.norm.weight.detach().numpy().astype(np.float32)),
    }
    if not tie:
        lm_w = model.lm_head.weight.detach().numpy().astype(np.float32)
        lm_q, lm_s, lm_hat = quant_int8_g32(lm_w)
        model.lm_head.weight.data.copy_(torch.from_numpy(lm_hat))
        global_meta["lm_q"] = add_blob(lm_q)
        global_meta["lm_s"] = add_blob(lm_s)

    # Precompute initial hidden states + rotary embeddings once for fast sequential layer-by-layer pass
    hiddens = []
    pos_embs = []
    with torch.no_grad():
        for sq in cal_seqs:
            h = model.model.embed_tokens(sq)
            pos_ids = torch.arange(sq.shape[1], dtype=torch.long).unsqueeze(0)
            pe = model.model.rotary_emb(h, pos_ids)
            hiddens.append(h)
            pos_embs.append(pe)

    rng = np.random.default_rng(args.seed)
    layer_metas = []
    attn_mses, mlp_mses, down_mses = [], [], []

    with tempfile.TemporaryDirectory() as td:
        for l, layer in enumerate(model.model.layers):
            tl = time.time()
            sgn_attn = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=d)
            sgn_o    = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=q_out)
            sgn_mlp  = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=d)
            sgn_dn   = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=d)

            # 1) Collect full rotated Hessians for Q/K/V, O, Gate/Up, and Down^T on current quantized inputs
            H_attn = np.zeros((d, d), dtype=np.float64)
            H_o    = np.zeros((q_out, q_out), dtype=np.float64)
            H_mlp  = np.zeros((d, d), dtype=np.float64)
            H_down = np.zeros((inter, inter), dtype=np.float64)
            up_sum = np.zeros(inter, dtype=np.float64)
            gate_sq_sum = np.zeros(inter, dtype=np.float64)
            n_tot = 0

            def mk_h_hook(H_acc, sgn_v):
                def _h(m, inp, out):
                    x = inp[0].detach().reshape(-1, inp[0].shape[-1]).numpy().astype(np.float32)
                    xr = fwht_np(x * sgn_v[None, :]).astype(np.float64)
                    H_acc[:] += xr.T @ xr
                return _h
            def _h_down(m, inp, out):
                nonlocal n_tot
                a = inp[0].detach().reshape(-1, inter).numpy().astype(np.float64)
                H_down[:] += a.T @ a
                n_tot += a.shape[0]
            def _h_up(m, inp, out):
                up_sum[:] += out.detach().abs().reshape(-1, inter).sum(dim=0).numpy().astype(np.float64)
            def _h_gate(m, inp, out):
                g = out.detach().reshape(-1, inter).numpy().astype(np.float64)
                gate_sq_sum[:] += np.sum(g * g, axis=0)

            hks = [
                layer.self_attn.q_proj.register_forward_hook(mk_h_hook(H_attn, sgn_attn)),
                layer.self_attn.o_proj.register_forward_hook(mk_h_hook(H_o, sgn_o)),
                layer.mlp.gate_proj.register_forward_hook(mk_h_hook(H_mlp, sgn_mlp)),
                layer.mlp.down_proj.register_forward_hook(_h_down),
                layer.mlp.up_proj.register_forward_hook(_h_up),
                layer.mlp.act_fn.register_forward_hook(_h_gate),
            ]
            with torch.no_grad():
                for sq_h, pe in zip(hiddens, pos_embs):
                    _ = layer(sq_h, position_embeddings=pe)
            for hk in hks: hk.remove()

            H_attn /= n_tot; H_o /= n_tot; H_mlp /= n_tot; H_down /= n_tot

            lm = {
                "in_norm":    add_blob(layer.input_layernorm.weight.detach().numpy().astype(np.float32)),
                "post_norm":  add_blob(layer.post_attention_layernorm.weight.detach().numpy().astype(np.float32)),
                "s_attn_in":  add_blob(sgn_attn.astype(np.float16)),
                "s_o_in":     add_blob(sgn_o.astype(np.float16)),
                "s_mlp_in":   add_blob(sgn_mlp.astype(np.float16)),
                "s_down_out": add_blob(sgn_dn.astype(np.float16)),
            }
            if has_qk_norm:
                lm["q_norm"] = add_blob(layer.self_attn.q_norm.weight.detach().numpy().astype(np.float32))
                lm["k_norm"] = add_blob(layer.self_attn.k_norm.weight.detach().numpy().astype(np.float32))
            if has_qkv_bias:
                lm["bq"] = add_blob(layer.self_attn.q_proj.bias.detach().numpy().astype(np.float32))
                lm["bk"] = add_blob(layer.self_attn.k_proj.bias.detach().numpy().astype(np.float32))
                lm["bv"] = add_blob(layer.self_attn.v_proj.bias.detach().numpy().astype(np.float32))

            # Calibrated Weighted TEAL ch_imp
            wdown_w = layer.mlp.down_proj.weight.detach().numpy().astype(np.float32)
            ch_imp = (up_sum / n_tot) * np.linalg.norm(wdown_w, axis=0)
            layer_rms = max(float(np.sqrt(np.mean((gate_sq_sum / n_tot) * (ch_imp ** 2)))), 1e-8)
            lm["ch_imp"] = add_blob((ch_imp / layer_rms).astype(np.float16))

            # 2) Quantize Q, K, V, O via GPU Column-Axis U-LDLQ
            for nm, mod, sgn_v, H_v in [
                ("wq", layer.self_attn.q_proj, sgn_attn, H_attn),
                ("wk", layer.self_attn.k_proj, sgn_attn, H_attn),
                ("wv", layer.self_attn.v_proj, sgn_attn, H_attn),
                ("wo", layer.self_attn.o_proj, sgn_o,    H_o),
            ]:
                W = mod.weight.detach().numpy().astype(np.float32)
                pk, sc, W_hat, rmse = quant_col_ldlq(W, sgn_v, H_v, attn_kb, args.block_b, args.qbin, td)
                mod.weight.data.copy_(torch.from_numpy(W_hat))
                lm[f"{nm}_w"] = add_blob(pk); lm[f"{nm}_s"] = add_blob(sc)
                attn_mses.append(rmse)

            # 3) Quantize Gate, Up via GPU Column-Axis U-LDLQ
            for nm, mod in [("wgate", layer.mlp.gate_proj), ("wup", layer.mlp.up_proj)]:
                W = mod.weight.detach().numpy().astype(np.float32)
                pk, sc, W_hat, rmse = quant_col_ldlq(W, sgn_mlp, H_mlp, mlp_kb, args.block_b, args.qbin, td)
                mod.weight.data.copy_(torch.from_numpy(W_hat))
                lm[f"{nm}_w"] = add_blob(pk); lm[f"{nm}_s"] = add_blob(sc)
                mlp_mses.append(rmse)

            # 4) Quantize Neuron-Contiguous W_down^T via GPU Row-Axis U-LDLQ
            pk, sc, Wd_hat, d_rmse = quant_down_row_ldlq(wdown_w, sgn_dn, H_down, mlp_kb, args.block_r, args.qbin, td)
            layer.mlp.down_proj.weight.data.copy_(torch.from_numpy(Wd_hat))
            lm["wdownT_w"] = add_blob(pk); lm["wdownT_s"] = add_blob(sc)
            down_mses.append(d_rmse)

            # 5) Propagate quantized layer output into Layer l+1!
            with torch.no_grad():
                for i in range(len(hiddens)):
                    out_l = layer(hiddens[i], position_embeddings=pos_embs[i])
                    hiddens[i] = out_l[0] if isinstance(out_l, tuple) else out_l

            layer_metas.append(lm)
            if l == 0 or (l + 1) % 7 == 0 or l == nL - 1:
                print(f"  L{l:02d}/{nL-1} ({time.time()-tl:4.1f}s) | H-RelMSE: Attn={np.mean(attn_mses):.2f}% GateUp={np.mean(mlp_mses):.2f}% DownT={np.mean(down_mses):.2f}%")

    print("\nEvaluating end-to-end U-LDLQ QTIP PyTorch model on held-out eval text ...")
    with torch.no_grad():
        q_logits = model(eval_ids).logits[:, :-1, :]
        q_ppl = math.exp(F.cross_entropy(q_logits.reshape(-1, V), eval_ids[:, 1:].reshape(-1)).item())
        cos_fp = F.cosine_similarity(fp_logits[0, -1].unsqueeze(0), q_logits[0, -1].unsqueeze(0)).item()
        t1_match = (q_logits.argmax(dim=-1) == fp_logits.argmax(dim=-1)).float().mean().item() * 100.0
    print(f"  QTIP U-LDLQ Dense (tau=0.00): PPL = {q_ppl:.3f} (FP32={fp_ppl:.3f}) | Last-tok cos = {cos_fp:.4f} | Top-1 vs FP32 = {t1_match:.1f}%")

    # Save reference parity file for M1.3 Metal verification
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
        "attn_kbits": attn_kb, "mlp_kbits": mlp_kb, "qtip_L": 12,
        "global": global_meta, "layers": layer_metas,
    }
    h_bytes = json.dumps(header).encode("utf-8")
    prefix = struct.pack("<4sIII", b"FQTS", 1, len(h_bytes), 0)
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
