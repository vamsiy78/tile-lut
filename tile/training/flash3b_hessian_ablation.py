import argparse
import copy
import math
import os
import random
import time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

device = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(42)

def load_stdlib_split(max_train_chars=600_000, eval_chars=120_000):
    stdlib_dir = os.path.dirname(os.__file__)
    paths = []
    for root, _, files in os.walk(stdlib_dir):
        for fn in sorted(files):
            if fn.endswith(".py"):
                paths.append(os.path.join(root, fn))
    random.Random(42).shuffle(paths)
    tr, ev, ct, et = [], [], 0, 0
    for p in paths:
        try:
            txt = open(p, "r", encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        if len(txt) < 400:
            continue
        if ct < 250_000:
            tr.append(txt); ct += len(txt)
        elif et < eval_chars:
            ev.append(txt); et += len(txt)
        elif ct < max_train_chars:
            tr.append(txt); ct += len(txt)
        else:
            break
    return "\n\n".join(tr), "\n\n".join(ev)

def load_wikitext2(tokenizer):
    try:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
        tr = "\n".join(x for x in ds["train"]["text"] if x.strip())[:600_000]
        va = "\n".join(x for x in ds["validation"]["text"] if x.strip())
        tr_ids = torch.tensor(tokenizer.encode(tr, add_special_tokens=False), dtype=torch.long)
        va_ids = torch.tensor(tokenizer.encode(va, add_special_tokens=False), dtype=torch.long)
        return tr_ids, va_ids
    except Exception as e:
        print(f"WikiText-2 unavailable ({e}); running Stdlib only.", flush=True)
        return None, None

def make_batches(ids, n_seqs, seq_len):
    return [ids[i * seq_len : (i + 1) * seq_len].unsqueeze(0) for i in range(n_seqs)]

@torch.no_grad()
def eval_ppl(model, batches):
    model.eval()
    tot = 0.0
    for bx in batches:
        bx = bx.to(device)
        out = model(bx, use_cache=False).logits
        loss = F.cross_entropy(out[:, :-1].float().reshape(-1, out.size(-1)), bx[:, 1:].reshape(-1))
        tot += loss.item()
    return math.exp(min(tot / len(batches), 20.0))

def quant_seeds_int4(s, clip_sigma=2.7):
    rms = s.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-6)
    mx = s.abs().amax(-1, keepdim=True).clamp(min=1e-6)
    sc = (torch.minimum(mx, clip_sigma * rms) / 7.0).clamp(min=1e-4).to(torch.float16).float()
    return torch.clamp(torch.round(s / sc), -8.0, 7.0) * sc

def quant_table_g32_int4(W):
    V, d = W.shape
    wg = W.float().view(V, d // 32, 32)
    sc = (wg.abs().amax(-1, keepdim=True).clamp(min=1e-6) / 7.0).clamp(min=1e-4).to(torch.float16).float()
    q = torch.clamp(torch.round(wg / sc), -8.0, 7.0)
    return (q * sc).view(V, d).to(W.dtype)

@torch.no_grad()
def fit_unweighted_svd(W, T, K):
    out_f, in_f = W.shape
    n_tr, n_tc = out_f // T, in_f // T
    Wt = W.float().view(n_tr, T, n_tc, T).permute(0, 2, 1, 3).contiguous().reshape(-1, T * T)
    _, evecs = torch.linalg.eigh(Wt.t() @ Wt)
    gen = torch.Generator().manual_seed(42)
    Q, _ = torch.linalg.qr(torch.randn(K, K, generator=gen))
    B = (Q.t() @ evecs[:, -K:].t().contiguous()) * math.sqrt(T)
    s = quant_seeds_int4(Wt @ B.t() / float(T))
    B16 = B.to(torch.float16).float()
    return (s @ B16).view(n_tr, n_tc, T, T).permute(0, 2, 1, 3).contiguous().view(out_f, in_f)

@torch.no_grad()
def fit_kronecker_hessian(W_orig, X_clean, X_tilde, T, K, n_fp_iters=2, n_q_iters=3):
    """Exact SVD-LLM sequential error compensation + Kronecker-Hessian ALS + INT4-aware basis refit."""
    out_f, in_f = W_orig.shape
    n_tr, n_tc = out_f // T, in_f // T
    N = X_tilde.shape[0]
    W_f = W_orig.float()
    Xc = X_clean.float()
    Xt = X_tilde.float()

    # 1. Sequential error-compensated dense target: min || Xt @ W*^T - Xc @ W^T ||_F^2
    H_full = (Xt.t() @ Xt) / float(N)
    damp_f = 1e-2 * H_full.diagonal().mean().clamp(min=1e-6)
    H_full.diagonal().add_(damp_f)
    # C = (Y^T Xt) / N = W_f @ (Xc^T Xt / N)
    cross = (Xc.t() @ Xt) / float(N)
    W_star = torch.linalg.solve(H_full, cross.t()).t()  # (in_f, in_f) map
    W_star = W_f @ W_star                               # (out_f, in_f)

    # 2. Per-input-tile local Hessians H_c: (n_tc, T, T)
    Xt_t = Xt.view(N, n_tc, T)
    H_c = torch.einsum("nci,ncj->cij", Xt_t, Xt_t) / float(N)
    damp_c = 1e-3 * H_c.diagonal(dim1=-2, dim2=-1).mean().clamp(min=1e-6)
    H_c = H_c + damp_c * torch.eye(T).unsqueeze(0)

    Wt = W_star.view(n_tr, T, n_tc, T).permute(0, 2, 1, 3).contiguous()

    # 3. Pooled-Hessian whitened SVD initialization
    H_bar = H_c.mean(dim=0)
    ev, V = torch.linalg.eigh(H_bar)
    ev = ev.clamp(min=1e-6)
    S = V @ torch.diag(ev.sqrt()) @ V.t()
    S_inv = V @ torch.diag(ev.rsqrt()) @ V.t()
    Wt_w = torch.einsum("rcij,jk->rcik", Wt, S).reshape(-1, T * T)
    _, ev_w = torch.linalg.eigh(Wt_w.t() @ Wt_w)
    B = torch.einsum("kij,jl->kil", ev_w[:, -K:].t().view(K, T, T), S_inv)

    eye_K = torch.eye(K)
    eye_KT = torch.eye(K * T)

    def solve_s(B_in):
        BH = torch.einsum("kij,cjl->ckil", B_in, H_c)
        G = torch.einsum("ckil,mil->ckm", BH, B_in)
        G = G + (1e-5 * G.diagonal(dim1=-2, dim2=-1).mean().clamp(min=1e-6)) * eye_K
        rhs = torch.einsum("rcij,ckij->rck", Wt, BH)
        return torch.linalg.solve(G.unsqueeze(0), rhs.unsqueeze(-1)).squeeze(-1)

    def solve_B(s_in):
        SS = torch.einsum("rck,rcm->ckm", s_in, s_in)
        M = torch.einsum("ckm,cjl->kjml", SS, H_c).reshape(K * T, K * T)
        M = M + (1e-5 * M.diagonal().mean().clamp(min=1e-6)) * eye_KT
        SW = torch.einsum("rck,rcij->ckij", s_in, Wt)
        RHS = torch.einsum("ckij,cjl->kli", SW, H_c).reshape(K * T, T)
        return torch.linalg.solve(M, RHS).view(K, T, T).permute(0, 2, 1).contiguous()

    # 4. FP ALS + random orthogonal rotation to flatten seed outliers
    s = solve_s(B)
    for _ in range(n_fp_iters):
        B = solve_B(s)
        Bf = B.reshape(K, T * T)
        B = (Bf / Bf.norm(dim=-1, keepdim=True).clamp(min=1e-6) * math.sqrt(T)).view(K, T, T)
        s = solve_s(B)

    gen = torch.Generator().manual_seed(42)
    Q, _ = torch.linalg.qr(torch.randn(K, K, generator=gen))
    B = torch.einsum("mk,kij->mij", Q, B)

    # 5. INT4-aware ALS polish (B stays FP16; seeds are exact clipped INT4)
    s_q = quant_seeds_int4(solve_s(B))
    for _ in range(n_q_iters):
        B = solve_B(s_q)
        s_q = quant_seeds_int4(solve_s(B))
    B16 = solve_B(s_q).to(torch.float16).float()
    return torch.einsum("rck,kij->rcij", s_q, B16).permute(0, 2, 1, 3).contiguous().view(out_f, in_f)

@torch.no_grad()
def compress_model(base_model, calib_ids, T, K, method="kronecker", quant_emb=False):
    m = copy.deepcopy(base_model).cpu()
    t0 = time.time()
    if quant_emb:
        q_wte = quant_table_g32_int4(m.model.embed_tokens.weight.data)
        m.model.embed_tokens.weight.data.copy_(q_wte)
        if not getattr(m.config, "tie_word_embeddings", True):
            m.lm_head.weight.data.copy_(quant_table_g32_int4(m.lm_head.weight.data))

    if method == "none":
        return m, time.time() - t0

    if method == "unweighted":
        for blk in m.model.layers:
            for mod in (blk.self_attn.q_proj, blk.self_attn.k_proj, blk.self_attn.v_proj, blk.self_attn.o_proj,
                        blk.mlp.gate_proj, blk.mlp.up_proj, blk.mlp.down_proj):
                mod.weight.data.copy_(fit_unweighted_svd(mod.weight.data, T, K))
        return m, time.time() - t0

    # Sequential layer-by-layer error-compensated Kronecker-Hessian compression
    base_cpu = base_model.cpu()
    B_sz, S_len = calib_ids.shape
    pos_ids = torch.arange(S_len).unsqueeze(0).expand(B_sz, -1)
    h_clean = base_cpu.model.embed_tokens(calib_ids).float()
    h_quant = m.model.embed_tokens(calib_ids).float()
    pos_emb = base_cpu.model.rotary_emb(h_clean, pos_ids)

    for l in range(len(m.model.layers)):
        tb = base_cpu.model.layers[l]
        sb = m.model.layers[l]

        # Capture clean inputs to attention & MLP projections
        x1_c = tb.input_layernorm(h_clean)
        x1_q = sb.input_layernorm(h_quant)
        X1c, X1q = x1_c.reshape(-1, x1_c.shape[-1]), x1_q.reshape(-1, x1_q.shape[-1])

        for name in ("q_proj", "k_proj", "v_proj"):
            tm = getattr(tb.self_attn, name)
            sm = getattr(sb.self_attn, name)
            sm.weight.data.copy_(fit_kronecker_hessian(tm.weight.data, X1c, X1q, T, K))

        # Capture o_proj input (after real GQA + RoPE!) on clean vs quantized Q/K/V
        o_in_c, o_in_q = [], []
        h1 = tb.self_attn.o_proj.register_forward_pre_hook(lambda _m, inp: o_in_c.append(inp[0].detach()))
        h2 = sb.self_attn.o_proj.register_forward_pre_hook(lambda _m, inp: o_in_q.append(inp[0].detach()))
        attn_c, _ = tb.self_attn(hidden_states=x1_c, position_embeddings=pos_emb, attention_mask=None)
        _ = sb.self_attn(hidden_states=x1_q, position_embeddings=pos_emb, attention_mask=None)
        h1.remove(); h2.remove()

        sb.self_attn.o_proj.weight.data.copy_(
            fit_kronecker_hessian(tb.self_attn.o_proj.weight.data,
                                  o_in_c[0].reshape(-1, o_in_c[0].shape[-1]),
                                  o_in_q[0].reshape(-1, o_in_q[0].shape[-1]), T, K)
        )
        attn_q, _ = sb.self_attn(hidden_states=x1_q, position_embeddings=pos_emb, attention_mask=None)
        h_clean_mid = h_clean + attn_c
        h_quant_mid = h_quant + attn_q

        # MLP gate + up
        x2_c = tb.post_attention_layernorm(h_clean_mid)
        x2_q = sb.post_attention_layernorm(h_quant_mid)
        X2c, X2q = x2_c.reshape(-1, x2_c.shape[-1]), x2_q.reshape(-1, x2_q.shape[-1])
        for name in ("gate_proj", "up_proj"):
            tm = getattr(tb.mlp, name)
            sm = getattr(sb.mlp, name)
            sm.weight.data.copy_(fit_kronecker_hessian(tm.weight.data, X2c, X2q, T, K))

        # MLP down_proj sees actual quantized SwiGLU activations!
        ff_c = F.silu(tb.mlp.gate_proj(x2_c)) * tb.mlp.up_proj(x2_c)
        ff_q = F.silu(sb.mlp.gate_proj(x2_q)) * sb.mlp.up_proj(x2_q)
        sb.mlp.down_proj.weight.data.copy_(
            fit_kronecker_hessian(tb.mlp.down_proj.weight.data,
                                  ff_c.reshape(-1, ff_c.shape[-1]),
                                  ff_q.reshape(-1, ff_q.shape[-1]), T, K)
        )

        h_clean = h_clean_mid + tb.mlp.down_proj(ff_c)
        h_quant = h_quant_mid + sb.mlp.down_proj(ff_q)

    return m, time.time() - t0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--calib_seqs", type=int, default=32)
    ap.add_argument("--calib_len", type=int, default=192)
    args = ap.parse_args()

    print(f"Device: {device.upper()} | Teacher: {args.teacher} | Calib: {args.calib_seqs}x{args.calib_len} ({args.calib_seqs*args.calib_len:,} tok)", flush=True)
    tok = AutoTokenizer.from_pretrained(args.teacher)
    base = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.float32)
    base.eval()

    std_tr, std_ev = load_stdlib_split()
    std_tr_ids = torch.tensor(tok.encode(std_tr, add_special_tokens=False), dtype=torch.long)
    std_ev_ids = torch.tensor(tok.encode(std_ev, add_special_tokens=False), dtype=torch.long)
    wt_tr_ids, wt_ev_ids = load_wikitext2(tok)

    std_batches = make_batches(std_ev_ids, 20, 192)
    wt_batches = make_batches(wt_ev_ids, 20, 192) if wt_ev_ids is not None else None

    # Mixed 50/50 calibration sequences (WikiText-2 + Stdlib)
    cal_rows = []
    half = args.calib_seqs // 2 if wt_tr_ids is not None else 0
    for i in range(half):
        cal_rows.append(wt_tr_ids[i * args.calib_len : (i + 1) * args.calib_len])
    for i in range(args.calib_seqs - half):
        cal_rows.append(std_tr_ids[i * args.calib_len : (i + 1) * args.calib_len])
    calib_ids = torch.stack(cal_rows, dim=0)

    configs = [
        ("Teacher FP32 (baseline)",      0,  0, "none",       False),
        ("Teacher + INT4 wte/lm_head",   0,  0, "none",       True),
        ("F3B-Ultra 32x32 K=32 (Unw)",  32, 32, "unweighted", False),
        ("F3B-Ultra 32x32 K=32 (Kron)", 32, 32, "kronecker",  True),
        ("F3B-Fast  16x16 K=16 (Kron)", 16, 16, "kronecker",  True),
        ("F3B-IQ    16x16 K=32 (Kron)", 16, 32, "kronecker",  True),
    ]

    print("\n" + "=" * 92)
    print(f"{'Configuration':<30} | {'b/w':>6} | {'1T RAM':>7} | {'Stdlib PPL':>10} | {'WT2 PPL':>10} | {'Time':>6}")
    print("-" * 92)
    for label, T, K, method, q_emb in configs:
        m, dt = compress_model(base, calib_ids, T, K, method=method, quant_emb=q_emb)
        m = m.to(device)
        sp = eval_ppl(m, std_batches)
        wp = eval_ppl(m, wt_batches) if wt_batches else float("nan")
        del m
        if device == "mps":
            torch.mps.empty_cache()
        if T > 0:
            bpw = (K // 2 + 2) * 8.0 / (T * T)
            r1t = f"{(K // 2 + 2) / (T * T) * 1000:.1f}GB"
            bpw_s = f"{bpw:.3f}"
        else:
            bpw_s, r1t = ("32.0" if not q_emb else "emb4"), "-"
        wp_s = f"{wp:10.2f}" if not math.isnan(wp) else f"{'N/A':>10}"
        print(f"{label:<30} | {bpw_s:>6} | {r1t:>7} | {sp:10.2f} | {wp_s} | {dt:5.1f}s", flush=True)
    print("=" * 92)

if __name__ == "__main__":
    main()
