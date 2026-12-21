import argparse
import copy
import math
import os
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

device = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(42)
random.seed(42)

def load_stdlib_split(max_train_chars=900_000, eval_chars=140_000):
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
        if ct < 350_000:
            tr.append(txt); ct += len(txt)
        elif et < eval_chars:
            ev.append(txt); et += len(txt)
        elif ct < max_train_chars:
            tr.append(txt); ct += len(txt)
        else:
            break
    return "\n\n".join(tr), "\n\n".join(ev)

def load_wikitext2(tokenizer):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    tr = "\n".join(x for x in ds["train"]["text"] if x.strip())[:1_200_000]
    va = "\n".join(x for x in ds["validation"]["text"] if x.strip())
    return (
        torch.tensor(tokenizer.encode(tr, add_special_tokens=False), dtype=torch.long),
        torch.tensor(tokenizer.encode(va, add_special_tokens=False), dtype=torch.long),
    )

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

def quant_table_g32_int8(W):
    V, d = W.shape
    wg = W.float().view(V, d // 32, 32)
    sc = (wg.abs().amax(-1, keepdim=True).clamp(min=1e-6) / 127.0).clamp(min=1e-4).to(torch.float16).float()
    q = torch.clamp(torch.round(wg / sc), -128.0, 127.0)
    return (q * sc).view(V, d).to(W.dtype)

@torch.no_grad()
def init_smooth_kronecker(W_orig, X_clean, X_tilde, T, K, smooth_alpha=0.5):
    out_f, in_f = W_orig.shape
    n_tr, n_tc = out_f // T, in_f // T
    N = X_tilde.shape[0]
    W_f, Xc, Xt = W_orig.float(), X_clean.float(), X_tilde.float()

    # 1. Sequential error-compensated target W* solving min || Xt @ W*^T - Xc @ W^T ||_F^2
    H_full = (Xt.t() @ Xt) / float(N)
    H_full.diagonal().add_(1e-2 * H_full.diagonal().mean().clamp(min=1e-6))
    cross = (Xc.t() @ Xt) / float(N)
    W_star = W_f @ torch.linalg.solve(H_full, cross.t()).t()

    # 2. Dual-sided SmoothQuant scaling (flattens input activation + weight-row outliers)
    x_rms = Xt.pow(2).mean(0).sqrt().clamp(min=1e-4)
    w_col_rms = W_star.pow(2).mean(0).sqrt().clamp(min=1e-4)
    alpha_in = (w_col_rms.pow(smooth_alpha) / x_rms.pow(smooth_alpha)).clamp(1e-3, 1e3)
    X_s = Xt * alpha_in.unsqueeze(0)
    W_col = W_star / alpha_in.unsqueeze(0)
    alpha_out = W_col.pow(2).mean(1).sqrt().clamp(min=1e-4)
    W_norm = W_col / alpha_out.unsqueeze(1)

    # 3. Local per-tile Hessians H_c & whitened SVD + 2-step Kronecker-ALS
    Xs_t = X_s.view(N, n_tc, T)
    H_c = torch.einsum("nci,ncj->cij", Xs_t, Xs_t) / float(N)
    H_c = H_c + (1e-3 * H_c.diagonal(dim1=-2, dim2=-1).mean().clamp(min=1e-6)) * torch.eye(T).unsqueeze(0)
    Wt = W_norm.view(n_tr, T, n_tc, T).permute(0, 2, 1, 3).contiguous()

    H_bar = H_c.mean(0)
    ev, V = torch.linalg.eigh(H_bar)
    ev = ev.clamp(min=1e-6)
    S = V @ torch.diag(ev.sqrt()) @ V.t()
    S_inv = V @ torch.diag(ev.rsqrt()) @ V.t()
    Wt_w = torch.einsum("rcij,jk->rcik", Wt, S).reshape(-1, T * T)
    _, ev_w = torch.linalg.eigh(Wt_w.t() @ Wt_w)
    B = torch.einsum("kij,jl->kil", ev_w[:, -K:].t().view(K, T, T), S_inv)

    eye_K, eye_KT = torch.eye(K), torch.eye(K * T)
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

    s = solve_s(B)
    for _ in range(2):
        B = solve_B(s)
        Bf = B.reshape(K, T * T)
        B = (Bf / Bf.norm(dim=-1, keepdim=True).clamp(min=1e-6) * math.sqrt(T)).view(K, T, T)
        s = solve_s(B)

    gen = torch.Generator().manual_seed(42)
    Q, _ = torch.linalg.qr(torch.randn(K, K, generator=gen))
    B = torch.einsum("mk,kij->mij", Q, B)
    s = solve_s(B)
    rms = s.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-6)
    mx = s.abs().amax(-1, keepdim=True).clamp(min=1e-6)
    sc = (torch.minimum(mx, 2.7 * rms) / 7.0).clamp(min=1e-4)
    return B.reshape(K, T * T), s, sc.log(), alpha_in, alpha_out

class Flash3bTileLinear(nn.Module):
    def __init__(self, W_orig, bias_orig, X_clean, X_tilde, T, K):
        super().__init__()
        self.out_f, self.in_f, self.T, self.K = W_orig.shape[0], W_orig.shape[1], T, K
        self.n_tr, self.n_tc = self.out_f // T, self.in_f // T
        B, s, lsc, a_in, a_out = init_smooth_kronecker(W_orig, X_clean, X_tilde, T, K)
        self.B = nn.Parameter(B)
        self.seeds = nn.Parameter(s)
        self.log_scale = nn.Parameter(lsc)
        self.alpha_in = nn.Parameter(a_in)
        self.alpha_out = nn.Parameter(a_out)
        self.bias = nn.Parameter(bias_orig.detach().float().clone()) if bias_orig is not None else None

    def forward(self, x):
        eval_mode = not self.training
        sc = self.log_scale.float().clamp(-9.2, 4.0).exp()
        if eval_mode:
            sc = sc.to(torch.float16).float()
        sf = self.seeds.float()
        sq = torch.clamp(torch.round(sf / sc), -8.0, 7.0) * sc
        s_eff = sq if eval_mode else (sf + (sq - sf).detach())
        B_eff = self.B.float().to(torch.float16).float() if eval_mode else self.B.float()
        W = (s_eff.reshape(-1, self.K) @ B_eff).view(self.n_tr, self.n_tc, self.T, self.T).permute(0, 2, 1, 3).contiguous().view(self.out_f, self.in_f)
        a_in = self.alpha_in.float().to(torch.float16).float() if eval_mode else self.alpha_in.float()
        a_out = self.alpha_out.float().to(torch.float16).float() if eval_mode else self.alpha_out.float()
        y = F.linear(x * a_in.to(x.dtype), W.to(x.dtype)) * a_out.to(x.dtype)
        if self.bias is not None:
            y = y + self.bias.to(x.dtype)
        return y

def run_block_fwd(blk, h_in, pos_emb):
    x1 = blk.input_layernorm(h_in)
    attn_out = blk.self_attn(hidden_states=x1, position_embeddings=pos_emb, attention_mask=None)[0]
    h_mid = h_in + attn_out
    x2 = blk.post_attention_layernorm(h_mid)
    return h_mid + blk.mlp(x2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--tile", type=int, default=16)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--calib_seqs", type=int, default=128)
    ap.add_argument("--calib_len", type=int, default=256)
    ap.add_argument("--block_steps", type=int, default=120)
    ap.add_argument("--block_bs", type=int, default=16)
    ap.add_argument("--polish_steps", type=int, default=250)
    ap.add_argument("--save_ckpt", default="")
    args = ap.parse_args()

    T, K = args.tile, args.k
    bpw = (K // 2 + 2) * 8.0 / (T * T)
    ram1t = (K // 2 + 2) / (T * T) * 1000.0
    print(f"Device: {device.upper()} | Teacher: {args.teacher} | Flash3b {T}x{T} K={K} ({bpw:.3f} b/w -> {ram1t:.1f} GB/1T)", flush=True)

    tok = AutoTokenizer.from_pretrained(args.teacher)
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.float32)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    std_tr_txt, std_ev_txt = load_stdlib_split()
    std_tr_ids = torch.tensor(tok.encode(std_tr_txt, add_special_tokens=False), dtype=torch.long)
    std_ev_ids = torch.tensor(tok.encode(std_ev_txt, add_special_tokens=False), dtype=torch.long)
    wt_tr_ids, wt_ev_ids = load_wikitext2(tok)
    std_batches = make_batches(std_ev_ids, 20, 192)
    wt_batches = make_batches(wt_ev_ids, 20, 192)

    # Evaluate FP32 teacher & INT8 embedding baseline
    teacher.to(device)
    t_std, t_wt = eval_ppl(teacher, std_batches), eval_ppl(teacher, wt_batches)
    print(f"Teacher FP32 baseline        | Stdlib: {t_std:7.2f} | WT2: {t_wt:7.2f}", flush=True)
    teacher.cpu()

    student = copy.deepcopy(teacher)
    student.model.embed_tokens.weight.data.copy_(quant_table_g32_int8(student.model.embed_tokens.weight.data))
    if not getattr(student.config, "tie_word_embeddings", True):
        student.lm_head.weight.data.copy_(quant_table_g32_int8(student.lm_head.weight.data))
    student.to(device)
    e8_std, e8_wt = eval_ppl(student, std_batches), eval_ppl(student, wt_batches)
    print(f"Teacher + Group-32 INT8 emb  | Stdlib: {e8_std:7.2f} | WT2: {e8_wt:7.2f}", flush=True)
    student.cpu()

    # Build 50/50 mixed calibration set (32,768 tokens)
    half = args.calib_seqs // 2
    cal_rows = [wt_tr_ids[i * args.calib_len : (i + 1) * args.calib_len] for i in range(half)]
    cal_rows += [std_tr_ids[i * args.calib_len : (i + 1) * args.calib_len] for i in range(args.calib_seqs - half)]
    calib_ids = torch.stack(cal_rows, dim=0)

    # Stage 1: Sequential Layer-by-Layer Dual-Smooth Kronecker Init + Block-Wise Adam
    t0 = time.time()
    pos_ids_1 = torch.arange(args.calib_len).unsqueeze(0)
    with torch.no_grad():
        h_clean = teacher.model.embed_tokens(calib_ids).to(torch.float16)
        h_quant = student.model.embed_tokens(calib_ids).to(torch.float16)
        cos1, sin1 = teacher.model.rotary_emb(h_clean[:1].float(), pos_ids_1)
    pos_emb_cpu = (cos1, sin1)
    pos_emb_dev = (cos1.to(device), sin1.to(device))

    n_init_seqs = min(16, args.calib_seqs)  # 4,096 tokens for fast exact Kronecker-Hessian init
    n_layers = len(student.model.layers)
    print(f"\n--- Stage 1: Sequential Block-Wise Reconstruction ({n_layers}L x {args.block_steps} steps, {args.calib_seqs*args.calib_len:,} cal tok) ---", flush=True)

    for l in range(n_layers):
        tl0 = time.time()
        tb = teacher.model.layers[l]
        sb = student.model.layers[l]

        # 1a. Compute clean teacher targets Y_clean for all 128 sequences on MPS
        tb.to(device)
        y_chunks = []
        with torch.no_grad():
            for i in range(0, args.calib_seqs, args.block_bs):
                hc_b = h_clean[i : i + args.block_bs].to(device=device, dtype=torch.float32)
                y_chunks.append(run_block_fwd(tb, hc_b, pos_emb_dev).to(device="cpu", dtype=torch.float16))
        y_clean = torch.cat(y_chunks, dim=0)
        tb.cpu()

        # 1b. Dual-Smooth Kronecker-Hessian initialization on first 16 sequences (4,096 tok)
        with torch.no_grad():
            hc_i = h_clean[:n_init_seqs].float()
            hq_i = h_quant[:n_init_seqs].float()
            x1_c, x1_q = tb.input_layernorm(hc_i), sb.input_layernorm(hq_i)
            X1c, X1q = x1_c.reshape(-1, x1_c.shape[-1]), x1_q.reshape(-1, x1_q.shape[-1])
            for pn in ("q_proj", "k_proj", "v_proj"):
                tm = getattr(tb.self_attn, pn)
                setattr(sb.self_attn, pn, Flash3bTileLinear(tm.weight.data, tm.bias, X1c, X1q, T, K))

            o_in_c, o_in_q = [], []
            hk1 = tb.self_attn.o_proj.register_forward_pre_hook(lambda _m, inp: o_in_c.append(inp[0].detach()))
            hk2 = sb.self_attn.o_proj.register_forward_pre_hook(lambda _m, inp: o_in_q.append(inp[0].detach()))
            attn_c = tb.self_attn(hidden_states=x1_c, position_embeddings=pos_emb_cpu, attention_mask=None)[0]
            _ = sb.self_attn(hidden_states=x1_q, position_embeddings=pos_emb_cpu, attention_mask=None)
            hk1.remove(); hk2.remove()
            sb.self_attn.o_proj = Flash3bTileLinear(
                tb.self_attn.o_proj.weight.data, tb.self_attn.o_proj.bias,
                o_in_c[0].reshape(-1, o_in_c[0].shape[-1]), o_in_q[0].reshape(-1, o_in_q[0].shape[-1]), T, K
            )
            attn_q = sb.self_attn(hidden_states=x1_q, position_embeddings=pos_emb_cpu, attention_mask=None)[0]
            hm_c, hm_q = hc_i + attn_c, hq_i + attn_q

            x2_c, x2_q = tb.post_attention_layernorm(hm_c), sb.post_attention_layernorm(hm_q)
            X2c, X2q = x2_c.reshape(-1, x2_c.shape[-1]), x2_q.reshape(-1, x2_q.shape[-1])
            for pn in ("gate_proj", "up_proj"):
                tm = getattr(tb.mlp, pn)
                setattr(sb.mlp, pn, Flash3bTileLinear(tm.weight.data, tm.bias, X2c, X2q, T, K))

            ff_c = tb.mlp.act_fn(tb.mlp.gate_proj(x2_c)) * tb.mlp.up_proj(x2_c)
            ff_q = sb.mlp.act_fn(sb.mlp.gate_proj(x2_q)) * sb.mlp.up_proj(x2_q)
            sb.mlp.down_proj = Flash3bTileLinear(
                tb.mlp.down_proj.weight.data, tb.mlp.down_proj.bias,
                ff_c.reshape(-1, ff_c.shape[-1]), ff_q.reshape(-1, ff_q.shape[-1]), T, K
            )

        # 1c. Block-Wise Adam on MPS (optimizes B, INT4-STE seeds, scales, alpha_in/out, & RMSNorms)
        sb.to(device)
        sb.eval()
        with torch.no_grad():
            hq0 = h_quant[:args.block_bs].to(device=device, dtype=torch.float32)
            yc0 = y_clean[:args.block_bs].to(device=device, dtype=torch.float32)
            hc0 = h_clean[:args.block_bs].to(device=device, dtype=torch.float32)
            denom0 = (yc0 - hc0).pow(2).mean().clamp(min=1e-6)
            mse_init = (run_block_fwd(sb, hq0, pos_emb_dev) - yc0).pow(2).mean().item() / denom0.item() * 100.0

        fast_p, scale_p = [], []
        for name, p in sb.named_parameters():
            p.requires_grad_(True)
            if name.endswith(".B") or name.endswith(".seeds"):
                fast_p.append(p)
            else:
                scale_p.append(p)

        opt = torch.optim.Adam([
            {"params": fast_p, "lr": 1.2e-2},
            {"params": scale_p, "lr": 4e-3},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.block_steps, eta_min=5e-4)
        sb.train()
        for step in range(args.block_steps):
            idx = torch.randint(0, args.calib_seqs, (args.block_bs,))
            hq_b = h_quant[idx].to(device=device, dtype=torch.float32)
            yc_b = y_clean[idx].to(device=device, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            pred = run_block_fwd(sb, hq_b, pos_emb_dev)
            loss = F.mse_loss(pred, yc_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sb.parameters(), 1.0)
            opt.step()
            sched.step()

        # 1d. Propagate true FP16/INT4 quantized activations to layer l+1
        sb.eval()
        hq_next = []
        with torch.no_grad():
            for i in range(0, args.calib_seqs, args.block_bs):
                hq_b = h_quant[i : i + args.block_bs].to(device=device, dtype=torch.float32)
                hq_next.append(run_block_fwd(sb, hq_b, pos_emb_dev).to(device="cpu", dtype=torch.float16))
            mse_opt = (hq_next[0].to(device=device, dtype=torch.float32) - yc0).pow(2).mean().item() / denom0.item() * 100.0
        h_clean = y_clean
        h_quant = torch.cat(hq_next, dim=0)
        sb.cpu()

        if l % 5 == 0 or l == n_layers - 1:
            print(f"  L{l:02d}/{n_layers-1:02d} | RelMSE: {mse_init:6.2f}% -> {mse_opt:5.2f}% | {time.time()-tl0:4.1f}s (tot {time.time()-t0:5.1f}s)", flush=True)

    # Evaluate Pure Block-Wise PTQ PPL (Zero Global Training!)
    student.to(device)
    s1_std, s1_wt = eval_ppl(student, std_batches), eval_ppl(student, wt_batches)
    print(f"\n[Stage 1 Done | {time.time()-t0:.1f}s] Pure Block-Wise PTQ | Stdlib: {s1_std:7.2f} | WT2: {s1_wt:7.2f}", flush=True)

    # Stage 2: Short Global KL-Divergence Polish (NanoQuant Stage 2)
    if args.polish_steps > 0:
        tp0 = time.time()
        amp_dt = torch.bfloat16 if device == "mps" else torch.float32
        teacher.to(device=device, dtype=amp_dt)
        student.model.embed_tokens.weight.requires_grad_(False)
        if not getattr(student.config, "tie_word_embeddings", True):
            student.lm_head.weight.requires_grad_(False)

        fast_p, slow_p = [], []
        for n, p in student.named_parameters():
            if not p.requires_grad:
                continue
            (fast_p if (n.endswith(".B") or n.endswith(".seeds")) else slow_p).append(p)
        opt = torch.optim.AdamW([
            {"params": fast_p, "lr": 1.2e-3, "weight_decay": 0.0},
            {"params": slow_p, "lr": 4e-4, "weight_decay": 0.0},
        ], betas=(0.9, 0.95))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.polish_steps, eta_min=1e-4)

        pools = [wt_tr_ids, std_tr_ids]
        print(f"\n--- Stage 2: Global KL Polish ({args.polish_steps} steps, B=4 x S=256) ---", flush=True)
        student.train()
        for step in range(1, args.polish_steps + 1):
            rows = []
            for _ in range(4):
                pool = pools[random.randrange(2)]
                st = random.randint(0, len(pool) - 257)
                rows.append(pool[st : st + 256])
            bx = torch.stack(rows, dim=0).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.inference_mode():
                tl = teacher(bx, use_cache=False).logits
            with torch.autocast(device_type=device, dtype=amp_dt, enabled=(amp_dt != torch.float32)):
                sl = student(bx, use_cache=False).logits
            V = sl.size(-1)
            kl = F.kl_div(F.log_softmax(sl.float() / 1.5, -1).view(-1, V), F.softmax(tl.float() / 1.5, -1).view(-1, V), reduction="batchmean") * 2.25
            ce = F.cross_entropy(sl[:, :-1].float().reshape(-1, V), bx[:, 1:].reshape(-1))
            (0.85 * kl + 0.15 * ce).backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 50 == 0 or step == args.polish_steps:
                sp, wp = eval_ppl(student, std_batches), eval_ppl(student, wt_batches)
                student.train()
                print(f"  polish {step:3d}/{args.polish_steps} | Stdlib: {sp:7.2f} | WT2: {wp:7.2f} | {time.time()-tp0:5.1f}s", flush=True)

    # Sample Generation Check
    student.eval()
    print("\n--- Live Sample Generation (Exact FP16 B/Scales + INT4 Seeds + INT8 Emb) ---")
    for tag, prompt in [("CODE", "def parse_config(path, defaults=None):\n    "),
                        ("ENG ", "The theory of general relativity describes gravity as")]:
        ids = tok.encode(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            for _ in range(45):
                logits = student(ids, use_cache=False).logits[:, -1, :] / 0.7
                v, ix = torch.topk(logits, 30)
                nxt = ix.gather(-1, torch.multinomial(F.softmax(v, -1), 1))
                ids = torch.cat([ids, nxt], dim=1)
        print(f"[{tag}]: {tok.decode(ids[0]).replace(chr(10), ' ')}")

    if args.save_ckpt:
        torch.save({"tile": T, "k": K, "teacher": args.teacher, "state_dict": {k: v.cpu() for k, v in student.state_dict().items()}}, args.save_ckpt)
        print(f"Saved -> {args.save_ckpt}")

if __name__ == "__main__":
    main()
