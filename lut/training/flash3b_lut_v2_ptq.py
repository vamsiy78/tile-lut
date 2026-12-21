import argparse
import copy
import math
import os
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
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
def eval_ppl(model, batches, dtype=torch.float16):
    model.eval()
    tot = 0.0
    for bx in batches:
        bx = bx.to(device)
        with torch.autocast(device_type=device, dtype=dtype, enabled=(device == "mps")):
            out = model(bx, use_cache=False).logits
        loss = F.cross_entropy(out[:, :-1].float().reshape(-1, out.size(-1)), bx[:, 1:].reshape(-1))
        tot += loss.item()
    return math.exp(min(tot / len(batches), 20.0))

def quant_table_g32_int8(W):
    V, d = W.shape
    wg = W.float().view(V, d // 32, 32)
    sc = (wg.abs().amax(-1, keepdim=True).clamp(min=1e-6) / 127.0).clamp(min=1e-4).to(torch.float16).float()
    return (torch.clamp(torch.round(wg / sc), -128.0, 127.0) * sc).view(V, d).to(W.dtype)

class Flash3bHessianLUTLinear(nn.Module):
    """Exact V×V Hessian K-Means + Beam-8 Residual Vector Quantization (zero-multiply Metal LUT compatible)."""
    def __init__(self, W_orig, bias_orig, x_rms, R_chunks, V_dim=8, n_cb=2, n_ent=256, km_iters=10, beam=8):
        super().__init__()
        out_f, in_f = W_orig.shape
        assert in_f % V_dim == 0
        self.out_f, self.in_f, self.V_dim, self.n_cb, self.n_ent = out_f, in_f, V_dim, n_cb, n_ent
        self.n_chunks = in_f // V_dim
        row_blk = 256  # chunked over rows so even 8960x1536 uses <300 MB peak on MPS

        with torch.no_grad():
            W_f = W_orig.to(device=device, dtype=torch.float32)
            xr = x_rms.to(device=device, dtype=torch.float32).clamp(min=1e-4)
            R = R_chunks.to(device=device, dtype=torch.float32)  # (n_chunks, V, V)

            W_wx = W_f * xr.unsqueeze(0)
            a_out = W_wx.pow(2).mean(1).sqrt().clamp(min=1e-4)
            Wn = (W_wx / a_out.unsqueeze(1)).view(out_f, self.n_chunks, V_dim)
            M = out_f * self.n_chunks

            def assign_hessian(target_3d, C):
                RC = torch.einsum("cij,kj->cki", R, C)
                cRc = (RC * C.unsqueeze(0)).sum(-1)  # (n_chunks, n_ent)
                out_idx = torch.empty((out_f, self.n_chunks), dtype=torch.long, device=device)
                for r0 in range(0, out_f, row_blk):
                    r1 = min(r0 + row_blk, out_f)
                    tR = torch.einsum("rci,cij->rcj", target_3d[r0:r1], R)
                    dots = torch.einsum("rcj,kj->rck", tR, C)
                    out_idx[r0:r1] = (cRc.unsqueeze(0) - 2.0 * dots).argmin(-1)
                return out_idx

            def update_centroids_hessian(target_3d, idx_2d):
                rhs = torch.zeros(n_ent, V_dim, device=device)
                cnt_ck = torch.zeros(self.n_chunks, n_ent, device=device)
                for r0 in range(0, out_f, row_blk):
                    r1 = min(r0 + row_blk, out_f)
                    tR = torch.einsum("rci,cij->rcj", target_3d[r0:r1], R).reshape(-1, V_dim)
                    ib = idx_2d[r0:r1]
                    rhs.index_add_(0, ib.reshape(-1), tR)
                    cnt_ck.scatter_add_(1, ib.t(), torch.ones((self.n_chunks, r1 - r0), device=device))
                A = torch.einsum("ck,cij->kij", cnt_ck, R)
                dead = cnt_ck.sum(0) == 0
                # Solve tiny (256, V, V) on CPU (0.3 ms, immune to MPS linalg fallback!)
                A_cpu = A.cpu() + 1e-3 * torch.eye(V_dim).unsqueeze(0)
                C_new = torch.linalg.solve(A_cpu, rhs.cpu().unsqueeze(-1)).squeeze(-1).to(device)
                if dead.any():
                    flat_t = target_3d.reshape(M, V_dim)
                    C_new[dead] = flat_t[torch.randperm(M, device=device)[:int(dead.sum().item())]]
                return C_new

            res = Wn.clone()
            recon = torch.zeros_like(Wn)
            cbs, codes = [], []
            for _ in range(n_cb):
                C = res.reshape(M, V_dim)[torch.randperm(M, device=device)[:n_ent]].clone()
                for _ in range(km_iters):
                    idx = assign_hessian(res, C)
                    C = update_centroids_hessian(res, idx)
                cbs.append(C); codes.append(idx)
                recon = recon + C[idx]; res = Wn - recon

            # Joint Hessian coordinate descent
            if n_cb > 1:
                for _ in range(4):
                    for cb in range(n_cb):
                        other = recon - cbs[cb][codes[cb]]
                        tgt = Wn - other
                        idx = assign_hessian(tgt, cbs[cb])
                        cbs[cb] = update_centroids_hessian(tgt, idx)
                        codes[cb] = idx
                        recon = other + cbs[cb][idx]

            # Exact Hessian Top-B Beam Search over (cb0, cb1) + final exact Hessian centroid refit
            if n_cb == 2 and beam > 1:
                C0, C1 = cbs[0], cbs[1]
                cRc0 = (torch.einsum("cij,kj->cki", R, C0) * C0.unsqueeze(0)).sum(-1)
                cRc1 = (torch.einsum("cij,kj->cki", R, C1) * C1.unsqueeze(0)).sum(-1)
                best_i0 = codes[0].clone()
                best_i1 = codes[1].clone()
                for r0 in range(0, out_f, row_blk):
                    r1 = min(r0 + row_blk, out_f)
                    wb = Wn[r0:r1]
                    wR = torch.einsum("rci,cij->rcj", wb, R)
                    d0 = cRc0.unsqueeze(0) - 2.0 * torch.einsum("rcj,kj->rck", wR, C0)
                    top_i0 = d0.topk(beam, dim=-1, largest=False).indices
                    b_err = torch.full((r1 - r0, self.n_chunks), float("inf"), device=device)
                    bi0 = best_i0[r0:r1]
                    bi1 = best_i1[r0:r1]
                    for b in range(beam):
                        i0 = top_i0[:, :, b]
                        rem = wb - C0[i0]
                        remR = torch.einsum("rci,cij->rcj", rem, R)
                        rem_norm = (remR * rem).sum(-1)
                        d1 = cRc1.unsqueeze(0) - 2.0 * torch.einsum("rcj,kj->rck", remR, C1)
                        md1, i1 = d1.min(dim=-1)
                        tot = rem_norm + md1
                        better = tot < b_err
                        b_err = torch.where(better, tot, b_err)
                        bi0 = torch.where(better, i0, bi0)
                        bi1 = torch.where(better, i1, bi1)
                    best_i0[r0:r1] = bi0
                    best_i1[r0:r1] = bi1
                codes[0], codes[1] = best_i0, best_i1
                for cb in range(2):
                    other = cbs[1 - cb][codes[1 - cb]]
                    cbs[cb] = update_centroids_hessian(Wn - other, codes[cb])

        self.register_buffer("codes", torch.stack([c.reshape(-1) for c in codes], dim=0).to(torch.uint8).cpu())
        self.codebooks = nn.Parameter(torch.stack(cbs, dim=0).cpu())
        self.inv_x_rms = nn.Parameter((1.0 / xr).cpu())
        self.alpha_out = nn.Parameter(a_out.cpu())
        self.bias = nn.Parameter(bias_orig.detach().float().cpu().clone()) if bias_orig is not None else None

    def forward(self, x):
        eval_mode = not self.training
        C = self.codebooks.to(x.dtype) if not eval_mode else self.codebooks.to(torch.float16).to(x.dtype)
        ix = self.inv_x_rms.to(x.dtype) if not eval_mode else self.inv_x_rms.to(torch.float16).to(x.dtype)
        ao = self.alpha_out.to(x.dtype) if not eval_mode else self.alpha_out.to(torch.float16).to(x.dtype)
        W = C[0][self.codes[0].long()]
        for cb in range(1, self.n_cb):
            W = W + C[cb][self.codes[cb].long()]
        W = W.view(self.out_f, self.in_f)
        y = F.linear(x * ix, W) * ao
        if self.bias is not None:
            y = y + self.bias.to(x.dtype)
        return y

def run_block_fwd(blk, h_in, pos_emb):
    x1 = blk.input_layernorm(h_in)
    attn_out = blk.self_attn(hidden_states=x1, position_embeddings=pos_emb, attention_mask=None)[0]
    h_mid = h_in + attn_out
    x2 = blk.post_attention_layernorm(h_mid)
    return h_mid + blk.mlp(x2)

def compute_chunk_hessian(X_acc_list, V_dim):
    """Given list of FP32/FP16 activations (seq, dim), return (x_rms, R_chunks) on MPS."""
    dim = X_acc_list[0].shape[-1]
    n_chunks = dim // V_dim
    sq = torch.zeros(dim, device=device)
    n_tok = 0
    for xb in X_acc_list:
        xf = xb.to(device=device, dtype=torch.float32).reshape(-1, dim)
        sq += xf.pow(2).sum(0)
        n_tok += xf.shape[0]
    x_rms = (sq / float(n_tok)).sqrt().clamp(min=1e-4)
    R = torch.zeros(n_chunks, V_dim, V_dim, device=device)
    for xb in X_acc_list:
        xn = (xb.to(device=device, dtype=torch.float32).reshape(-1, dim) / x_rms.unsqueeze(0)).view(-1, n_chunks, V_dim)
        R += torch.einsum("nci,ncj->cij", xn, xn)
    R = R / float(n_tok) + 1e-2 * torch.eye(V_dim, device=device).unsqueeze(0)
    return x_rms, R

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--v_dim", type=int, default=8)
    ap.add_argument("--n_cb", type=int, default=2)
    ap.add_argument("--calib_seqs", type=int, default=64)
    ap.add_argument("--calib_len", type=int, default=256)
    ap.add_argument("--block_steps", type=int, default=25)
    ap.add_argument("--polish_steps", type=int, default=150)
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--save_ckpt", default="flash3b_qwen15b_lut2b.pt")
    args = ap.parse_args()

    bpw = (args.n_cb * 8.0) / args.v_dim
    print(f"Device: {device.upper()} | Teacher: {args.teacher} | Flash3b-LUT V={args.v_dim} {args.n_cb}x256 ({bpw:.2f} b/w) | Exact Hessian + Beam-{args.beam}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.teacher)
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.float16)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    std_tr_txt, std_ev_txt = load_stdlib_split()
    std_tr_ids = torch.tensor(tok.encode(std_tr_txt, add_special_tokens=False), dtype=torch.long)
    std_ev_ids = torch.tensor(tok.encode(std_ev_txt, add_special_tokens=False), dtype=torch.long)
    wt_tr_ids, wt_ev_ids = load_wikitext2(tok)
    std_batches = make_batches(std_ev_ids, 20, 192)
    wt_batches = make_batches(wt_ev_ids, 20, 192)

    teacher.to(device)
    t_std, t_wt = eval_ppl(teacher, std_batches), eval_ppl(teacher, wt_batches)
    print(f"Teacher FP16 baseline        | Stdlib: {t_std:7.2f} | WT2: {t_wt:7.2f}", flush=True)
    teacher.cpu()

    student = copy.deepcopy(teacher)
    student.model.embed_tokens.weight.data.copy_(quant_table_g32_int8(student.model.embed_tokens.weight.data))
    if not getattr(student.config, "tie_word_embeddings", True):
        student.lm_head.weight.data.copy_(quant_table_g32_int8(student.lm_head.weight.data))
    student.to(device)
    e8_std, e8_wt = eval_ppl(student, std_batches), eval_ppl(student, wt_batches)
    print(f"Teacher + Group-32 INT8 emb  | Stdlib: {e8_std:7.2f} | WT2: {e8_wt:7.2f}", flush=True)
    student.cpu()

    half = args.calib_seqs // 2
    cal_rows = [wt_tr_ids[i * args.calib_len : (i + 1) * args.calib_len] for i in range(half)]
    cal_rows += [std_tr_ids[i * args.calib_len : (i + 1) * args.calib_len] for i in range(args.calib_seqs - half)]
    calib_ids = torch.stack(cal_rows, dim=0)

    t0 = time.time()
    pos_ids_1 = torch.arange(args.calib_len).unsqueeze(0)
    with torch.no_grad():
        h_clean = teacher.model.embed_tokens(calib_ids).to(torch.float16)
        cos1, sin1 = teacher.model.rotary_emb(h_clean[:1].float(), pos_ids_1)
    pos_emb_dev = (cos1.to(device=device, dtype=torch.float32), sin1.to(device=device, dtype=torch.float32))
    pos_emb_f16 = (cos1.to(device=device, dtype=torch.float16), sin1.to(device=device, dtype=torch.float16))

    n_layers = len(student.model.layers)
    bs = 8
    print(f"\n--- Stage 1: Exact {args.v_dim}x{args.v_dim} Hessian K-Means + Beam-{args.beam} + Guarded Block Adam ({n_layers}L) ---", flush=True)

    for l in range(n_layers):
        tl0 = time.time()
        tb = teacher.model.layers[l].to(device=device, dtype=torch.float16)
        sb = student.model.layers[l]

        x1_list, o_list, x2_list, ff_list, y_chunks = [], [], [], [], []
        o_cap, ff_cap = [], []
        h_o = tb.self_attn.o_proj.register_forward_pre_hook(lambda _m, inp: o_cap.append(inp[0].detach().cpu()))
        h_d = tb.mlp.down_proj.register_forward_pre_hook(lambda _m, inp: ff_cap.append(inp[0].detach().cpu()))
        with torch.no_grad():
            for i in range(0, args.calib_seqs, bs):
                hc = h_clean[i : i + bs].to(device=device, dtype=torch.float16)
                x1 = tb.input_layernorm(hc)
                x1_list.append(x1.cpu())
                attn_out = tb.self_attn(hidden_states=x1, position_embeddings=pos_emb_f16, attention_mask=None)[0]
                o_list.append(o_cap.pop())
                h_mid = hc + attn_out
                x2 = tb.post_attention_layernorm(h_mid)
                x2_list.append(x2.cpu())
                mlp_out = tb.mlp(x2)
                ff_list.append(ff_cap.pop())
                y_chunks.append((h_mid + mlp_out).cpu())
        h_o.remove(); h_d.remove()
        y_clean = torch.cat(y_chunks, dim=0)

        # Compute exact V×V per-chunk correlation matrices on MPS
        x1_rms, R1 = compute_chunk_hessian(x1_list, args.v_dim)
        o_rms,  Ro = compute_chunk_hessian(o_list,  args.v_dim)
        x2_rms, R2 = compute_chunk_hessian(x2_list, args.v_dim)
        ff_rms, Rf = compute_chunk_hessian(ff_list, args.v_dim)
        del x1_list, o_list, x2_list, ff_list

        # Fit Exact Hessian K-Means + Beam-8 for all 7 projections
        for pn in ("q_proj", "k_proj", "v_proj"):
            tm = getattr(tb.self_attn, pn)
            setattr(sb.self_attn, pn, Flash3bHessianLUTLinear(tm.weight.data, tm.bias, x1_rms, R1, args.v_dim, args.n_cb, 256, 10, args.beam))
        sb.self_attn.o_proj = Flash3bHessianLUTLinear(tb.self_attn.o_proj.weight.data, tb.self_attn.o_proj.bias, o_rms, Ro, args.v_dim, args.n_cb, 256, 10, args.beam)
        for pn in ("gate_proj", "up_proj"):
            tm = getattr(tb.mlp, pn)
            setattr(sb.mlp, pn, Flash3bHessianLUTLinear(tm.weight.data, tm.bias, x2_rms, R2, args.v_dim, args.n_cb, 256, 10, args.beam))
        sb.mlp.down_proj = Flash3bHessianLUTLinear(tb.mlp.down_proj.weight.data, tb.mlp.down_proj.bias, ff_rms, Rf, args.v_dim, args.n_cb, 256, 10, args.beam)
        tb.cpu()

        # Guarded low-LR block Adam (reverts if Adam doesn't beat Hessian init!)
        sb.to(device=device, dtype=torch.float32)
        sb.eval()
        with torch.no_grad():
            hc0 = h_clean[:bs].to(device=device, dtype=torch.float32)
            yc0 = y_clean[:bs].to(device=device, dtype=torch.float32)
            denom0 = (yc0 - hc0).pow(2).mean().clamp(min=1e-6)
            mse0 = (run_block_fwd(sb, hc0, pos_emb_dev) - yc0).pow(2).mean().item() / denom0.item() * 100.0

        mse1 = mse0
        if args.block_steps > 0:
            init_state = {k: v.detach().cpu().clone() for k, v in sb.state_dict().items()}
            for p in sb.parameters(): p.requires_grad_(True)
            opt = torch.optim.Adam(sb.parameters(), lr=1e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.block_steps, eta_min=1e-4)
            sb.train()
            for _ in range(args.block_steps):
                idx = torch.randint(0, args.calib_seqs, (bs,))
                hb = h_clean[idx].to(device=device, dtype=torch.float32)
                yb = y_clean[idx].to(device=device, dtype=torch.float32)
                opt.zero_grad(set_to_none=True)
                F.mse_loss(run_block_fwd(sb, hb, pos_emb_dev), yb).backward()
                torch.nn.utils.clip_grad_norm_(sb.parameters(), 1.0)
                opt.step(); sched.step()
            sb.eval()
            with torch.no_grad():
                mse1 = (run_block_fwd(sb, hc0, pos_emb_dev) - yc0).pow(2).mean().item() / denom0.item() * 100.0
            if mse1 > mse0:
                sb.load_state_dict({k: v.to(device) for k, v in init_state.items()})
                mse1 = mse0

        sb.to(device="cpu", dtype=torch.float16)
        h_clean = y_clean
        if device == "mps":
            torch.mps.empty_cache()
        if l % 4 == 0 or l == n_layers - 1:
            print(f"  L{l:02d}/{n_layers-1:02d} | RelMSE: {mse0:5.2f}% -> {mse1:5.2f}% | {time.time()-tl0:4.1f}s (tot {time.time()-t0:5.1f}s)", flush=True)

    student.to(device=device, dtype=torch.float16)
    s1_std, s1_wt = eval_ppl(student, std_batches), eval_ppl(student, wt_batches)
    print(f"\n[Stage 1 Done | {time.time()-t0:5.1f}s] Pure Block-Wise PTQ  | Stdlib: {s1_std:7.2f} | WT2: {s1_wt:7.2f}", flush=True)

    # Stage 2: Checkpointed Global KL Polish (bf16 autocast, FP32 master params for codebooks/scales/norms only = ~1.8M params!)
    if args.polish_steps > 0:
        tp0 = time.time()
        student.to(device=device, dtype=torch.float32)
        student.model.embed_tokens.weight.data = student.model.embed_tokens.weight.data.to(torch.float16)
        student.model.embed_tokens.weight.requires_grad_(False)
        if not getattr(student.config, "tie_word_embeddings", True):
            student.lm_head.weight.data = student.lm_head.weight.data.to(torch.float16)
            student.lm_head.weight.requires_grad_(False)
        student.gradient_checkpointing_enable()
        teacher.to(device=device, dtype=torch.float16)

        params = [p for p in student.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.0, betas=(0.9, 0.95))
        warmup = 15
        def lr_fn(s):
            if s < warmup: return (s + 1) / float(warmup)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.polish_steps - warmup)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

        pools = [wt_tr_ids, std_tr_ids]
        print(f"\n--- Stage 2: Global KL Polish ({args.polish_steps} steps, B=2 x S=256, {sum(p.numel() for p in params)/1e6:.2f}M trainable params) ---", flush=True)
        student.train()
        for step in range(1, args.polish_steps + 1):
            rows = []
            for _ in range(2):
                pool = pools[random.randrange(2)]
                st = random.randint(0, len(pool) - 257)
                rows.append(pool[st : st + 256])
            bx = torch.stack(rows, dim=0).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.inference_mode():
                tl = teacher(bx, use_cache=False).logits
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "mps")):
                sl = student(bx, use_cache=False).logits
            V = sl.size(-1)
            kl = F.kl_div(F.log_softmax(sl.float() / 1.5, -1).view(-1, V), F.softmax(tl.float() / 1.5, -1).view(-1, V), reduction="batchmean") * 2.25
            ce = F.cross_entropy(sl[:, :-1].float().reshape(-1, V), bx[:, 1:].reshape(-1))
            (0.85 * kl + 0.15 * ce).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()
            if step % 50 == 0 or step == args.polish_steps:
                sp, wp = eval_ppl(student, std_batches, dtype=torch.bfloat16), eval_ppl(student, wt_batches, dtype=torch.bfloat16)
                student.train()
                print(f"  polish {step:3d}/{args.polish_steps} | Stdlib: {sp:7.2f} | WT2: {wp:7.2f} | {time.time()-tp0:5.1f}s", flush=True)
        teacher.cpu()
        student.gradient_checkpointing_disable()

    # Live Generation Sample
    student.eval()
    print("\n--- Live Sample Generation (Flash3b-LUT 2.0 b/w + INT8 Emb) ---")
    for tag, prompt in [("CODE", "def parse_config(path, defaults=None):\n    "),
                        ("ENG ", "The theory of general relativity describes gravity as")]:
        ids = tok.encode(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            for _ in range(45):
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "mps")):
                    logits = student(ids, use_cache=False).logits[:, -1, :].float() / 0.7
                v, ix = torch.topk(logits, 30)
                nxt = ix.gather(-1, torch.multinomial(F.softmax(v, -1), 1))
                ids = torch.cat([ids, nxt], dim=1)
        print(f"[{tag}]: {tok.decode(ids[0]).replace(chr(10), ' ')}")

    if args.save_ckpt:
        torch.save({"teacher": args.teacher, "v_dim": args.v_dim, "n_cb": args.n_cb,
                    "state_dict": {k: v.cpu() for k, v in student.state_dict().items()}}, args.save_ckpt)
        print(f"Saved -> {args.save_ckpt}")

if __name__ == "__main__":
    main()
