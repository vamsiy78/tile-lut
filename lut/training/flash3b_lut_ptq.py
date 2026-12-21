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
    return (torch.clamp(torch.round(wg / sc), -128.0, 127.0) * sc).view(V, d).to(W.dtype)

class Flash3bLUTLinear(nn.Module):
    """Exact Pass-1 LUT + Pass-2 Gather-Add (zero-multiply) layer with continuous FP16 codebooks + uint8 indices."""
    def __init__(self, W_orig, bias_orig, x_rms, V_dim=16, n_cb=1, n_ent=256, km_iters=16):
        super().__init__()
        out_f, in_f = W_orig.shape
        assert in_f % V_dim == 0
        self.out_f, self.in_f, self.V_dim, self.n_cb, self.n_ent = out_f, in_f, V_dim, n_cb, n_ent
        self.n_chunks = in_f // V_dim

        with torch.no_grad():
            W_f = W_orig.to(device=device, dtype=torch.float32)
            xr = x_rms.to(device=device, dtype=torch.float32).clamp(min=1e-4)
            W_wx = W_f * xr.unsqueeze(0)
            a_out = W_wx.pow(2).mean(1).sqrt().clamp(min=1e-4)
            Wn = W_wx / a_out.unsqueeze(1)
            vecs = Wn.reshape(-1, V_dim)
            M = vecs.shape[0]
            res = vecs.clone()
            recon = torch.zeros_like(vecs)
            ones = torch.ones(M, 1, device=device)

            cbs, codes = [], []
            for _ in range(n_cb):
                C = res[torch.randperm(M, device=device)[:n_ent]].clone()
                for _ in range(km_iters):
                    idx = (C.pow(2).sum(1).unsqueeze(0) - 2.0 * (res @ C.t())).argmin(1)
                    Cn = torch.zeros_like(C)
                    cnt = torch.zeros(n_ent, 1, device=device)
                    Cn.index_add_(0, idx, res)
                    cnt.index_add_(0, idx, ones)
                    dead = cnt.squeeze(1) == 0
                    C = Cn / cnt.clamp(min=1.0)
                    if dead.any():
                        n_dead = int(dead.sum().item())
                        C[dead] = res[torch.randperm(M, device=device)[:n_dead]]
                cbs.append(C); codes.append(idx)
                recon = recon + C[idx]; res = vecs - recon

            if n_cb > 1:
                for _ in range(5):
                    for cb in range(n_cb):
                        other = recon - cbs[cb][codes[cb]]
                        tgt = vecs - other
                        C = cbs[cb]
                        idx = (C.pow(2).sum(1).unsqueeze(0) - 2.0 * (tgt @ C.t())).argmin(1)
                        Cn = torch.zeros_like(C)
                        cnt = torch.zeros(n_ent, 1, device=device)
                        Cn.index_add_(0, idx, tgt)
                        cnt.index_add_(0, idx, ones)
                        dead = cnt.squeeze(1) == 0
                        C = Cn / cnt.clamp(min=1.0)
                        if dead.any():
                            n_dead = int(dead.sum().item())
                            C[dead] = tgt[torch.randperm(M, device=device)[:n_dead]]
                        cbs[cb] = C; codes[cb] = idx
                        recon = other + C[idx]

        self.register_buffer("codes", torch.stack(codes, dim=0).to(torch.uint8).cpu())
        self.codebooks = nn.Parameter(torch.stack(cbs, dim=0).cpu())
        self.inv_x_rms = nn.Parameter((1.0 / xr).cpu())
        self.alpha_out = nn.Parameter(a_out.cpu())
        self.bias = nn.Parameter(bias_orig.detach().float().cpu().clone()) if bias_orig is not None else None

    def forward(self, x):
        eval_mode = not self.training
        C = self.codebooks.float().to(torch.float16).float() if eval_mode else self.codebooks.float()
        ix = self.inv_x_rms.float().to(torch.float16).float() if eval_mode else self.inv_x_rms.float()
        ao = self.alpha_out.float().to(torch.float16).float() if eval_mode else self.alpha_out.float()
        W = C[0][self.codes[0].long()]
        for cb in range(1, self.n_cb):
            W = W + C[cb][self.codes[cb].long()]
        W = W.view(self.out_f, self.in_f)
        y = F.linear(x * ix.to(x.dtype), W.to(x.dtype)) * ao.to(x.dtype)
        if self.bias is not None:
            y = y + self.bias.to(x.dtype)
        return y

def run_block_fwd(blk, h_in, pos_emb):
    x1 = blk.input_layernorm(h_in)
    attn_out = blk.self_attn(hidden_states=x1, position_embeddings=pos_emb, attention_mask=None)[0]
    h_mid = h_in + attn_out
    x2 = blk.post_attention_layernorm(h_mid)
    return h_mid + blk.mlp(x2)

def run_experiment(teacher, tok, std_tr_ids, wt_tr_ids, std_batches, wt_batches, calib_ids,
                   V_dim, n_cb, n_ent, block_steps, polish_steps):
    bpw = (n_cb * math.log2(n_ent)) / V_dim
    ram1t = bpw / 8.0 * 1000.0
    print("\n" + "=" * 92)
    print(f"Flash3b-LUT | V={V_dim}, {n_cb}x{n_ent} FP16 Codebooks | {bpw:.3f} b/w ({ram1t:.1f} GB/1T) | ZERO mults in Pass 2")
    print("=" * 92, flush=True)

    t0 = time.time()
    student = copy.deepcopy(teacher).cpu()
    student.model.embed_tokens.weight.data.copy_(quant_table_g32_int8(student.model.embed_tokens.weight.data))
    if not getattr(student.config, "tie_word_embeddings", True):
        student.lm_head.weight.data.copy_(quant_table_g32_int8(student.lm_head.weight.data))

    calib_seqs, calib_len = calib_ids.shape
    pos_ids_1 = torch.arange(calib_len).unsqueeze(0)
    with torch.no_grad():
        h_clean = teacher.model.embed_tokens(calib_ids).to(torch.float16)
        cos1, sin1 = teacher.model.rotary_emb(h_clean[:1].float(), pos_ids_1)
    pos_emb_dev = (cos1.to(device), sin1.to(device))
    n_layers = len(student.model.layers)
    bs = 16

    # Stage 1: Clean-activation GPU K-Means + Continuous Codebook Block-Wise Refinement (zero STE noise, zero drift overfit!)
    for l in range(n_layers):
        tl0 = time.time()
        tb = teacher.model.layers[l].to(device)
        sb = student.model.layers[l]

        # Collect clean input RMS stats & clean block outputs Y_clean on MPS
        x1_sq = torch.zeros(teacher.config.hidden_size, device=device)
        o_sq  = torch.zeros(teacher.config.hidden_size, device=device)
        x2_sq = torch.zeros(teacher.config.hidden_size, device=device)
        ff_sq = torch.zeros(teacher.config.intermediate_size, device=device)
        n_tok = 0
        y_chunks = []

        o_cap, ff_cap = [], []
        h_o = tb.self_attn.o_proj.register_forward_pre_hook(lambda _m, inp: o_cap.append(inp[0].detach()))
        h_d = tb.mlp.down_proj.register_forward_pre_hook(lambda _m, inp: ff_cap.append(inp[0].detach()))
        with torch.no_grad():
            for i in range(0, calib_seqs, bs):
                hc = h_clean[i : i + bs].to(device=device, dtype=torch.float32)
                x1 = tb.input_layernorm(hc)
                x1_sq += x1.reshape(-1, x1.shape[-1]).pow(2).sum(0)
                attn_out = tb.self_attn(hidden_states=x1, position_embeddings=pos_emb_dev, attention_mask=None)[0]
                o_sq += o_cap.pop().reshape(-1, x1.shape[-1]).pow(2).sum(0)
                h_mid = hc + attn_out
                x2 = tb.post_attention_layernorm(h_mid)
                x2_sq += x2.reshape(-1, x2.shape[-1]).pow(2).sum(0)
                mlp_out = tb.mlp(x2)
                ff_sq += ff_cap.pop().reshape(-1, teacher.config.intermediate_size).pow(2).sum(0)
                y_chunks.append((h_mid + mlp_out).to(device="cpu", dtype=torch.float16))
                n_tok += hc.shape[0] * hc.shape[1]
        h_o.remove(); h_d.remove()
        y_clean = torch.cat(y_chunks, dim=0)

        x1_rms = (x1_sq / n_tok).sqrt()
        o_rms  = (o_sq / n_tok).sqrt()
        x2_rms = (x2_sq / n_tok).sqrt()
        ff_rms = (ff_sq / n_tok).sqrt()

        # Fit GPU K-Means codebooks on MPS
        for pn in ("q_proj", "k_proj", "v_proj"):
            tm = getattr(tb.self_attn, pn)
            setattr(sb.self_attn, pn, Flash3bLUTLinear(tm.weight.data, tm.bias, x1_rms, V_dim, n_cb, n_ent))
        sb.self_attn.o_proj = Flash3bLUTLinear(tb.self_attn.o_proj.weight.data, tb.self_attn.o_proj.bias, o_rms, V_dim, n_cb, n_ent)
        for pn in ("gate_proj", "up_proj"):
            tm = getattr(tb.mlp, pn)
            setattr(sb.mlp, pn, Flash3bLUTLinear(tm.weight.data, tm.bias, x2_rms, V_dim, n_cb, n_ent))
        sb.mlp.down_proj = Flash3bLUTLinear(tb.mlp.down_proj.weight.data, tb.mlp.down_proj.bias, ff_rms, V_dim, n_cb, n_ent)
        tb.cpu()

        # Short continuous codebook-only block refinement on clean-anchored block input (100% differentiable!)
        sb.to(device)
        sb.eval()
        with torch.no_grad():
            hc0 = h_clean[:bs].to(device=device, dtype=torch.float32)
            yc0 = y_clean[:bs].to(device=device, dtype=torch.float32)
            denom0 = (yc0 - hc0).pow(2).mean().clamp(min=1e-6)
            mse0 = (run_block_fwd(sb, hc0, pos_emb_dev) - yc0).pow(2).mean().item() / denom0.item() * 100.0

        if block_steps > 0:
            for p in sb.parameters(): p.requires_grad_(True)
            opt = torch.optim.Adam(sb.parameters(), lr=4e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=block_steps, eta_min=2e-4)
            sb.train()
            for _ in range(block_steps):
                idx = torch.randint(0, calib_seqs, (bs,))
                hb = h_clean[idx].to(device=device, dtype=torch.float32)
                yb = y_clean[idx].to(device=device, dtype=torch.float32)
                opt.zero_grad(set_to_none=True)
                F.mse_loss(run_block_fwd(sb, hb, pos_emb_dev), yb).backward()
                torch.nn.utils.clip_grad_norm_(sb.parameters(), 1.0)
                opt.step(); sched.step()
            sb.eval()
            with torch.no_grad():
                mse1 = (run_block_fwd(sb, hc0, pos_emb_dev) - yc0).pow(2).mean().item() / denom0.item() * 100.0
        else:
            mse1 = mse0

        sb.cpu()
        h_clean = y_clean
        if l % 10 == 0 or l == n_layers - 1:
            print(f"  L{l:02d}/{n_layers-1:02d} | RelMSE: {mse0:5.2f}% -> {mse1:5.2f}% | {time.time()-tl0:4.1f}s (tot {time.time()-t0:5.1f}s)", flush=True)

    student.to(device)
    s1_std, s1_wt = eval_ppl(student, std_batches), eval_ppl(student, wt_batches)
    print(f"[Stage 1 Done | {time.time()-t0:5.1f}s] Pure Block-Wise PTQ  | Stdlib: {s1_std:7.2f} | WT2: {s1_wt:7.2f}", flush=True)

    # Stage 2: Continuous Codebook + Scale Global KL Polish (with warmup, FP32 stability, zero STE jitter!)
    if polish_steps > 0:
        tp0 = time.time()
        teacher.to(device=device, dtype=torch.float16)
        student.model.embed_tokens.weight.requires_grad_(False)
        if not getattr(student.config, "tie_word_embeddings", True):
            student.lm_head.weight.requires_grad_(False)
        params = [p for p in student.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=5e-4, weight_decay=0.0, betas=(0.9, 0.95))
        warmup = 20
        def lr_fn(s):
            if s < warmup: return (s + 1) / float(warmup)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, polish_steps - warmup)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

        pools = [wt_tr_ids, std_tr_ids]
        student.train()
        for step in range(1, polish_steps + 1):
            rows = []
            for _ in range(4):
                pool = pools[random.randrange(2)]
                st = random.randint(0, len(pool) - 257)
                rows.append(pool[st : st + 256])
            bx = torch.stack(rows, dim=0).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.inference_mode():
                tl = teacher(bx, use_cache=False).logits
            sl = student(bx, use_cache=False).logits
            V = sl.size(-1)
            kl = F.kl_div(F.log_softmax(sl.float() / 1.5, -1).view(-1, V), F.softmax(tl.float() / 1.5, -1).view(-1, V), reduction="batchmean") * 2.25
            ce = F.cross_entropy(sl[:, :-1].float().reshape(-1, V), bx[:, 1:].reshape(-1))
            (0.85 * kl + 0.15 * ce).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()
            if step % 50 == 0 or step == polish_steps:
                sp, wp = eval_ppl(student, std_batches), eval_ppl(student, wt_batches)
                student.train()
                print(f"  polish {step:3d}/{polish_steps} | Stdlib: {sp:7.2f} | WT2: {wp:7.2f} | {time.time()-tp0:5.1f}s", flush=True)
        teacher.to(device="cpu", dtype=torch.float32)

    student.eval()
    for tag, prompt in [("CODE", "def parse_config(path, defaults=None):\n    "),
                        ("ENG ", "The theory of general relativity describes gravity as")]:
        ids = tok.encode(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            for _ in range(40):
                logits = student(ids, use_cache=False).logits[:, -1, :] / 0.7
                v, ix = torch.topk(logits, 30)
                nxt = ix.gather(-1, torch.multinomial(F.softmax(v, -1), 1))
                ids = torch.cat([ids, nxt], dim=1)
        print(f"  [{tag}]: {tok.decode(ids[0]).replace(chr(10), ' ')}")
    del student
    if device == "mps":
        torch.mps.empty_cache()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--block_steps", type=int, default=40)
    ap.add_argument("--polish_steps", type=int, default=200)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.teacher)
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.float32)
    teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)

    std_tr_txt, std_ev_txt = load_stdlib_split()
    std_tr_ids = torch.tensor(tok.encode(std_tr_txt, add_special_tokens=False), dtype=torch.long)
    std_ev_ids = torch.tensor(tok.encode(std_ev_txt, add_special_tokens=False), dtype=torch.long)
    wt_tr_ids, wt_ev_ids = load_wikitext2(tok)
    std_batches = make_batches(std_ev_ids, 20, 192)
    wt_batches = make_batches(wt_ev_ids, 20, 192)

    teacher.to(device)
    print(f"Teacher ({args.teacher}) | Stdlib: {eval_ppl(teacher, std_batches):.2f} | WT2: {eval_ppl(teacher, wt_batches):.2f}", flush=True)
    teacher.cpu()

    cal_rows = [wt_tr_ids[i * 256 : (i + 1) * 256] for i in range(64)]
    cal_rows += [std_tr_ids[i * 256 : (i + 1) * 256] for i in range(64)]
    calib_ids = torch.stack(cal_rows, dim=0)

    # Test BOTH 0.50 b/w (1x256) and 1.00 b/w (2x256) back-to-back!
    # 0.500 b/w already measured: Stdlib 543.23 | WT2 568.28
    run_experiment(teacher, tok, std_tr_ids, wt_tr_ids, std_batches, wt_batches, calib_ids,
                   V_dim=16, n_cb=2, n_ent=256, block_steps=args.block_steps, polish_steps=args.polish_steps)
    run_experiment(teacher, tok, std_tr_ids, wt_tr_ids, std_batches, wt_batches, calib_ids,
                   V_dim=8, n_cb=2, n_ent=256, block_steps=args.block_steps, polish_steps=args.polish_steps)

if __name__ == "__main__":
    main()
