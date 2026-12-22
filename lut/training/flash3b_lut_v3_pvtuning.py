import argparse
import gc
import math
import os
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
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


def make_batches(ids, n_seqs, seq_len):
    return [ids[i * seq_len : (i + 1) * seq_len].unsqueeze(0) for i in range(n_seqs)]


@torch.no_grad()
def eval_ppl(model, batches):
    model.eval()
    tot = 0.0
    for bx in batches:
        bx = bx.to(device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device in ("mps", "cuda"))):
            out = model(bx, use_cache=False).logits
        tot += F.cross_entropy(out[:, :-1].float().reshape(-1, out.size(-1)), bx[:, 1:].reshape(-1)).item()
    return math.exp(min(tot / len(batches), 20.0))


class LUTMatmulPV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, C, ix, ao, codes_u8, out_f, in_f, pv_state):
        c0 = codes_u8[0].to(torch.int32)
        c1 = codes_u8[1].to(torch.int32)
        W = (C[0][c0] + C[1][c1]).view(out_f, in_f)
        y = F.linear(x * ix, W) * ao
        ctx.save_for_backward(x, C, ix, ao, codes_u8)
        ctx.out_f = out_f
        ctx.in_f = in_f
        ctx.pv_state = pv_state
        return y

    @staticmethod
    def backward(ctx, grad_out):
        x, C, ix, ao, codes_u8 = ctx.saved_tensors
        out_f, in_f, pv_state = ctx.out_f, ctx.in_f, ctx.pv_state
        c0 = codes_u8[0].to(torch.int32)
        c1 = codes_u8[1].to(torch.int32)
        W = (C[0][c0] + C[1][c1]).view(out_f, in_f)

        xs = x * ix
        g_lin = grad_out * ao
        g_xs = F.linear(g_lin, W.t())
        grad_x = g_xs * ix

        g_lin_2d = g_lin.reshape(-1, out_f)
        xs_2d = xs.reshape(-1, in_f)
        grad_W = g_lin_2d.t() @ xs_2d

        if pv_state["active"]:
            g_cpu = grad_W.detach().float().cpu()
            if pv_state["buf"] is None:
                pv_state["buf"] = g_cpu.to(torch.bfloat16)
            else:
                pv_state["buf"].copy_((pv_state["buf"].float() + g_cpu).to(torch.bfloat16))
            return grad_x, None, None, None, None, None, None, None

        grad_ix = (g_xs * x).reshape(-1, in_f).sum(dim=0)
        y_lin = F.linear(xs, W)
        grad_ao = (grad_out * y_lin).reshape(-1, out_f).sum(dim=0)

        gW_v = grad_W.float().view(-1, 8)
        grad_C = torch.zeros_like(C, dtype=torch.float32)
        grad_C[0].index_add_(0, c0.reshape(-1), gW_v)
        grad_C[1].index_add_(0, c1.reshape(-1), gW_v)
        return grad_x, grad_C.to(C.dtype), grad_ix.to(ix.dtype), grad_ao.to(ao.dtype), None, None, None, None


class LUTLinearPV(nn.Module):
    def __init__(self, codes_u8, cb, inv_x, a_out, bias, out_f, in_f, v_dim=8):
        super().__init__()
        self.out_f, self.in_f, self.v_dim = out_f, in_f, v_dim
        self.register_buffer("codes", codes_u8.to(torch.uint8).contiguous())
        self.register_buffer("inv_x_base", inv_x.float().clone())
        self.register_buffer("ao_base", a_out.float().clone())
        self.codebooks = nn.Parameter(cb.float().clone())
        self.mult_in = nn.Parameter(torch.ones_like(self.inv_x_base))
        self.mult_out = nn.Parameter(torch.ones_like(self.ao_base))
        self.bias = nn.Parameter(bias.float().clone()) if bias is not None else None
        self.pv_state = {"active": False, "buf": None}

    def forward(self, x):
        dt = x.dtype
        ix_f = self.inv_x_base * self.mult_in
        ao_f = self.ao_base * self.mult_out
        if self.training:
            C = (self.codebooks + (self.codebooks.to(torch.float16).float() - self.codebooks).detach()).to(dt)
            ix = (ix_f + (ix_f.to(torch.float16).float() - ix_f).detach()).to(dt)
            ao = (ao_f + (ao_f.to(torch.float16).float() - ao_f).detach()).to(dt)
            y = LUTMatmulPV.apply(x, C, ix, ao, self.codes, self.out_f, self.in_f, self.pv_state)
        else:
            C = self.codebooks.to(torch.float16).to(dt)
            ix = ix_f.to(torch.float16).to(dt)
            ao = ao_f.to(torch.float16).to(dt)
            c0 = self.codes[0].to(torch.int32)
            c1 = self.codes[1].to(torch.int32)
            W = (C[0][c0] + C[1][c1]).view(self.out_f, self.in_f)
            y = F.linear(x * ix, W) * ao
        if self.bias is not None:
            y = y + self.bias.to(dt)
        return y


def load_student(teacher_id, ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    student = AutoModelForCausalLM.from_pretrained(teacher_id, dtype=torch.float16)
    student.model.embed_tokens.weight.data.copy_(sd["model.embed_tokens.weight"])
    student.model.embed_tokens.weight.requires_grad_(False)
    if not getattr(student.config, "tie_word_embeddings", True):
        student.lm_head.weight.data.copy_(sd["lm_head.weight"])
        student.lm_head.weight.requires_grad_(False)
    student.model.norm.weight.data = sd["model.norm.weight"].float()
    projs = [
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
    ]
    lut_mods = []
    for l in range(int(student.config.num_hidden_layers)):
        blk = student.model.layers[l]
        blk.input_layernorm.weight.data = sd[f"model.layers.{l}.input_layernorm.weight"].float()
        blk.post_attention_layernorm.weight.data = sd[f"model.layers.{l}.post_attention_layernorm.weight"].float()
        for pn in projs:
            parent_n, attr_n = pn.split(".")
            parent = getattr(blk, parent_n)
            old_lin = getattr(parent, attr_n)
            pref = f"model.layers.{l}.{pn}"
            q_mod = LUTLinearPV(
                sd[f"{pref}.codes"], sd[f"{pref}.codebooks"], sd[f"{pref}.inv_x_rms"],
                sd[f"{pref}.alpha_out"], sd.get(f"{pref}.bias", None),
                old_lin.out_features, old_lin.in_features, v_dim=8,
            )
            setattr(parent, attr_n, q_mod)
            lut_mods.append((pref, q_mod))
    return student, lut_mods


def fold_state_dict(student):
    out_sd = {}
    for k, v in student.state_dict().items():
        if any(k.endswith(s) for s in (".inv_x_base", ".ao_base", ".mult_in", ".mult_out")):
            continue
        elif k.endswith(".codes"):
            out_sd[k] = v.to(device="cpu", dtype=torch.uint8)
        else:
            out_sd[k] = v.cpu()
    for name, mod in student.named_modules():
        if isinstance(mod, LUTLinearPV):
            out_sd[f"{name}.inv_x_rms"] = (mod.inv_x_base * mod.mult_in).detach().cpu()
            out_sd[f"{name}.alpha_out"] = (mod.ao_base * mod.mult_out).detach().cpu()
    return out_sd


def sample_train_batch(pools, bs=2, seq_len=256):
    rows = []
    for _ in range(bs):
        pool = pools[random.randrange(len(pools))]
        st = random.randint(0, len(pool) - seq_len - 1)
        rows.append(pool[st : st + seq_len])
    return torch.stack(rows, dim=0).to(device)


@torch.no_grad()
def propose_pv_flips(lut_mods, eta_scales, prefilter_frac=0.15, beam=8):
    # Returns {eta_scale: [(mod, M, cand_idx_cpu, old_i0_cpu, old_i1_cpu, new_i0_cpu, new_i1_cpu, gain_cpu), ...]}
    proposals = {es: [] for es in eta_scales}
    n_ent = 256
    for _, mod in lut_mods:
        G_bf = mod.pv_state["buf"]
        mod.pv_state["buf"] = None
        if G_bf is None:
            continue
        C0 = mod.codebooks[0].detach().to(torch.float16).float()
        C1 = mod.codebooks[1].detach().to(torch.float16).float()
        c0_f = mod.codes[0].reshape(-1).to(torch.int32)
        c1_f = mod.codes[1].reshape(-1).to(torch.int32)
        M = c0_f.numel()

        G_dev = G_bf.to(device=device, dtype=torch.float32).view(M, 8)
        del G_bf
        gnorm2 = G_dev.pow(2).sum(dim=1)
        g_rms = gnorm2.mean().div(8.0).sqrt().clamp(min=1e-8)

        # Estimate w_rms on a fast sample (up to 65k chunks) to avoid full-matrix materialize
        if M > 65536:
            s_idx = torch.linspace(0, M - 1, 65536, device=device).long()
            w_rms = (C0[c0_f[s_idx]] + C1[c1_f[s_idx]]).pow(2).mean().sqrt().clamp(min=1e-6)
        else:
            w_rms = (C0[c0_f] + C1[c1_f]).pow(2).mean().sqrt().clamp(min=1e-6)

        k_cand = max(1, int(prefilter_frac * M))
        cand_idx = torch.topk(gnorm2, k_cand, largest=True).indices
        gv = G_dev[cand_idx]
        del G_dev, gnorm2

        old_i0 = c0_f[cand_idx]
        old_i1 = c1_f[cand_idx]
        wv = C0[old_i0] + C1[old_i1]

        c0_2 = C0.pow(2).sum(dim=1).unsqueeze(0)
        c1_2 = C1.pow(2).sum(dim=1).view(1, 1, n_ent)

        cand_idx_cpu = cand_idx.cpu()
        old_i0_cpu = old_i0.to(torch.uint8).cpu()
        old_i1_cpu = old_i1.to(torch.uint8).cpu()

        for es in eta_scales:
            eta = es * w_rms / g_rms
            tgt = wv - eta * gv

            ni0 = torch.empty(k_cand, dtype=torch.long, device=device)
            ni1 = torch.empty(k_cand, dtype=torch.long, device=device)
            for s in range(0, k_cand, 8192):
                e = min(s + 8192, k_cand)
                tb = tgt[s:e]
                cand0 = (c0_2 - 2.0 * (tb @ C0.t())).topk(beam, dim=1, largest=False).indices
                rem = tb.unsqueeze(1) - C0[cand0]
                best = (rem.pow(2).sum(dim=-1, keepdim=True) + c1_2 - 2.0 * torch.matmul(rem, C1.t())).view(e - s, -1).argmin(dim=1)
                ni1[s:e] = best % n_ent
                ni0[s:e] = cand0.gather(1, (best // n_ent).unsqueeze(1)).squeeze(1)

            nw = C0[ni0] + C1[ni1]
            dw = nw - wv
            gain = (gv * dw).sum(dim=1) + (0.5 / eta) * dw.pow(2).sum(dim=1)
            changed = (ni0 != old_i0) | (ni1 != old_i1)
            valid_mask = (gain < 0.0) & changed
            v_pos = torch.nonzero(valid_mask, as_tuple=False).squeeze(1)
            if v_pos.numel() == 0:
                continue
            order = v_pos[torch.argsort(gain[v_pos])]
            # Cap stored candidates at 6% of M so RAM stays tiny
            cap = min(order.numel(), max(1, int(0.06 * M)))
            order = order[:cap]
            proposals[es].append((
                mod, M,
                cand_idx_cpu[order.cpu()],
                old_i0_cpu[order.cpu()],
                old_i1_cpu[order.cpu()],
                ni0[order].to(torch.uint8).cpu(),
                ni1[order].to(torch.uint8).cpu(),
            ))
    if device == "mps":
        torch.mps.empty_cache()
    gc.collect()
    return proposals


@torch.no_grad()
def eval_kl_batches(student, ls_batches, temp=1.0):
    student.eval()
    tot = 0.0
    for bx, t_probs in ls_batches:
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device in ("mps", "cuda"))):
            sl = student(bx, use_cache=False).logits
        V = sl.size(-1)
        kl = F.kl_div(F.log_softmax(sl.float() / temp, -1).view(-1, V), t_probs, reduction="batchmean") * (temp * temp)
        ce = F.cross_entropy(sl[:, :-1].float().reshape(-1, V), bx[:, 1:].reshape(-1))
        tot += (0.90 * kl + 0.10 * ce).item()
    return tot / len(ls_batches)


@torch.no_grad()
def apply_proposal(prop_list, frac, revert=False):
    total_flipped = 0
    for mod, M, idx_cpu, oi0_cpu, oi1_cpu, ni0_cpu, ni1_cpu in prop_list:
        k = min(idx_cpu.numel(), max(1, int(frac * M)))
        idx = idx_cpu[:k].to(device)
        if revert:
            mod.codes[0].reshape(-1)[idx] = oi0_cpu[:k].to(device)
            mod.codes[1].reshape(-1)[idx] = oi1_cpu[:k].to(device)
        else:
            mod.codes[0].reshape(-1)[idx] = ni0_cpu[:k].to(device)
            mod.codes[1].reshape(-1)[idx] = ni1_cpu[:k].to(device)
            total_flipped += k
    return total_flipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--resume_ckpt", default="/Users/vamsiy/Documents/GitHub/test_speed/flash3b_qwen15b_v33_best.pt")
    ap.add_argument("--save_ckpt", default="/Users/vamsiy/Documents/GitHub/test_speed/flash3b_qwen15b_v34_pv.pt")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--pv_micro", type=int, default=8, help="8 x 512 = 4096 tok for discrete grad capture")
    ap.add_argument("--cont_steps", type=int, default=25, help="Continuous STE polish steps per PV round")
    ap.add_argument("--cont_accum", type=int, default=2)
    ap.add_argument("--prefilter_frac", type=float, default=0.15)
    ap.add_argument("--lr_cb", type=float, default=4e-4)
    ap.add_argument("--lr_scale", type=float, default=1.2e-4)
    ap.add_argument("--lr_other", type=float, default=6e-5)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.teacher)
    std_tr_txt, std_ev_txt = load_stdlib_split()
    std_tr = torch.tensor(tok.encode(std_tr_txt, add_special_tokens=False), dtype=torch.long)
    std_ev = torch.tensor(tok.encode(std_ev_txt, add_special_tokens=False), dtype=torch.long)
    ds_wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    wt_tr = torch.tensor(tok.encode("\n".join(x for x in ds_wt["train"]["text"] if x.strip())[:800_000], add_special_tokens=False), dtype=torch.long)
    wt_ev = torch.tensor(tok.encode("\n".join(x for x in ds_wt["validation"]["text"] if x.strip()), add_special_tokens=False), dtype=torch.long)

    std_batches = make_batches(std_ev, 20, 192)
    wt_batches = make_batches(wt_ev, 20, 192)
    # 60% WikiText-2 / 40% Stdlib mix to drive WT2 below 20 while improving Stdlib
    pools = [wt_tr, wt_tr, wt_tr, std_tr, std_tr]

    print(f"Device: {device} | TileLUT v3.4 PV-Tuning (Proximal Beam-8 Discrete Code Swaps + Line Search + Mult-STE)", flush=True)
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.float16).to(device)
    teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    print(f"Teacher FP16   | Stdlib: {eval_ppl(teacher, std_batches):6.2f} | WT2: {eval_ppl(teacher, wt_batches):6.2f}", flush=True)

    student, lut_mods = load_student(args.teacher, args.resume_ckpt)
    student.to(device)
    init_sp, init_wp = eval_ppl(student, std_batches), eval_ppl(student, wt_batches)
    print(f"Loaded v3.3    | Stdlib: {init_sp:6.2f} | WT2: {init_wp:6.2f}", flush=True)

    # Save initial baseline as current best
    best_wp = init_wp
    torch.save({"teacher": args.teacher, "v_dim": 8, "n_cb": 2, "state_dict": fold_state_dict(student)}, args.save_ckpt)

    cb_params, sc_params, other_params = [], [], []
    for n, p in student.named_parameters():
        if not p.requires_grad:
            continue
        if n.endswith(".codebooks"): cb_params.append(p)
        elif n.endswith(".mult_in") or n.endswith(".mult_out"): sc_params.append(p)
        else: other_params.append(p)
    all_params = cb_params + sc_params + other_params

    opt = torch.optim.AdamW([
        {"params": cb_params, "lr": args.lr_cb},
        {"params": sc_params, "lr": args.lr_scale},
        {"params": other_params, "lr": args.lr_other},
    ], weight_decay=0.0, betas=(0.9, 0.95))

    total_cont = args.rounds * args.cont_steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * s / max(1, total_cont)))
    )

    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    eta_scales = (0.12, 0.30, 0.65)
    flip_fracs = (0.0025, 0.0075, 0.02, 0.05)
    t_start = time.time()

    for rnd in range(1, args.rounds + 1):
        tr0 = time.time()
        print(f"\n=== PV Round {rnd}/{args.rounds} ===", flush=True)

        # --- Phase A: Capture exact global KL grad_W across all 196 projections (bfloat16 on CPU) ---
        for _, m in lut_mods:
            m.pv_state["active"] = True
            m.pv_state["buf"] = None
        student.train()
        opt.zero_grad(set_to_none=True)
        t_cap = time.time()
        for _ in range(args.pv_micro):
            bx = sample_train_batch(pools, bs=2, seq_len=256)
            with torch.inference_mode():
                tl = teacher(bx, use_cache=False).logits
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device in ("mps", "cuda"))):
                sl = student(bx, use_cache=False).logits
            V = sl.size(-1)
            kl = F.kl_div(F.log_softmax(sl.float(), -1).view(-1, V), F.softmax(tl.float(), -1).view(-1, V), reduction="batchmean")
            ce = F.cross_entropy(sl[:, :-1].float().reshape(-1, V), bx[:, 1:].reshape(-1))
            ((0.90 * kl + 0.10 * ce) / float(args.pv_micro)).backward()
        for _, m in lut_mods:
            m.pv_state["active"] = False
        opt.zero_grad(set_to_none=True)
        print(f"  [A] Captured {args.pv_micro*512} tok global KL grad_W in {time.time()-t_cap:.1f}s", flush=True)

        # --- Phase B: Top-15% Pre-Filtered Proximal Beam-8 Proposals ---
        t_prop = time.time()
        proposals = propose_pv_flips(lut_mods, eta_scales, prefilter_frac=args.prefilter_frac, beam=8)
        print(f"  [B] Built Beam-8 proximal proposals (3 etas x 196 mats) in {time.time()-t_prop:.1f}s", flush=True)

        # --- Phase C: Exact KL Line Search on 4 fresh training batches (zero eval leakage!) ---
        t_ls = time.time()
        ls_batches = []
        with torch.inference_mode():
            for _ in range(4):
                bx = sample_train_batch(pools, bs=2, seq_len=256)
                tl = teacher(bx, use_cache=False).logits
                t_probs = F.softmax(tl.float(), -1).view(-1, tl.size(-1))
                ls_batches.append((bx, t_probs))

        base_kl = eval_kl_batches(student, ls_batches)
        best_kl = base_kl
        best_cfg = None
        for es in eta_scales:
            plist = proposals[es]
            for frac in flip_fracs:
                n_flip = apply_proposal(plist, frac, revert=False)
                kl_val = eval_kl_batches(student, ls_batches)
                apply_proposal(plist, frac, revert=True)
                if kl_val < best_kl:
                    best_kl = kl_val
                    best_cfg = (es, frac, n_flip)

        if best_cfg is not None:
            es_w, frac_w, n_flip_w = best_cfg
            apply_proposal(proposals[es_w], frac_w, revert=False)
            sp_d, wp_d = eval_ppl(student, std_batches), eval_ppl(student, wt_batches)
            tag_d = ""
            if wp_d < best_wp:
                best_wp = wp_d
                torch.save({"teacher": args.teacher, "v_dim": 8, "n_cb": 2, "state_dict": fold_state_dict(student)}, args.save_ckpt)
                tag_d = " [saved best]"
            print(f"  [C] Discrete Flip ACCEPTED (eta={es_w}, frac={frac_w*100:.2f}%, {n_flip_w:,} chunks) | KL {base_kl:.4f}->{best_kl:.4f} | Stdlib: {sp_d:6.2f} | WT2: {wp_d:6.2f} ({time.time()-t_ls:.1f}s){tag_d}", flush=True)
        else:
            print(f"  [C] Discrete Flip SKIPPED (no candidate beat base KL {base_kl:.4f}) ({time.time()-t_ls:.1f}s)", flush=True)

        del proposals, ls_batches
        if device == "mps": torch.mps.empty_cache()
        gc.collect()

        # --- Phase D: Continuous Multiplicative-Scale STE Re-Centering Polish ---
        t_c = time.time()
        student.train()
        for _ in range(args.cont_steps):
            opt.zero_grad(set_to_none=True)
            for _ in range(args.cont_accum):
                bx = sample_train_batch(pools, bs=2, seq_len=256)
                with torch.inference_mode():
                    tl = teacher(bx, use_cache=False).logits
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device in ("mps", "cuda"))):
                    sl = student(bx, use_cache=False).logits
                V = sl.size(-1)
                kl = F.kl_div(F.log_softmax(sl.float(), -1).view(-1, V), F.softmax(tl.float(), -1).view(-1, V), reduction="batchmean")
                ce = F.cross_entropy(sl[:, :-1].float().reshape(-1, V), bx[:, 1:].reshape(-1))
                ((0.90 * kl + 0.10 * ce) / float(args.cont_accum)).backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
            sched.step()

        sp_c, wp_c = eval_ppl(student, std_batches), eval_ppl(student, wt_batches)
        tag_c = ""
        if wp_c < best_wp:
            best_wp = wp_c
            torch.save({"teacher": args.teacher, "v_dim": 8, "n_cb": 2, "state_dict": fold_state_dict(student)}, args.save_ckpt)
            tag_c = " [saved best]"
        print(f"  [D] Continuous Polish (+{args.cont_steps} steps, {time.time()-t_c:.1f}s) | Stdlib: {sp_c:6.2f} | WT2: {wp_c:6.2f} | tot {(time.time()-t_start)/60:.1f}m{tag_c}", flush=True)

    student.gradient_checkpointing_disable()
    best_student, _ = load_student(args.teacher, args.save_ckpt)
    best_student.to(device).eval()
    print("\n--- Live Greedy Sample (Best Saved TileLUT v3.4 PV-Tuning, 2.02 b/w) ---")
    for tag, prompt in [
        ("CODE", "def parse_config(path, defaults=None):\n    "),
        ("ENG ", "The theory of general relativity describes gravity as"),
    ]:
        ids = tok.encode(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            for _ in range(50):
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device in ("mps", "cuda"))):
                    logits = best_student(ids, use_cache=False).logits[:, -1, :].float()
                nxt = logits.argmax(dim=-1, keepdim=True)
                ids = torch.cat([ids, nxt], dim=1)
        print(f"[{tag}]: {tok.decode(ids[0]).replace(chr(10), ' ')}")


if __name__ == "__main__":
    main()
