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


class LUTLinearMult(nn.Module):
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

    def forward(self, x):
        dt = x.dtype
        ix_f = self.inv_x_base * self.mult_in
        ao_f = self.ao_base * self.mult_out
        if self.training:
            C = self.codebooks + (self.codebooks.to(torch.float16).float() - self.codebooks).detach()
            ix = ix_f + (ix_f.to(torch.float16).float() - ix_f).detach()
            ao = ao_f + (ao_f.to(torch.float16).float() - ao_f).detach()
            C, ix, ao = C.to(dt), ix.to(dt), ao.to(dt)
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
    for l in range(int(student.config.num_hidden_layers)):
        blk = student.model.layers[l]
        blk.input_layernorm.weight.data = sd[f"model.layers.{l}.input_layernorm.weight"].float()
        blk.post_attention_layernorm.weight.data = sd[f"model.layers.{l}.post_attention_layernorm.weight"].float()
        for pn in projs:
            parent_n, attr_n = pn.split(".")
            parent = getattr(blk, parent_n)
            old_lin = getattr(parent, attr_n)
            pref = f"model.layers.{l}.{pn}"
            codes = sd.get(f"{pref}.codes", sd.get(f"{pref}.codes_i32"))
            q_mod = LUTLinearMult(
                codes, sd[f"{pref}.codebooks"], sd[f"{pref}.inv_x_rms"],
                sd[f"{pref}.alpha_out"], sd.get(f"{pref}.bias", None),
                old_lin.out_features, old_lin.in_features, v_dim=8,
            )
            setattr(parent, attr_n, q_mod)
    del ck, sd
    gc.collect()
    return student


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
        if isinstance(mod, LUTLinearMult):
            out_sd[f"{name}.inv_x_rms"] = (mod.inv_x_base * mod.mult_in).detach().cpu()
            out_sd[f"{name}.alpha_out"] = (mod.ao_base * mod.mult_out).detach().cpu()
    return out_sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--resume_ckpt", required=True)
    ap.add_argument("--save_ckpt", required=True)
    ap.add_argument("--steps", type=int, default=125)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr_cb", type=float, default=8e-4)
    ap.add_argument("--lr_scale", type=float, default=2e-4)
    ap.add_argument("--lr_other", type=float, default=1e-4)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--eval_every", type=int, default=25)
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

    print(f"Device: {device} | {args.teacher} | Low-RAM uint8 Mult-STE KL Polish (bs={args.bs}, accum={args.accum}, T={args.temp})", flush=True)
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.float16).to(device)
    teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    print(f"Teacher FP16   | Stdlib: {eval_ppl(teacher, std_batches):6.2f} | WT2: {eval_ppl(teacher, wt_batches):6.2f}", flush=True)

    student = load_student(args.teacher, args.resume_ckpt).to(device)
    init_sp, init_wp = eval_ppl(student, std_batches), eval_ppl(student, wt_batches)
    print(f"Loaded Student | Stdlib: {init_sp:6.2f} | WT2: {init_wp:6.2f}", flush=True)

    cb_params, sc_params, other_params = [], [], []
    for n, p in student.named_parameters():
        if not p.requires_grad:
            continue
        if n.endswith(".codebooks"):
            cb_params.append(p)
        elif n.endswith(".mult_in") or n.endswith(".mult_out"):
            sc_params.append(p)
        else:
            other_params.append(p)

    all_params = cb_params + sc_params + other_params
    opt = torch.optim.AdamW([
        {"params": cb_params, "lr": args.lr_cb},
        {"params": sc_params, "lr": args.lr_scale},
        {"params": other_params, "lr": args.lr_other},
    ], weight_decay=0.0, betas=(0.9, 0.95))

    warmup = max(10, args.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / float(warmup) if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup)))
    )

    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    pools = [wt_tr, wt_tr, wt_tr, std_tr, std_tr]
    best_wp = init_wp
    tok_per_step = args.bs * args.accum * 256
    t0 = time.time()
    student.train()

    print(f"\n--- Stage 2 (v3.3): {args.steps} steps x {tok_per_step} tok/step ({args.steps*tok_per_step/1e3:.1f}K tok) ---", flush=True)
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(args.accum):
            rows = []
            for _ in range(args.bs):
                pool = pools[random.randrange(len(pools))]
                st = random.randint(0, len(pool) - 257)
                rows.append(pool[st : st + 256])
            bx = torch.stack(rows, dim=0).to(device)
            with torch.inference_mode():
                tl = teacher(bx, use_cache=False).logits
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device in ("mps", "cuda"))):
                sl = student(bx, use_cache=False).logits
            V = sl.size(-1)
            T = args.temp
            kl = F.kl_div(F.log_softmax(sl.float() / T, -1).view(-1, V), F.softmax(tl.float() / T, -1).view(-1, V), reduction="batchmean") * (T * T)
            ce = F.cross_entropy(sl[:, :-1].float().reshape(-1, V), bx[:, 1:].reshape(-1))
            ((0.90 * kl + 0.10 * ce) / float(args.accum)).backward()
            del tl, sl, kl, ce, bx
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        sched.step()

        if step % args.eval_every == 0 or step == args.steps:
            if device == "mps": torch.mps.empty_cache()
            sp, wp = eval_ppl(student, std_batches), eval_ppl(student, wt_batches)
            tag = ""
            if wp < best_wp:
                best_wp = wp
                torch.save({"teacher": args.teacher, "v_dim": 8, "n_cb": 2, "state_dict": fold_state_dict(student)}, args.save_ckpt)
                tag = " [saved best]"
            student.train()
            print(f"  polish {step:3d}/{args.steps} | Stdlib: {sp:6.2f} | WT2: {wp:6.2f} | {time.time()-t0:6.1f}s{tag}", flush=True)

    student.gradient_checkpointing_disable()
    del teacher, student, opt
    if device == "mps": torch.mps.empty_cache()
    gc.collect()

    best_student = load_student(args.teacher, args.save_ckpt).to(device)
    best_student.eval()
    print(f"\n--- Live Greedy Sample (Best Saved {args.teacher} TileLUT v3.3, 2.02 b/w) ---")
    for tag, prompt in [
        ("CODE", "def parse_config(path, defaults=None):\n    "),
        ("ENG ", "The theory of general relativity describes gravity as"),
    ]:
        ids = tok.encode(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            for _ in range(50):
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device in ("mps", "cuda"))):
                    logits = best_student(ids, use_cache=False).logits[:, -1, :].float()
                ids = torch.cat([ids, logits.argmax(dim=-1, keepdim=True)], dim=1)
        print(f"[{tag}]: {tok.decode(ids[0]).replace(chr(10), ' ')}")


if __name__ == "__main__":
    main()
