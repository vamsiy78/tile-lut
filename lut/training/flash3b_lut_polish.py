import argparse
import math
import os
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

device = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(123)
random.seed(123)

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
        if len(txt) < 400: continue
        if ct < 350_000: tr.append(txt); ct += len(txt)
        elif et < eval_chars: ev.append(txt); et += len(txt)
        elif ct < max_train_chars: tr.append(txt); ct += len(txt)
        else: break
    return "\n\n".join(tr), "\n\n".join(ev)

def load_corpora(tok, fw_tokens=1_500_000):
    from datasets import load_dataset
    ds_wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    wt_tr = torch.tensor(tok.encode("\n".join(x for x in ds_wt["train"]["text"] if x.strip())[:1_500_000], add_special_tokens=False), dtype=torch.long)
    wt_ev = torch.tensor(tok.encode("\n".join(x for x in ds_wt["validation"]["text"] if x.strip()), add_special_tokens=False), dtype=torch.long)

    print("Streaming HuggingFaceFW/fineweb-edu (sample-10BT)...", flush=True)
    fw_ids = []
    try:
        ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        for row in ds_fw:
            fw_ids.extend(tok.encode(row["text"], add_special_tokens=False))
            if len(fw_ids) >= fw_tokens: break
        fw_tr = torch.tensor(fw_ids, dtype=torch.long)
    except Exception as e:
        print(f"FineWeb-Edu skipped ({e}); using WT2+Stdlib.", flush=True)
        fw_tr = wt_tr
    return wt_tr, wt_ev, fw_tr

def make_batches(ids, n_seqs, seq_len):
    return [ids[i * seq_len : (i + 1) * seq_len].unsqueeze(0) for i in range(n_seqs)]

@torch.no_grad()
def eval_ppl(model, batches):
    model.eval()
    tot = 0.0
    for bx in batches:
        bx = bx.to(device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "mps")):
            out = model(bx, use_cache=False).logits
        tot += F.cross_entropy(out[:, :-1].float().reshape(-1, out.size(-1)), bx[:, 1:].reshape(-1)).item()
    return math.exp(min(tot / len(batches), 20.0))

class FastPolishLUTLinear(nn.Module):
    def __init__(self, codes_u8, cb, inv_x, a_out, bias, out_f, in_f, v_dim):
        super().__init__()
        self.out_f, self.in_f, self.v_dim = out_f, in_f, v_dim
        self.register_buffer("codes_i32", codes_u8.to(torch.int32))
        self.codebooks = nn.Parameter(cb.float().clone())
        self.inv_x_rms = nn.Parameter(inv_x.float().clone())
        self.alpha_out = nn.Parameter(a_out.float().clone())
        self.bias = nn.Parameter(bias.float().clone()) if bias is not None else None

    def forward(self, x):
        dt = x.dtype
        C = self.codebooks.to(dt) if self.training else self.codebooks.to(torch.float16).to(dt)
        ix = self.inv_x_rms.to(dt) if self.training else self.inv_x_rms.to(torch.float16).to(dt)
        ao = self.alpha_out.to(dt) if self.training else self.alpha_out.to(torch.float16).to(dt)
        W = (C[0][self.codes_i32[0]] + C[1][self.codes_i32[1]]).view(self.out_f, self.in_f)
        y = F.linear(x * ix, W) * ao
        if self.bias is not None:
            y = y + self.bias.to(dt)
        return y

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="flash3b_qwen15b_lut2b.pt")
    ap.add_argument("--save_ckpt", default="flash3b_qwen15b_lut2b_polished.pt")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--accum", type=int, default=2)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    teacher_id, v_dim, n_cb = ck["teacher"], int(ck["v_dim"]), int(ck["n_cb"])
    sd = ck["state_dict"]

    tok = AutoTokenizer.from_pretrained(teacher_id)
    teacher = AutoModelForCausalLM.from_pretrained(teacher_id, dtype=torch.float16)
    teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)

    student = AutoModelForCausalLM.from_pretrained(teacher_id, dtype=torch.float32)
    cfg = student.config
    d = int(cfg.hidden_size); inter = int(cfg.intermediate_size)
    kv_dim = int(cfg.num_key_value_heads) * getattr(cfg, "head_dim", d // int(cfg.num_attention_heads))

    student.model.embed_tokens.weight.data = sd["model.embed_tokens.weight"].to(torch.float16)
    student.model.embed_tokens.weight.requires_grad_(False)
    student.model.norm.weight.data.copy_(sd["model.norm.weight"].float())
    if not getattr(cfg, "tie_word_embeddings", True) and "lm_head.weight" in sd:
        student.lm_head.weight.data = sd["lm_head.weight"].to(torch.float16)
        student.lm_head.weight.requires_grad_(False)

    proj_specs = [("self_attn.q_proj", d, d), ("self_attn.k_proj", kv_dim, d), ("self_attn.v_proj", kv_dim, d),
                  ("self_attn.o_proj", d, d), ("mlp.gate_proj", inter, d), ("mlp.up_proj", inter, d), ("mlp.down_proj", d, inter)]
    for l in range(int(cfg.num_hidden_layers)):
        blk = student.model.layers[l]
        blk.input_layernorm.weight.data.copy_(sd[f"model.layers.{l}.input_layernorm.weight"].float())
        blk.post_attention_layernorm.weight.data.copy_(sd[f"model.layers.{l}.post_attention_layernorm.weight"].float())
        for pn, out_f, in_f in proj_specs:
            pre = f"model.layers.{l}.{pn}"
            mod = FastPolishLUTLinear(
                sd[f"{pre}.codes"], sd[f"{pre}.codebooks"], sd[f"{pre}.inv_x_rms"],
                sd[f"{pre}.alpha_out"], sd.get(f"{pre}.bias", None), out_f, in_f, v_dim
            )
            parent, attr = pn.split(".")
            setattr(getattr(blk, parent), attr, mod)

    std_tr_txt, std_ev_txt = load_stdlib_split()
    std_tr = torch.tensor(tok.encode(std_tr_txt, add_special_tokens=False), dtype=torch.long)
    std_ev = torch.tensor(tok.encode(std_ev_txt, add_special_tokens=False), dtype=torch.long)
    wt_tr, wt_ev, fw_tr = load_corpora(tok)
    std_batches = make_batches(std_ev, 20, 192)
    wt_batches = make_batches(wt_ev, 20, 192)

    student.to(device)
    teacher.to(device)
    s0, w0 = eval_ppl(student, std_batches), eval_ppl(student, wt_batches)
    print(f"Resumed {args.ckpt} | Start Stdlib: {s0:.2f} | WT2: {w0:.2f} | Corpus: FW {len(fw_tr):,} + WT2 {len(wt_tr):,} + Std {len(std_tr):,}", flush=True)

    student.gradient_checkpointing_enable()
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))
    warmup = 15
    def lr_fn(s):
        if s < warmup: return (s + 1) / float(warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    # 45% FineWeb-Edu, 35% Stdlib, 20% WT2 train
    pools = [fw_tr, fw_tr, fw_tr, fw_tr, std_tr, std_tr, std_tr, wt_tr, wt_tr]
    t0 = time.time()
    student.train()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(args.accum):
            rows = []
            for _ in range(args.batch_size):
                pool = pools[random.randrange(len(pools))]
                st = random.randint(0, len(pool) - 257)
                rows.append(pool[st : st + 256])
            bx = torch.stack(rows, dim=0).to(device)
            with torch.inference_mode():
                tl = teacher(bx, use_cache=False).logits
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "mps")):
                sl = student(bx, use_cache=False).logits
            V = sl.size(-1)
            kl = F.kl_div(F.log_softmax(sl.float() / 1.5, -1).view(-1, V), F.softmax(tl.float() / 1.5, -1).view(-1, V), reduction="batchmean") * 2.25
            ce = F.cross_entropy(sl[:, :-1].float().reshape(-1, V), bx[:, 1:].reshape(-1))
            ((0.85 * kl + 0.15 * ce) / float(args.accum)).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        if step % 50 == 0 or step == args.steps:
            sp, wp = eval_ppl(student, std_batches), eval_ppl(student, wt_batches)
            student.train()
            print(f"  step {step:3d}/{args.steps} | Stdlib: {sp:6.2f} | WT2: {wp:6.2f} | {time.time()-t0:6.1f}s ({(time.time()-t0)/step:.2f}s/st)", flush=True)

    student.gradient_checkpointing_disable()
    out_sd = {}
    for k, v in student.state_dict().items():
        if k.endswith(".codes_i32"):
            out_sd[k[:-4]] = v.to(device="cpu", dtype=torch.uint8)
        else:
            out_sd[k] = v.cpu()
    torch.save({"teacher": teacher_id, "v_dim": v_dim, "n_cb": n_cb, "state_dict": out_sd}, args.save_ckpt)
    print(f"Saved -> {args.save_ckpt} (elapsed {time.time()-t0:.1f}s)")

if __name__ == "__main__":
    main()
