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


@torch.no_grad()
def quant_g32_int8_(w_param):
    W = w_param.data.float()
    V, d = W.shape
    wg = W.view(V, d // 32, 32)
    sc = (wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0).to(torch.float16).float()
    q = torch.clamp(torch.round(wg / sc), -128, 127)
    w_param.data.copy_((q * sc).view(V, d).to(w_param.dtype))


class LUTLinear(nn.Module):
    def __init__(self, codes_u8, cb, inv_x, a_out, bias, out_f, in_f, v_dim=8):
        super().__init__()
        self.out_f, self.in_f, self.v_dim = out_f, in_f, v_dim
        self.register_buffer("codes", codes_u8.to(torch.uint8).contiguous())
        self.codebooks = nn.Parameter(cb.float().clone())
        self.inv_x_rms = nn.Parameter(inv_x.float().clone())
        self.alpha_out = nn.Parameter(a_out.float().clone())
        self.bias = nn.Parameter(bias.float().clone()) if bias is not None else None

    def forward(self, x):
        dt = x.dtype
        C = self.codebooks.to(dt) if self.training else self.codebooks.to(torch.float16).to(dt)
        ix = self.inv_x_rms.to(dt) if self.training else self.inv_x_rms.to(torch.float16).to(dt)
        ao = self.alpha_out.to(dt) if self.training else self.alpha_out.to(torch.float16).to(dt)
        c0 = self.codes[0].to(torch.int32)
        c1 = self.codes[1].to(torch.int32)
        W = (C[0][c0] + C[1][c1]).view(self.out_f, self.in_f)
        y = F.linear(x * ix, W) * ao
        if self.bias is not None:
            y = y + self.bias.to(dt)
        return y


@torch.no_grad()
def fit_block_ldlq_lut(W_lin, X_list, damp_frac=0.50, v_dim=8, beam=8, iters=12, refine=4):
    W = W_lin.weight.data.float()
    out_f, in_f = W.shape
    nc = in_f // v_dim
    n_ent = 256

    # 1) Exact full Hessian H = (X^T X) / N
    H = torch.zeros(in_f, in_f, device=device, dtype=torch.float32)
    n_tok = 0
    for xc in X_list:
        xg = xc.to(device=device, dtype=torch.float32)
        H.addmm_(xg.t(), xg)
        n_tok += xg.shape[0]
    H.div_(float(max(n_tok, 1)))

    x_rms = H.diag().clamp(min=1e-8).sqrt().clamp(min=1e-4)
    inv_x = (1.0 / x_rms).to(torch.float16).float()
    W_wx = W / inv_x.clamp(min=1e-7).unsqueeze(0)
    a_out = W_wx.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-5)
    Wn = W_wx / a_out
    del W_wx

    H.mul_(inv_x.unsqueeze(0))
    H.mul_(inv_x.unsqueeze(1))
    H_cpu = H.cpu()
    del H

    # 2) Clean RVQ K-Means codebook fit on Wn
    vecs = Wn.reshape(-1, v_dim)
    M = vecs.shape[0]
    sub_n = min(M, 32768)
    sub_idx = torch.randperm(M, device=device)[:sub_n] if M > sub_n else None

    def assign_chunked(X_in, C):
        c2 = C.pow(2).sum(dim=1).unsqueeze(0)
        if X_in.shape[0] <= 32768:
            return (c2 - 2.0 * (X_in @ C.t())).argmin(dim=1)
        out_i = torch.empty(X_in.shape[0], dtype=torch.long, device=device)
        for s in range(0, X_in.shape[0], 32768):
            e = min(s + 32768, X_in.shape[0])
            out_i[s:e] = (c2 - 2.0 * (X_in[s:e] @ C.t())).argmin(dim=1)
        return out_i

    res = vecs.clone()
    recon = torch.zeros_like(vecs)
    cbs, codes_init = [], []
    for _ in range(2):
        r_fit = res[sub_idx] if sub_idx is not None else res
        C = r_fit[torch.randperm(r_fit.shape[0], device=device)[:n_ent]].clone()
        ones_f = torch.ones(r_fit.shape[0], 1, device=device)
        for _ in range(iters):
            idx = assign_chunked(r_fit, C)
            Cn = torch.zeros_like(C); cnt = torch.zeros(n_ent, 1, device=device)
            Cn.index_add_(0, idx, r_fit); cnt.index_add_(0, idx, ones_f)
            dead = cnt.squeeze(1) == 0; C = Cn / cnt.clamp(min=1.0)
            if dead.any():
                C[dead] = r_fit[torch.randperm(r_fit.shape[0], device=device)[:int(dead.sum().item())]]
        idx_f = assign_chunked(res, C)
        cbs.append(C); codes_init.append(idx_f); recon = recon + C[idx_f]; res = vecs - recon

    ones_m = torch.ones(M, 1, device=device)
    for _ in range(refine):
        for cb_i in range(2):
            other = recon - cbs[cb_i][codes_init[cb_i]]; tgt = vecs - other
            idx = assign_chunked(tgt, cbs[cb_i])
            Cn = torch.zeros_like(cbs[cb_i]); cnt = torch.zeros(n_ent, 1, device=device)
            Cn.index_add_(0, idx, tgt); cnt.index_add_(0, idx, ones_m)
            cbs[cb_i] = Cn / cnt.clamp(min=1.0); codes_init[cb_i] = idx
            recon = other + cbs[cb_i][idx]
    del res, recon, codes_init, vecs, ones_m

    # 3) Memory-tight Upper Cholesky-U of damped H_w^{-1} on CPU
    dm = H_cpu.diag().mean().clamp(min=1e-5).item()
    H_cpu.diagonal().add_(damp_frac * dm)
    try:
        L_h = torch.linalg.cholesky(H_cpu)
        del H_cpu
        H_inv = torch.cholesky_inverse(L_h)
        del L_h
    except RuntimeError:
        H_d64 = H_cpu.double()
        del H_cpu
        L_h = torch.linalg.cholesky(H_d64)
        del H_d64
        H_inv = torch.cholesky_inverse(L_h).float()
        del L_h
    H_inv = 0.5 * (H_inv + H_inv.t())
    try:
        U_cpu = torch.linalg.cholesky(H_inv).t().contiguous()
    except RuntimeError:
        H_inv.diagonal().add_(1e-4 * H_inv.diag().mean().clamp(min=1e-5))
        U_cpu = torch.linalg.cholesky(H_inv).t().contiguous()
    del H_inv

    I_v = torch.eye(v_dim, dtype=torch.float32)
    U_inv = [torch.linalg.solve_triangular(U_cpu[c*v_dim:(c+1)*v_dim, c*v_dim:(c+1)*v_dim], I_v, upper=True).to(device) for c in range(nc)]
    U_dev = U_cpu.to(device)
    del U_cpu

    # 4) Single-Pass FP16-Aware Exact Schur Beam-8 LDLQ
    C0 = cbs[0].to(torch.float16).float()
    C1 = cbs[1].to(torch.float16).float()
    W_cur = Wn.clone()
    i0_m = torch.empty(out_f, nc, dtype=torch.uint8, device=device)
    i1_m = torch.empty(out_f, nc, dtype=torch.uint8, device=device)

    for c in range(nc):
        s, e = c * v_dim, (c + 1) * v_dim
        w_blk = W_cur[:, s:e]
        Uci = U_inv[c]
        C0s = C0 @ Uci
        C1s = C1 @ Uci
        ws = w_blk @ Uci
        c0_2 = C0s.pow(2).sum(dim=1).unsqueeze(0)
        c1_2 = C1s.pow(2).sum(dim=1).view(1, 1, n_ent)

        cand0 = (c0_2 - 2.0 * (ws @ C0s.t())).topk(beam, dim=1, largest=False).indices
        rem = ws.unsqueeze(1) - C0s[cand0]
        best = (rem.pow(2).sum(dim=-1, keepdim=True) + c1_2 - 2.0 * torch.matmul(rem, C1s.t())).view(out_f, -1).argmin(dim=1)
        ci1 = best % n_ent
        ci0 = cand0.gather(1, (best // n_ent).unsqueeze(1)).squeeze(1)

        i0_m[:, c] = ci0.to(torch.uint8)
        i1_m[:, c] = ci1.to(torch.uint8)
        if c + 1 < nc:
            q_blk = C0[ci0] + C1[ci1]
            W_cur[:, e:].addmm_((w_blk - q_blk) @ Uci, U_dev[s:e, e:], alpha=-1.0)

    codes_u8 = torch.stack([i0_m, i1_m], dim=0)
    cb_stack = torch.stack([C0, C1], dim=0)
    bias = W_lin.bias.data if W_lin.bias is not None else None
    del U_dev, U_inv, W_cur, Wn
    return LUTLinear(codes_u8, cb_stack, inv_x, a_out.squeeze(1), bias, out_f, in_f, v_dim=v_dim)


def move_obj(obj, dev):
    if torch.is_tensor(obj): return obj.to(dev)
    if isinstance(obj, tuple): return tuple(move_obj(x, dev) for x in obj)
    if isinstance(obj, list): return [move_obj(x, dev) for x in obj]
    if isinstance(obj, dict): return {k: move_obj(v, dev) for k, v in obj.items()}
    return obj


def run_block(blk, h, kw):
    out = blk(h, **kw)
    return out[0] if isinstance(out, tuple) else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--cal_per_src", type=int, default=16, help="16 WT2 + 16 Stdlib = 8,192 cal tok")
    ap.add_argument("--save_ckpt", default="/Users/vamsiy/Documents/GitHub/test_speed/flash3b_qwen3b_v32_pure_ldlq.pt")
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
    cal_batches = make_batches(wt_tr, args.cal_per_src, 256) + make_batches(std_tr, args.cal_per_src, 256)

    print(f"Device: {device} | Teacher: {args.teacher} | TileLUT v3.2 In-Place Cholesky-U LDLQ (V=8, 2.02 b/w)", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.float16).to(device)
    model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    print(f"Teacher FP16 | Stdlib: {eval_ppl(model, std_batches):6.2f} | WT2: {eval_ppl(model, wt_batches):6.2f}", flush=True)

    # Capture layer-0 inputs & rotary kwargs before moving model to CPU
    t_inps, layer_kws = [], []
    class CatchStop(Exception): pass
    def catch_pre(mod, mod_args, mod_kwargs):
        t_inps.append(mod_args[0].detach().to(device="cpu", dtype=torch.float16))
        layer_kws.append({k: move_obj(v, "cpu") for k, v in mod_kwargs.items() if k not in ("past_key_values", "past_key_value")})
        raise CatchStop()

    hk = model.model.layers[0].register_forward_pre_hook(catch_pre, with_kwargs=True)
    with torch.no_grad():
        for bx in cal_batches:
            try:
                _ = model(bx.to(device), use_cache=False)
            except CatchStop:
                pass
    hk.remove()

    model.to("cpu")
    if device == "mps": torch.mps.empty_cache()
    gc.collect()

    # Quantize embeddings in-place AFTER layer-0 capture
    quant_g32_int8_(model.model.embed_tokens.weight)
    if not getattr(model.config, "tie_word_embeddings", True):
        quant_g32_int8_(model.lm_head.weight)
    model.model.norm.weight.data = model.model.norm.weight.data.float()

    s_inps = [x.clone() for x in t_inps]
    n_layers = int(model.config.num_hidden_layers)
    proj_specs = [
        ("self_attn.q_proj", 0.50), ("self_attn.k_proj", 0.50),
        ("self_attn.v_proj", 0.50), ("self_attn.o_proj", 0.35),
        ("mlp.gate_proj",    0.50), ("mlp.up_proj",    0.50),
        ("mlp.down_proj",    0.75),
    ]

    print(f"\n--- Stage 1: Single-Model In-Place Adaptive Cholesky-U LDLQ ({n_layers}L, {len(cal_batches)*256} cal tok) ---", flush=True)
    t_s1 = time.time()
    for l in range(n_layers):
        tl0 = time.time()
        blk = model.model.layers[l].to(device)

        # 1) Exact FP16 teacher outputs on t_inps
        t_outs = []
        with torch.no_grad():
            for i in range(len(t_inps)):
                t_outs.append(run_block(blk, t_inps[i].to(device), move_obj(layer_kws[i], device)).detach().to(device="cpu", dtype=torch.float16))

        # 2) Capture projection inputs on s_inps using the same unquantized FP16 block
        proj_xs = {pn: [] for pn, _ in proj_specs}
        hs = []
        for pn, _ in proj_specs:
            mod = getattr(getattr(blk, pn.split(".")[0]), pn.split(".")[1])
            hs.append(mod.register_forward_hook(lambda m, inp, out, k=pn: proj_xs[k].append(inp[0].detach().to(device="cpu", dtype=torch.float16).reshape(-1, inp[0].shape[-1]))))
        with torch.no_grad():
            for i in range(len(s_inps)):
                _ = run_block(blk, s_inps[i].to(device), move_obj(layer_kws[i], device))
        for h in hs: h.remove()

        blk.input_layernorm.weight.data = blk.input_layernorm.weight.data.float()
        blk.post_attention_layernorm.weight.data = blk.post_attention_layernorm.weight.data.float()

        # 3) Quantize all 7 projections in-place
        for pn, df in proj_specs:
            parent_n, attr_n = pn.split(".")
            parent = getattr(blk, parent_n)
            q_mod = fit_block_ldlq_lut(getattr(parent, attr_n), proj_xs[pn], damp_frac=df, v_dim=8, beam=8)
            setattr(parent, attr_n, q_mod)
            proj_xs[pn].clear()

        # 4) Measure block RelMSE & advance student activations
        new_s = []
        num, den = 0.0, 0.0
        blk.eval()
        with torch.no_grad():
            for i in range(len(s_inps)):
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device in ("mps", "cuda"))):
                    yp = run_block(blk, s_inps[i].to(device), move_obj(layer_kws[i], device))
                yt = t_outs[i].to(device).float()
                num += (yp.float() - yt).pow(2).sum().item(); den += yt.pow(2).sum().item()
                new_s.append(yp.detach().to(device="cpu", dtype=torch.float16))
        rel_mse = num / max(den, 1e-8) * 100.0

        s_inps, t_inps = new_s, t_outs
        blk.to("cpu")
        if device == "mps": torch.mps.empty_cache()
        if l % 4 == 0: gc.collect()
        if l % 4 == 0 or l in (1, n_layers - 2, n_layers - 1):
            print(f"  L{l:02d}/{n_layers-1} | RelMSE: {rel_mse:5.2f}% | {time.time()-tl0:4.1f}s (tot {time.time()-t_s1:5.1f}s)", flush=True)

    del s_inps, t_inps, layer_kws
    gc.collect()
    model.to(device)
    sp, wp = eval_ppl(model, std_batches), eval_ppl(model, wt_batches)
    print(f"\n[Stage 1 Done | {time.time()-t_s1:.1f}s] {args.teacher} Pure LDLQ | Stdlib: {sp:6.2f} | WT2: {wp:6.2f}", flush=True)

    print("\n--- Live Greedy Sample (Stage-1 Pure LDLQ, 2.02 b/w) ---")
    model.eval()
    for tag, prompt in [
        ("CODE", "def parse_config(path, defaults=None):\n    "),
        ("ENG ", "The theory of general relativity describes gravity as"),
    ]:
        ids = tok.encode(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            for _ in range(45):
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device in ("mps", "cuda"))):
                    logits = model(ids, use_cache=False).logits[:, -1, :].float()
                ids = torch.cat([ids, logits.argmax(dim=-1, keepdim=True)], dim=1)
        print(f"[{tag}]: {tok.decode(ids[0]).replace(chr(10), ' ')}")

    out_sd = {
        k: (v.to(device="cpu", dtype=torch.uint8) if k.endswith(".codes") else v.cpu())
        for k, v in model.state_dict().items()
    }
    torch.save({"teacher": args.teacher, "v_dim": 8, "n_cb": 2, "state_dict": out_sd}, args.save_ckpt)
    print(f"Saved -> {args.save_ckpt}", flush=True)


if __name__ == "__main__":
    main()
