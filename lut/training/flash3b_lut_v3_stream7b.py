import argparse
import gc
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RotaryEmbedding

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
def quant_g32_int8_tensor(W_t):
    W = W_t.float()
    V, d = W.shape
    wg = W.view(V, d // 32, 32)
    sc = (wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0).to(torch.float16).float()
    q = torch.clamp(torch.round(wg / sc), -128, 127)
    return (q * sc).view(V, d).to(torch.float16)


class SafetensorsLoader:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        idx_file = model_dir / "model.safetensors.index.json"
        self.weight_map = json.loads(idx_file.read_text())["weight_map"] if idx_file.exists() else None
        self.handles = {}

    def get(self, name: str):
        shard = self.weight_map[name] if self.weight_map is not None else "model.safetensors"
        if shard not in self.handles:
            self.handles[shard] = safe_open(str(self.model_dir / shard), framework="pt", device="cpu")
        return self.handles[shard].get_tensor(name)

    def has(self, name: str):
        if self.weight_map is not None:
            return name in self.weight_map
        if "model.safetensors" not in self.handles:
            self.handles["model.safetensors"] = safe_open(str(self.model_dir / "model.safetensors"), framework="pt", device="cpu")
        return name in self.handles["model.safetensors"].keys()

    def close(self):
        self.handles.clear()


class LUTLinear(nn.Module):
    def __init__(self, codes_u8, cb, inv_x, a_out, bias, out_f, in_f, v_dim=8):
        super().__init__()
        self.out_f, self.in_f, self.v_dim = out_f, in_f, v_dim
        self.register_buffer("codes", codes_u8.to(torch.uint8).contiguous())
        self.register_buffer("codebooks", cb.to(torch.float16).contiguous())
        self.register_buffer("inv_x_rms", inv_x.to(torch.float16).contiguous())
        self.register_buffer("alpha_out", a_out.to(torch.float16).contiguous())
        self.register_buffer("bias", bias.float().contiguous() if bias is not None else None)

    def forward(self, x):
        dt = x.dtype
        C, ix, ao = self.codebooks.to(dt), self.inv_x_rms.to(dt), self.alpha_out.to(dt)
        c0 = self.codes[0].to(torch.int32)
        c1 = self.codes[1].to(torch.int32)
        W = (C[0][c0] + C[1][c1]).view(self.out_f, self.in_f)
        y = F.linear(x * ix, W) * ao
        return y + self.bias.to(dt) if self.bias is not None else y


@torch.no_grad()
def prepare_hessian_factor(H_dev, n_tok, damp_frac, v_dim=8):
    # Exact reverse-order Cholesky: U = flip(solve_triangular(cholesky(flip(H)), I))
    # Cuts 3 O(N^3) ops to 1.5 ops with identical U^T U = H^{-1}, plus bulletproof NaN/damping guards!
    in_f = H_dev.shape[0]
    nc = in_f // v_dim
    H_dev.div_(float(max(n_tok, 1)))
    if not torch.isfinite(H_dev).all():
        print("  [warn] non-finite entries in H; sanitizing with nan_to_num", flush=True)
        torch.nan_to_num_(H_dev, nan=0.0, posinf=0.0, neginf=0.0)

    x_rms = H_dev.diag().clamp(min=1e-8).sqrt().clamp(min=1e-4)
    inv_x = (1.0 / x_rms).clamp(min=1e-4, max=65504.0).to(torch.float16).float()

    H_dev.mul_(inv_x.unsqueeze(0))
    H_dev.mul_(inv_x.unsqueeze(1))
    H_cpu = H_dev.cpu()
    del H_dev
    if device == "mps":
        torch.mps.empty_cache()

    H_cpu = 0.5 * (H_cpu + H_cpu.t())
    dm = max(float(H_cpu.diag().mean().item()), 1e-4)
    if not math.isfinite(dm):
        dm = 1.0

    # Reverse-order Cholesky with escalating damping fallback (cannot crash)
    H_rev = H_cpu.flip(0, 1).contiguous()
    del H_cpu
    L_rev = None
    prev_add = 0.0
    for df in (damp_frac, max(damp_frac * 2.0, 1.0), 2.5, 10.0):
        delta = df * dm - prev_add
        if delta > 0:
            H_rev.diagonal().add_(delta)
            prev_add = df * dm
        try:
            L_rev = torch.linalg.cholesky(H_rev)
            break
        except RuntimeError:
            continue

    if L_rev is None:
        print("  [warn] Cholesky fell back to diagonal identity", flush=True)
        del H_rev
        U_cpu = torch.eye(in_f, dtype=torch.float32)
    else:
        del H_rev
        L_rev_inv = torch.linalg.solve_triangular(L_rev, torch.eye(in_f, dtype=torch.float32), upper=False)
        del L_rev
        U_cpu = L_rev_inv.flip(0, 1).contiguous()
        del L_rev_inv

    I_v = torch.eye(v_dim, dtype=torch.float32)
    U_inv = [
        torch.linalg.solve_triangular(U_cpu[c*v_dim:(c+1)*v_dim, c*v_dim:(c+1)*v_dim], I_v, upper=True).to(device)
        for c in range(nc)
    ]
    U_dev = U_cpu.to(device)
    del U_cpu
    return inv_x, U_dev, U_inv


@torch.no_grad()
def quantize_with_factor(W_lin, inv_x, U_dev, U_inv, v_dim=8, beam=8, iters=12, refine=4):
    W = W_lin.weight.data.float()
    out_f, in_f = W.shape
    nc = in_f // v_dim
    n_ent = 256

    W_wx = W / inv_x.clamp(min=1e-4).unsqueeze(0)
    a_out = W_wx.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-5, max=65504.0)
    Wn = W_wx / a_out
    del W_wx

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
    del W_cur, Wn
    return LUTLinear(codes_u8, cb_stack, inv_x, a_out.squeeze(1), bias, out_f, in_f, v_dim=v_dim)


def run_layer(blk, h, causal_mask, pos_ids, pos_emb):
    out = blk(h, attention_mask=causal_mask, position_ids=pos_ids, position_embeddings=pos_emb)
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def eval_ppl_meta_student(teacher_id, sd, std_batches, wt_batches):
    cfg = AutoConfig.from_pretrained(teacher_id)
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)
    rot_cls = type(model.model.rotary_emb)
    try: model.model.rotary_emb = rot_cls(config=cfg)
    except TypeError: model.model.rotary_emb = rot_cls(cfg)

    wte = sd["model.embed_tokens.weight"].to(torch.bfloat16)
    model.model.embed_tokens = nn.Embedding.from_pretrained(wte, freeze=True)
    model.model.norm.weight = nn.Parameter(sd["model.norm.weight"].to(torch.bfloat16), requires_grad=False)
    lm_lin = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
    if not getattr(cfg, "tie_word_embeddings", True) and "lm_head.weight" in sd:
        lm_lin.weight = nn.Parameter(sd["lm_head.weight"].to(torch.bfloat16), requires_grad=False)
    else:
        lm_lin.weight = nn.Parameter(wte, requires_grad=False)
    model.lm_head = lm_lin

    projs = [
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
    ]
    for l in range(int(cfg.num_hidden_layers)):
        blk = model.model.layers[l]
        blk.input_layernorm.weight = nn.Parameter(sd[f"model.layers.{l}.input_layernorm.weight"].to(torch.bfloat16), requires_grad=False)
        blk.post_attention_layernorm.weight = nn.Parameter(sd[f"model.layers.{l}.post_attention_layernorm.weight"].to(torch.bfloat16), requires_grad=False)
        for pn in projs:
            par = getattr(blk, pn.split(".")[0]); an = pn.split(".")[1]
            lin = getattr(par, an); pref = f"model.layers.{l}.{pn}"
            setattr(par, an, LUTLinear(
                sd[f"{pref}.codes"], sd[f"{pref}.codebooks"], sd[f"{pref}.inv_x_rms"],
                sd[f"{pref}.alpha_out"], sd.get(f"{pref}.bias", None),
                lin.out_features, lin.in_features, v_dim=8,
            ))

    model.to(device).eval()
    def eval_one(batches):
        tot = 0.0
        for bx in batches:
            bx = bx.to(device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device in ("mps", "cuda"))):
                out = model(bx, use_cache=False).logits
            tot += F.cross_entropy(out[:, :-1].float().reshape(-1, out.size(-1)), bx[:, 1:].reshape(-1)).item()
        return math.exp(min(tot / len(batches), 20.0))

    sp, wp = eval_one(std_batches), eval_one(wt_batches)
    return model, sp, wp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--save_ckpt", default="/Users/vamsiy/Documents/GitHub/test_speed/flash3b_qwen7b_v32_pure_ldlq.pt")
    ap.add_argument("--layer_dir", default="/Users/vamsiy/Documents/GitHub/test_speed/qwen7b_layers_cache")
    args = ap.parse_args()

    cache_dir = Path(args.layer_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device} | BF16 + SDPA Reverse-Cholesky Disk-Streamed LDLQ for {args.teacher} (V=8, 2.02 b/w)", flush=True)
    model_dir = Path(snapshot_download(
        repo_id=args.teacher,
        allow_patterns=["config.json", "tokenizer*", "vocab.json", "merges.txt", "*.safetensors", "*.safetensors.index.json"],
    ))
    cfg = AutoConfig.from_pretrained(str(model_dir))
    cfg._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    loader = SafetensorsLoader(model_dir)

    std_tr_txt, std_ev_txt = load_stdlib_split()
    std_tr = torch.tensor(tok.encode(std_tr_txt, add_special_tokens=False), dtype=torch.long)
    std_ev = torch.tensor(tok.encode(std_ev_txt, add_special_tokens=False), dtype=torch.long)
    ds_wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    wt_tr = torch.tensor(tok.encode("\n".join(x for x in ds_wt["train"]["text"] if x.strip())[:800_000], add_special_tokens=False), dtype=torch.long)
    wt_ev = torch.tensor(tok.encode("\n".join(x for x in ds_wt["validation"]["text"] if x.strip()), add_special_tokens=False), dtype=torch.long)

    mmlu_batches = []
    try:
        ds_m = load_dataset("cais/mmlu", "all", split="auxiliary_train[:400]")
        m_txt = "\n\n".join(f"Question: {x['question']}\nA. {x['choices'][0]}\nB. {x['choices'][1]}\nC. {x['choices'][2]}\nD. {x['choices'][3]}" for x in ds_m)
        m_ids = torch.tensor(tok.encode(m_txt, add_special_tokens=False), dtype=torch.long)
        mmlu_batches = make_batches(m_ids, 8, 256)
    except Exception:
        pass

    cal_batches = (make_batches(wt_tr, 12, 256) + make_batches(std_tr, 12, 256) + mmlu_batches) if len(mmlu_batches) == 8 else (make_batches(wt_tr, 16, 256) + make_batches(std_tr, 16, 256))
    std_batches = make_batches(std_ev, 20, 192)
    wt_batches = make_batches(wt_ev, 20, 192)

    out_sd = {}
    wte_raw = loader.get("model.embed_tokens.weight")
    out_sd["model.embed_tokens.weight"] = quant_g32_int8_tensor(wte_raw)
    out_sd["model.norm.weight"] = loader.get("model.norm.weight").float()
    if not getattr(cfg, "tie_word_embeddings", True) and loader.has("lm_head.weight"):
        out_sd["lm_head.weight"] = quant_g32_int8_tensor(loader.get("lm_head.weight"))

    n_layers = int(cfg.num_hidden_layers)
    d = int(cfg.hidden_size)
    inter = int(cfg.intermediate_size)
    seq_len = 256

    # Check if we can resume from cached layers!
    s_inps_path = cache_dir / "s_inps.pt"
    start_layer = 0
    for l in range(n_layers):
        if (cache_dir / f"L{l:02d}.pt").exists():
            start_layer = l + 1
        else:
            break

    if start_layer > 0 and s_inps_path.exists():
        print(f"Resuming from layer L{start_layer:02d}/{n_layers-1} ({start_layer} layers loaded from {cache_dir})", flush=True)
        for l in range(start_layer):
            out_sd.update(torch.load(cache_dir / f"L{l:02d}.pt", map_location="cpu", weights_only=False))
        s_inps = torch.load(s_inps_path, map_location="cpu", weights_only=False)
    else:
        start_layer = 0
        s_inps = [F.embedding(bx, wte_raw.to(torch.bfloat16)).contiguous() for bx in cal_batches]
    del wte_raw
    gc.collect()

    try: rotary_emb = Qwen2RotaryEmbedding(config=cfg).to(device)
    except TypeError: rotary_emb = Qwen2RotaryEmbedding(cfg).to(device)
    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    pos_emb = rotary_emb(s_inps[0].to(device), pos_ids)
    causal_mask = torch.triu(torch.full((1, 1, seq_len, seq_len), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16, device=device), diagonal=1)

    proj_names = [
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
    ]

    print(f"\n--- Streaming L{start_layer:02d}..L{n_layers-1} in Native BF16 + SDPA ({len(cal_batches)*256} cal tok | d={d}, inter={inter}) ---", flush=True)
    t_s1 = time.time()

    for l in range(start_layer, n_layers):
        tl0 = time.time()
        blk = Qwen2DecoderLayer(cfg, layer_idx=l).to(dtype=torch.bfloat16)
        pref = f"model.layers.{l}"
        blk.input_layernorm.weight.data.copy_(loader.get(f"{pref}.input_layernorm.weight").to(torch.bfloat16))
        blk.post_attention_layernorm.weight.data.copy_(loader.get(f"{pref}.post_attention_layernorm.weight").to(torch.bfloat16))
        for pn in proj_names:
            lin = getattr(getattr(blk, pn.split(".")[0]), pn.split(".")[1])
            lin.weight.data.copy_(loader.get(f"{pref}.{pn}.weight").to(torch.bfloat16))
            if lin.bias is not None and loader.has(f"{pref}.{pn}.bias"):
                lin.bias.data.copy_(loader.get(f"{pref}.{pn}.bias").to(torch.bfloat16))
        blk.to(device).eval()

        # Pass 1: Accumulate 4 shared Hessians ONLINE in FP32 + exact BF16 reference outputs
        H_attn = torch.zeros(d, d, device=device, dtype=torch.float32)
        H_o    = torch.zeros(d, d, device=device, dtype=torch.float32)
        H_mlp  = torch.zeros(d, d, device=device, dtype=torch.float32)
        H_down = torch.zeros(inter, inter, device=device, dtype=torch.float32)
        n_tok = 0

        def mk_hook(H_mat):
            def _h(m, inp, out):
                x2 = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                H_mat.addmm_(x2.t(), x2)
            return _h

        hooks = [
            blk.self_attn.q_proj.register_forward_hook(mk_hook(H_attn)),
            blk.self_attn.o_proj.register_forward_hook(mk_hook(H_o)),
            blk.mlp.gate_proj.register_forward_hook(mk_hook(H_mlp)),
            blk.mlp.down_proj.register_forward_hook(mk_hook(H_down)),
        ]
        bf16_outs = []
        with torch.no_grad():
            for x_cpu in s_inps:
                y = run_layer(blk, x_cpu.to(device), causal_mask, pos_ids, pos_emb)
                bf16_outs.append(y.detach().to(device="cpu", dtype=torch.bfloat16))
                n_tok += x_cpu.shape[1]
        for h in hooks: h.remove()

        # Pass 2: Reverse-Cholesky 4 Hessians & quantize all 7 projections in-place
        ix_a, U_a, Uinv_a = prepare_hessian_factor(H_attn, n_tok, damp_frac=0.50)
        del H_attn
        for an in ("q_proj", "k_proj", "v_proj"):
            setattr(blk.self_attn, an, quantize_with_factor(getattr(blk.self_attn, an), ix_a, U_a, Uinv_a))
        del ix_a, U_a, Uinv_a

        ix_o, U_o, Uinv_o = prepare_hessian_factor(H_o, n_tok, damp_frac=0.35)
        del H_o
        blk.self_attn.o_proj = quantize_with_factor(blk.self_attn.o_proj, ix_o, U_o, Uinv_o)
        del ix_o, U_o, Uinv_o

        ix_m, U_m, Uinv_m = prepare_hessian_factor(H_mlp, n_tok, damp_frac=0.50)
        del H_mlp
        for an in ("gate_proj", "up_proj"):
            setattr(blk.mlp, an, quantize_with_factor(getattr(blk.mlp, an), ix_m, U_m, Uinv_m))
        del ix_m, U_m, Uinv_m

        ix_d, U_d, Uinv_d = prepare_hessian_factor(H_down, n_tok, damp_frac=0.75)
        del H_down
        blk.mlp.down_proj = quantize_with_factor(blk.mlp.down_proj, ix_d, U_d, Uinv_d)
        del ix_d, U_d, Uinv_d
        if device == "mps": torch.mps.empty_cache()

        # Pass 3: Advance quantized hidden states & measure true Delta RelMSE (||dq - dt|| / ||dt||)
        new_s = []
        num, den, max_h = 0.0, 0.0, 0.0
        with torch.no_grad():
            for i, x_cpu in enumerate(s_inps):
                xg = x_cpu.to(device)
                yp = run_layer(blk, xg, causal_mask, pos_ids, pos_emb)
                yt = bf16_outs[i].to(device).float()
                dt_ref = yt - xg.float()
                num += (yp.float() - yt).pow(2).sum().item()
                den += dt_ref.pow(2).sum().item()
                max_h = max(max_h, float(yp.abs().max().item()))
                new_s.append(yp.detach().to(device="cpu", dtype=torch.bfloat16))
        delta_mse = num / max(den, 1e-8) * 100.0
        s_inps = new_s
        del bf16_outs

        # Save layer checkpoint to disk immediately (100% resumable!)
        layer_sd = {
            f"{pref}.input_layernorm.weight": blk.input_layernorm.weight.detach().float().cpu(),
            f"{pref}.post_attention_layernorm.weight": blk.post_attention_layernorm.weight.detach().float().cpu(),
        }
        for pn in proj_names:
            qm = getattr(getattr(blk, pn.split(".")[0]), pn.split(".")[1])
            layer_sd[f"{pref}.{pn}.codes"] = qm.codes.detach().to(device="cpu", dtype=torch.uint8)
            layer_sd[f"{pref}.{pn}.codebooks"] = qm.codebooks.detach().to(device="cpu", dtype=torch.float16)
            layer_sd[f"{pref}.{pn}.inv_x_rms"] = qm.inv_x_rms.detach().to(device="cpu", dtype=torch.float16)
            layer_sd[f"{pref}.{pn}.alpha_out"] = qm.alpha_out.detach().to(device="cpu", dtype=torch.float16)
            if qm.bias is not None:
                layer_sd[f"{pref}.{pn}.bias"] = qm.bias.detach().float().cpu()

        torch.save(layer_sd, cache_dir / f"L{l:02d}.pt")
        torch.save(s_inps, s_inps_path)
        out_sd.update(layer_sd)

        del blk, layer_sd
        if device == "mps": torch.mps.empty_cache()
        gc.collect()
        done_now = l - start_layer + 1
        elapsed = time.time() - t_s1
        eta = elapsed / done_now * (n_layers - l - 1)
        print(f"  L{l:02d}/{n_layers-1} | DeltaRelMSE: {delta_mse:5.2f}% | max|h|={max_h:7.1f} | {time.time()-tl0:5.1f}s | tot {elapsed/60:4.1f}m | ETA {eta/60:4.1f}m", flush=True)

    loader.close()
    del s_inps, pos_emb, causal_mask, rotary_emb
    gc.collect()

    torch.save({"teacher": args.teacher, "v_dim": 8, "n_cb": 2, "state_dict": out_sd}, args.save_ckpt)
    print(f"\nSaved -> {args.save_ckpt} ({os.path.getsize(args.save_ckpt)/1e9:.2f} GB) in {(time.time()-t_s1)/60:.1f}m", flush=True)

    model, sp, wp = eval_ppl_meta_student(args.teacher, out_sd, std_batches, wt_batches)
    print(f"[Stage 1 Done] {args.teacher} Pure LDLQ (2.02 b/w, 0 backprop) | Stdlib: {sp:6.2f} | WT2: {wp:6.2f}", flush=True)

    print("\n--- Live Greedy Sample (Qwen2.5-7B Pure LDLQ Stage 1, 2.02 b/w) ---")
    for tag, prompt in [
        ("CODE", "def parse_config(path, defaults=None):\n    "),
        ("ENG ", "The theory of general relativity describes gravity as"),
    ]:
        ids = tok.encode(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            for _ in range(50):
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device in ("mps", "cuda"))):
                    logits = model(ids, use_cache=False).logits[:, -1, :].float()
                ids = torch.cat([ids, logits.argmax(dim=-1, keepdim=True)], dim=1)
        print(f"[{tag}]: {tok.decode(ids[0]).replace(chr(10), ' ')}")


if __name__ == "__main__":
    main()
