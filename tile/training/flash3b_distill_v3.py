import argparse
import math
import os
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer  # pyright: ignore[reportMissingImports]

device = (
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
torch.manual_seed(42)

def detect_amp_dtype():
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device == "mps":
        try:
            a = torch.randn(32, 32, device="mps", dtype=torch.bfloat16)
            _ = (a @ a).float().sum().item()
            return torch.bfloat16
        except Exception:
            return torch.float32
    return torch.float32

AMP_DTYPE = detect_amp_dtype()

# --- 1. Multi-Domain Corpus: FineWeb-Edu (Streaming) w/ WikiText-2 Fallback + Python Stdlib ---
def load_stdlib_split(max_train_chars=6_000_000, eval_chars=180_000):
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

def load_english_stream(tokenizer, target_train_tokens=3_000_000, eval_tokens=100_000):
    try:
        from datasets import load_dataset  # pyright: ignore[reportMissingImports]
        print("Streaming HuggingFaceFW/fineweb-edu (sample-10BT)...", flush=True)
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        tr_ids, ev_ids = [], []
        for row in ds:
            txt = row.get("text", "")
            if len(txt) < 200:
                continue
            toks = tokenizer.encode(txt, add_special_tokens=False)
            if len(ev_ids) < eval_tokens:
                ev_ids.extend(toks)
            elif len(tr_ids) < target_train_tokens:
                tr_ids.extend(toks)
            else:
                break
        if len(ev_ids) >= 24 * 192 and len(tr_ids) >= 100_000:
            return torch.tensor(tr_ids, dtype=torch.long), torch.tensor(ev_ids, dtype=torch.long), "FineWeb-Edu"
    except Exception as e:
        print(f"FineWeb-Edu stream unavailable ({e}); falling back to WikiText-2...", flush=True)
    try:
        from datasets import load_dataset  # pyright: ignore[reportMissingImports]
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
        tr_t = "\n".join(x for x in ds["train"]["text"] if x.strip())
        va_t = "\n".join(x for x in ds["validation"]["text"] if x.strip())
        return encode_chunked(tokenizer, tr_t), encode_chunked(tokenizer, va_t), "WikiText-2"
    except Exception:
        return None, None, "None"

def encode_chunked(tokenizer, text, chunk_chars=200_000):
    ids = []
    for i in range(0, len(text), chunk_chars):
        ids.extend(tokenizer.encode(text[i : i + chunk_chars], add_special_tokens=False))
    return torch.tensor(ids, dtype=torch.long)

def make_eval_batches(ids, n_seqs=24, seq_len=192):
    assert len(ids) >= n_seqs * seq_len
    return [ids[i * seq_len : (i + 1) * seq_len].unsqueeze(0) for i in range(n_seqs)]

def sample_train_batch(pools, batch_size, seq_len):
    rows = []
    for _ in range(batch_size):
        pool = pools[random.randrange(len(pools))]
        st = random.randint(0, len(pool) - seq_len - 1)
        rows.append(pool[st : st + seq_len])
    return torch.stack(rows, dim=0).to(device)

# --- 2. Flash3b Building Blocks (RMSNorm, ActiveRMSNorm, RoPE, 7-Proj Basis, SwiGLU Router) ---
def quantize_int4_clipped(w, training=True, clip_sigma=2.7):
    w_f = w.float()
    rms = w_f.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
    max_abs = w_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    sc = (torch.minimum(max_abs, clip_sigma * rms) / 7.0).clamp(min=1e-4).to(torch.float16).float()
    q = torch.clamp(torch.round(w_f / sc), -8.0, 7.0)
    w_q = (q * sc).to(w.dtype)
    return w + (w_q - w).detach() if training else w_q

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt().to(x.dtype) * self.weight.to(x.dtype)

class ActiveRMSNorm(nn.Module):
    def __init__(self, full_dim, active_dim, eps=1e-5):
        super().__init__()
        self.active_dim = float(active_dim)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(full_dim))

    def forward(self, x):
        rms = (x.float().pow(2).sum(dim=-1, keepdim=True) / self.active_dim).add(self.eps).rsqrt().to(x.dtype)
        return x * rms * self.weight.to(x.dtype)

def apply_rope(x, cos, sin):
    # x: (B, n_heads, T, head_dim)
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin

class PerProjBasisBank(nn.Module):
    def __init__(self, n_layers, n_projs=7, k_basis=32, tile_size=32):
        super().__init__()
        self.k_basis, self.tile_size = k_basis, tile_size
        b = torch.empty(n_layers, n_projs, k_basis, tile_size * tile_size)
        for l in range(n_layers):
            for p in range(n_projs):
                nn.init.orthogonal_(b[l, p])
        self.bases = nn.Parameter(b)

    def proj_basis_flat(self, l, p, fp16_eval=False):
        B = F.normalize(self.bases[l, p].float(), dim=-1) * math.sqrt(self.tile_size)
        return B.to(torch.float16).float() if fp16_eval else B

class Flash3bLinear(nn.Module):
    def __init__(self, in_f, out_f, k_basis=32, tile_size=32, has_bias=False, active_frac=1.0):
        super().__init__()
        assert in_f % tile_size == 0 and out_f % tile_size == 0, f"Shape ({out_f},{in_f}) not divisible by 32"
        self.in_f, self.out_f, self.k_basis, self.tile_size = in_f, out_f, k_basis, tile_size
        self.n_tc, self.n_tr = in_f // tile_size, out_f // tile_size
        eff_tc = max(1.0, self.n_tc * active_frac)
        self.seeds = nn.Parameter(torch.randn(self.n_tr, self.n_tc, k_basis) / math.sqrt(eff_tc * k_basis))
        self.gain = nn.Parameter(torch.ones(1))
        self.bias = nn.Parameter(torch.zeros(out_f)) if has_bias else None

    def forward(self, x, B_flat, use_qat=True):
        T, K = self.tile_size, self.k_basis
        eff = self.seeds * self.gain
        qs = quantize_int4_clipped(eff, training=self.training) if use_qat else eff
        W = (qs.reshape(-1, K).to(x.dtype) @ B_flat.to(x.dtype)).view(self.n_tr, self.n_tc, T, T).permute(0, 2, 1, 3).contiguous().view(self.out_f, self.in_f)
        return F.linear(x, W, self.bias.to(x.dtype) if self.bias is not None else None)

    def seed_bytes(self):
        return self.n_tr * self.n_tc * (self.k_basis // 2 + 2)

class TileRouterV4(nn.Module):
    def __init__(self, d, n_sparse_layers, n_tiles, n_shared, k_routed, bottleneck=32):
        super().__init__()
        self.n_tiles, self.n_shared, self.n_routed, self.k_routed = n_tiles, n_shared, n_tiles - n_shared, k_routed
        self.routed_scale = 1.15 if (k_routed / float(self.n_routed)) < 0.15 else 1.25
        self.down = nn.Linear(d, bottleneck, bias=False)
        self.ln = nn.LayerNorm(bottleneck)
        self.layer_code = nn.Parameter(torch.randn(n_sparse_layers, bottleneck) * 0.2)
        self.up = nn.ModuleList([nn.Linear(bottleneck, n_tiles, bias=True) for _ in range(n_sparse_layers)])
        for u in self.up:
            nn.init.normal_(u.weight, std=0.25); nn.init.zeros_(u.bias)
        self.register_buffer("bias", torch.zeros(n_sparse_layers, self.n_routed))
        self.register_buffer("load_ema", torch.full((n_sparse_layers, self.n_routed), k_routed / float(self.n_routed)))
        self.recording = False
        self._accum_load = [None] * n_sparse_layers
        self._accum_cnt = [0] * n_sparse_layers

    def route(self, h, sparse_idx):
        z = F.silu(self.ln(self.down(h) + self.layer_code[sparse_idx].to(h.dtype)))
        logits = self.up[sparse_idx](z)
        z_loss = logits.float().pow(2).mean()
        shared_p = torch.sigmoid(logits[..., : self.n_shared])
        r_logits = logits[..., self.n_shared :]
        r_p = torch.sigmoid(r_logits)
        _, topk_idx = torch.topk(r_logits.detach() + self.bias[sparse_idx].to(r_logits.dtype), self.k_routed, dim=-1)
        r_mask = torch.zeros_like(r_p).scatter_(-1, topk_idx, 1.0)
        if self.training and self.recording:
            with torch.no_grad():
                bl = r_mask.float().mean(dim=(0, 1))
                self._accum_load[sparse_idx] = bl if self._accum_load[sparse_idx] is None else (self._accum_load[sparse_idx] + bl)
                self._accum_cnt[sparse_idx] += 1
        return torch.cat([2.0 * shared_p, self.routed_scale * r_p * r_mask], dim=-1), r_mask, z_loss

    @torch.no_grad()
    def commit_bias_update(self):
        tgt = self.k_routed / float(self.n_routed)
        for i in range(len(self._accum_cnt)):
            if self._accum_cnt[i] > 0:
                bl = self._accum_load[i] / float(self._accum_cnt[i])
                self.load_ema[i].mul_(0.9).add_(bl, alpha=0.1)
                delta = 0.20 * (self.load_ema[i] - tgt)
                self.bias[i].sub_(delta - delta.mean()).clamp_(-4.0, 4.0)
                self._accum_load[i] = None; self._accum_cnt[i] = 0

class Flash3bLlamaBlock(nn.Module):
    def __init__(self, d, n_heads, n_kv_heads, head_dim, bank, layer_idx, inter_dim, active_frac, eps, has_qkv_bias, router=None, sparse_idx=-1):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim = n_heads, n_kv_heads, head_dim
        self.n_rep = n_heads // n_kv_heads
        self.kv_dim = n_kv_heads * head_dim
        self.bank, self.layer_idx, self.sparse_idx = bank, layer_idx, sparse_idx
        self.inter_dim, self.active_dim, self.router = inter_dim, int(round(inter_dim * active_frac)), router

        self.ln1 = RMSNorm(d, eps=eps)
        self.q = Flash3bLinear(d, d, bank.k_basis, has_bias=has_qkv_bias)
        self.k = Flash3bLinear(d, self.kv_dim, bank.k_basis, has_bias=has_qkv_bias)
        self.v = Flash3bLinear(d, self.kv_dim, bank.k_basis, has_bias=has_qkv_bias)
        self.subln_attn = RMSNorm(d, eps=eps)
        self.o = Flash3bLinear(d, d, bank.k_basis, has_bias=False)

        self.ln2 = RMSNorm(d, eps=eps)
        self.gate = Flash3bLinear(d, inter_dim, bank.k_basis, has_bias=False)
        self.up = Flash3bLinear(d, inter_dim, bank.k_basis, has_bias=False)
        self.subln_ffn = ActiveRMSNorm(inter_dim, self.active_dim, eps=eps)
        self.down = Flash3bLinear(inter_dim, d, bank.k_basis, has_bias=False, active_frac=active_frac)

    def forward(self, x, cos, sin, use_qat=True):
        B, T, C = x.shape
        fe = (not self.training) and use_qat
        h = self.ln1(x)
        q = self.q(h, self.bank.proj_basis_flat(self.layer_idx, 0, fe), use_qat).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k(h, self.bank.proj_basis_flat(self.layer_idx, 1, fe), use_qat).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v(h, self.bank.proj_basis_flat(self.layer_idx, 2, fe), use_qat).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.o(self.subln_attn(attn), self.bank.proj_basis_flat(self.layer_idx, 3, fe), use_qat)

        h2 = self.ln2(x)
        ff = F.silu(self.gate(h2, self.bank.proj_basis_flat(self.layer_idx, 4, fe), use_qat)) * self.up(h2, self.bank.proj_basis_flat(self.layer_idx, 5, fe), use_qat)
        r_mask, zl = None, torch.zeros((), device=x.device, dtype=torch.float32)
        if self.router is not None:
            tg, r_mask, zl = self.router.route(h2, self.sparse_idx)
            ff = ff * tg.unsqueeze(-1).expand(-1, -1, -1, 32).reshape(B, T, self.inter_dim)
        x = x + self.down(self.subln_ffn(ff), self.bank.proj_basis_flat(self.layer_idx, 6, fe), use_qat)
        return x, r_mask, zl

class Flash3bLlamaStudent(nn.Module):
    def __init__(self, teacher, mode="sparse25", sparse_mult=4, k_basis=32, use_ckpt=False, warm_start=True):
        super().__init__()
        cfg = teacher.config
        self.d = int(cfg.hidden_size)
        self.n_heads = int(cfg.num_attention_heads)
        self.n_kv_heads = int(getattr(cfg, "num_key_value_heads", self.n_heads))
        self.head_dim = self.d // self.n_heads
        self.n_layers = int(cfg.num_hidden_layers)
        self.dense_inter = int(cfg.intermediate_size)
        self.vocab_size = int(cfg.vocab_size)
        self.rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-5))
        self.rope_theta = float(getattr(cfg, "rope_theta", 10000.0))
        self.tie_lm_head = bool(getattr(cfg, "tie_word_embeddings", True))
        self.has_qkv_bias = teacher.model.layers[0].self_attn.q_proj.bias is not None
        self.mode, self.k_basis, self.use_ckpt = mode, k_basis, use_ckpt
        self.active_frac = 1.0 if mode == "dense" else (0.25 if mode == "sparse25" else 0.125)
        self.sparse_mult = 1 if mode == "dense" else sparse_mult
        self.sparse_inter = self.dense_inter * self.sparse_mult

        assert self.d % 32 == 0 and self.head_dim in (64, 128) and self.dense_inter % 32 == 0

        self.wte = nn.Embedding(self.vocab_size, self.d)
        self.norm_f = RMSNorm(self.d, eps=self.rms_eps)
        with torch.no_grad():
            self.wte.weight.copy_(teacher.model.embed_tokens.weight.data.float())
            self.norm_f.weight.copy_(teacher.model.norm.weight.data.float())
        self.wte.weight.requires_grad_(False)
        self.lm_head_w = None
        if not self.tie_lm_head:
            self.lm_head_w = nn.Parameter(teacher.lm_head.weight.data.float().clone(), requires_grad=False)

        self.bank = PerProjBasisBank(self.n_layers, n_projs=7, k_basis=k_basis)
        self.router = None
        if mode != "dense":
            n_tiles = self.sparse_inter // 32
            act_tiles = int(round(n_tiles * self.active_frac))
            n_sh = max(1, act_tiles // 4)
            self.router = TileRouterV4(self.d, n_sparse_layers=self.n_layers - 1, n_tiles=n_tiles, n_shared=n_sh, k_routed=act_tiles - n_sh)
            blocks = [Flash3bLlamaBlock(self.d, self.n_heads, self.n_kv_heads, self.head_dim, self.bank, 0, self.dense_inter, 1.0, self.rms_eps, self.has_qkv_bias)]
            for i in range(1, self.n_layers):
                blocks.append(Flash3bLlamaBlock(self.d, self.n_heads, self.n_kv_heads, self.head_dim, self.bank, i, self.sparse_inter, self.active_frac, self.rms_eps, self.has_qkv_bias, self.router, i - 1))
            self.blocks = nn.ModuleList(blocks)
        else:
            self.blocks = nn.ModuleList([
                Flash3bLlamaBlock(self.d, self.n_heads, self.n_kv_heads, self.head_dim, self.bank, i, self.dense_inter, 1.0, self.rms_eps, self.has_qkv_bias)
                for i in range(self.n_layers)
            ])

        inv_f = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        self.register_buffer("inv_freq", inv_f, persistent=False)
        self.init_svd_energy = 0.0
        if warm_start:
            self._warm_start(teacher)

    @torch.no_grad()
    def _warm_start(self, teacher):
        T, K = 32, self.k_basis
        gen = torch.Generator().manual_seed(42)
        def to_tiles(W):
            M, N = W.shape
            return W.view(M // T, T, N // T, T).permute(0, 2, 1, 3).contiguous().view(-1, T * T)
        def fit_p(W):
            M, N = W.shape; wt = to_tiles(W)
            evals, evecs = torch.linalg.eigh(wt.t() @ wt)
            en = (evals[-K:].clamp(min=0).sum() / evals.clamp(min=0).sum().clamp(min=1e-12)).item() * 100.0
            Q_k, _ = torch.linalg.qr(torch.randn(K, K, generator=gen))
            Bu = Q_k.t() @ evecs[:, -K:].t().contiguous()
            return Bu * math.sqrt(T), (wt @ Bu.t() / math.sqrt(T)).view(M // T, N // T, K), en

        energies = []
        for l, tb in enumerate(teacher.model.layers):
            sb = self.blocks[l]
            sb.ln1.weight.copy_(tb.input_layernorm.weight.data.float())
            sb.ln2.weight.copy_(tb.post_attention_layernorm.weight.data.float())
            mods = [
                (0, sb.q, tb.self_attn.q_proj), (1, sb.k, tb.self_attn.k_proj),
                (2, sb.v, tb.self_attn.v_proj), (3, sb.o, tb.self_attn.o_proj),
            ]
            for pi, sm, tm in mods:
                B, s, en = fit_p(tm.weight.data.float().cpu())
                self.bank.bases.data[l, pi].copy_(B); sm.seeds.data.copy_(s); energies.append(en)
                if sm.bias is not None and tm.bias is not None:
                    sm.bias.data.copy_(tm.bias.data.float().cpu())

            Bg, sg, eg = fit_p(tb.mlp.gate_proj.weight.data.float().cpu())
            Bu, su, eu = fit_p(tb.mlp.up_proj.weight.data.float().cpu())
            Bd, sd, ed = fit_p(tb.mlp.down_proj.weight.data.float().cpu())
            energies.extend([eg, eu, ed])
            self.bank.bases.data[l, 4].copy_(Bg); self.bank.bases.data[l, 5].copy_(Bu); self.bank.bases.data[l, 6].copy_(Bd)
            if sb.router is None:
                sb.gate.seeds.data.copy_(sg); sb.up.seeds.data.copy_(su); sb.down.seeds.data.copy_(sd)
            else:
                n_sh, n_rt = sb.router.n_shared, sb.router.n_routed
                imp = sg.pow(2).sum((1, 2)) + su.pow(2).sum((1, 2)) + sd.pow(2).sum((0, 2))
                order = torch.argsort(imp, descending=True)
                sh_i, rt_i = order[:n_sh], order[n_sh:]
                reps = math.ceil(n_rt / float(len(rt_i)))
                def rep_noise(x, dim):
                    chunks = [x * (1.0 + 0.05 * torch.randn(x.shape, generator=gen)) for _ in range(reps)]
                    return torch.cat(chunks, dim=dim).narrow(dim, 0, n_rt)
                sb.gate.seeds.data.copy_(torch.cat([sg[sh_i], rep_noise(sg[rt_i], 0)], dim=0))
                sb.up.seeds.data.copy_(torch.cat([su[sh_i], rep_noise(su[rt_i], 0)], dim=0))
                sb.down.seeds.data.copy_(torch.cat([sd[:, sh_i], rep_noise(sd[:, rt_i], 1)], dim=1))
        self.init_svd_energy = sum(energies) / len(energies)

    def forward(self, idx, use_qat=True, return_hidden=False):
        B, T = idx.shape
        x = self.wte(idx)
        pos = torch.arange(T, device=idx.device).float()
        freqs = torch.outer(pos, self.inv_freq.to(idx.device))
        emb = torch.cat([freqs, freqs], dim=-1)
        cos, sin = emb.cos()[None, None].to(x.dtype), emb.sin()[None, None].to(x.dtype)
        hids, masks = [], []
        z_tot = torch.zeros((), device=idx.device, dtype=torch.float32)
        for blk in self.blocks:
            if self.training and self.use_ckpt:
                def run_b(inp, b=blk): out, _, zl = b(inp, cos, sin, use_qat=use_qat); return out, zl
                x, zl = checkpoint(run_b, x, use_reentrant=False); m = None
            else:
                x, m, zl = blk(x, cos, sin, use_qat=use_qat)
            z_tot = z_tot + zl
            if m is not None: masks.append(m)
            if return_hidden: hids.append(x)
        hw = self.wte.weight if self.tie_lm_head else self.lm_head_w
        logits = F.linear(self.norm_f(x), hw.to(x.dtype))
        return logits, hids, masks, z_tot / max(1, len(self.blocks) - 1) if self.router else z_tot

    def ram_stats(self):
        seeds = sum(m.seed_bytes() for m in self.modules() if isinstance(m, Flash3bLinear))
        eff = sum(m.in_f * m.out_f for m in self.modules() if isinstance(m, Flash3bLinear))
        return {"eff_M": eff / 1e6, "seed_MB": seeds / 1e6, "bpw": seeds * 8.0 / eff, "ram_1t_GB": seeds / eff * 1e3}

@torch.no_grad()
def eval_ppl(model, batches, is_student=True):
    model.eval(); tot = 0.0; tc = None; nt = 0
    for bx in batches:
        bx = bx.to(device)
        if is_student:
            with torch.autocast(device_type=device, dtype=AMP_DTYPE, enabled=(AMP_DTYPE != torch.float32)):
                logits, _, masks, _ = model(bx, use_qat=True)
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), bx[:, 1:].reshape(-1))
            if masks:
                c = torch.stack(masks, 0).float().sum((1, 2))
                tc = c if tc is None else tc + c; nt += bx.numel()
        else:
            loss = model(bx, labels=bx, use_cache=False).loss
        tot += loss.item()
    if is_student: model.train()
    util = ""
    if tc is not None:
        f = tc / nt
        util = f"alive={(tc > 0).float().mean().item()*100:.0f}% (mean={f.mean().item()*100:.1f}%)"
    return math.exp(min(tot / len(batches), 20.0)), util

def save_ckpt(path, student, tok, teacher_name, steps_done, in_qat):
    ref_prompt = "def parse_config(path, defaults=None):\n    "
    ref_ids = tok.encode(ref_prompt, return_tensors="pt").to(device)
    was_tr = student.training; student.eval()
    with torch.no_grad(): ref_logits, _, _, _ = student(ref_ids, use_qat=True)
    if was_tr: student.train()
    torch.save({
        "version": 3, "arch": "llama_swiglu", "teacher": teacher_name, "mode": student.mode,
        "sparse_mult": student.sparse_mult, "k_basis": student.k_basis,
        "d": student.d, "n_heads": student.n_heads, "n_kv_heads": student.n_kv_heads,
        "head_dim": student.head_dim, "n_layers": student.n_layers,
        "dense_inter": student.dense_inter, "sparse_inter": student.sparse_inter,
        "vocab_size": student.vocab_size, "rms_eps": student.rms_eps, "rope_theta": student.rope_theta,
        "tie_lm_head": student.tie_lm_head, "has_qkv_bias": student.has_qkv_bias,
        "total_steps_done": steps_done, "in_qat": in_qat,
        "state_dict": {k: v.detach().cpu() for k, v in student.state_dict().items()},
        "ref_prompt": ref_prompt, "ref_ids": ref_ids.cpu(),
        "ref_last_logits": ref_logits[0, -1, :].detach().float().cpu(),
    }, path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--mode", default="sparse25", choices=["dense", "sparse25", "sparse12"])
    ap.add_argument("--sparse_mult", type=int, default=4, help="4x width for sparse25 (25% active = exact teacher width)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--seq_len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--resume", default="")
    ap.add_argument("--save_ckpt", default="flash3b_smollm2_sp25.pt")
    args = ap.parse_args()

    res_ck = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    if res_ck:
        args.teacher, args.mode, args.sparse_mult = res_ck["teacher"], res_ck["mode"], res_ck["sparse_mult"]
        prev_steps, in_qat = res_ck.get("total_steps_done", 0), res_ck.get("in_qat", True)
    else:
        prev_steps, in_qat = 0, False

    print(f"Device: {device.upper()} | AMP: {AMP_DTYPE} | Teacher: {args.teacher}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.teacher)
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.float32)
    teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)

    std_tr_t, std_ev_t = load_stdlib_split()
    std_tr_ids, std_ev_ids = encode_chunked(tok, std_tr_t), encode_chunked(tok, std_ev_t)
    std_ev_b = make_eval_batches(std_ev_ids)
    eng_tr_ids, eng_ev_ids, eng_name = load_english_stream(tok)
    pools = [std_tr_ids] + ([eng_tr_ids] if eng_tr_ids is not None else [])
    eng_ev_b = make_eval_batches(eng_ev_ids) if eng_ev_ids is not None else None
    print(f"Corpus: Stdlib {len(std_tr_ids):,} tok" + (f" + {eng_name} {len(eng_tr_ids):,} tok" if eng_tr_ids is not None else ""), flush=True)

    student = Flash3bLlamaStudent(teacher, mode=args.mode, sparse_mult=args.sparse_mult, use_ckpt=False, warm_start=(res_ck is None))
    if res_ck: student.load_state_dict(res_ck["state_dict"])
    st = student.ram_stats()
    print(f"Student: {student.n_layers}L d={student.d} H={student.n_heads}/{student.n_kv_heads} SwiGLU {args.mode} | Eff: {st['eff_M']:.1f}M | Seeds: {st['seed_MB']:.2f} MB ({st['bpw']:.3f} b/w -> {st['ram_1t_GB']:.1f} GB/1T)"
          + (f" | Warm SVD: {student.init_svd_energy:.1f}%" if res_ck is None else ""), flush=True)

    teacher = teacher.to(device=device, dtype=(AMP_DTYPE if AMP_DTYPE != torch.float32 else torch.float32))
    student = student.to(device)
    t_std, _ = eval_ppl(teacher, std_ev_b, is_student=False)
    t_eng = eval_ppl(teacher, eng_ev_b, is_student=False)[0] if eng_ev_b else None
    print(f"Teacher PPL | Stdlib: {t_std:.2f}" + (f" | {eng_name}: {t_eng:.2f}" if t_eng else ""), flush=True)

    bank_ids = {id(p) for p in student.bank.parameters()}
    d_p, nd_p, b_p = [], [], []
    for p in student.parameters():
        if not p.requires_grad: continue
        (b_p if id(p) in bank_ids else (d_p if p.ndim >= 2 else nd_p)).append(p)
    peak_lr = args.lr * (0.35 if in_qat else 1.0)
    opt = torch.optim.AdamW([{"params": d_p, "lr": peak_lr, "weight_decay": 1e-2}, {"params": nd_p, "lr": peak_lr, "weight_decay": 0.0}, {"params": b_p, "lr": peak_lr, "weight_decay": 0.0}], betas=(0.9, 0.95))
    qat_start = 0 if in_qat else int(0.70 * args.steps)
    hid_cut = 0 if res_ck else int(0.30 * args.steps)
    warmup = 30 if res_ck else 50
    def lr_fn(s):
        if s < warmup: return (s + 1) / warmup
        if in_qat: return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup)))
        if s < qat_start: return 0.35 + 0.65 * 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, qat_start - warmup)))
        return 0.04 + 0.31 * 0.5 * (1 + math.cos(math.pi * (s - qat_start) / max(1, args.steps - qat_start)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    t0 = time.time(); student.train()

    for step in range(1, args.steps + 1):
        use_qat = in_qat or (step > qat_start)
        need_hid = step <= hid_cut
        hid_w = 1.5 * (1.0 - step / float(max(1, hid_cut))) if need_hid else 0.0
        opt.zero_grad(set_to_none=True)
        for _ in range(args.accum):
            bx = sample_train_batch(pools, args.batch_size, args.seq_len)
            with torch.inference_mode():
                to = teacher(bx, output_hidden_states=need_hid, use_cache=False)
                tl = to.logits
                th = [to.hidden_states[i + 1] for i in range(student.n_layers)] if need_hid else None
            if student.router: student.router.recording = True
            with torch.autocast(device_type=device, dtype=AMP_DTYPE, enabled=(AMP_DTYPE != torch.float32)):
                sl, sh, _, zl = student(bx, use_qat=use_qat, return_hidden=need_hid)
            if student.router: student.router.recording = False
            V = sl.size(-1)
            kl = F.kl_div(F.log_softmax(sl.float() / 1.5, -1).view(-1, V), F.softmax(tl.float() / 1.5, -1).view(-1, V), reduction="batchmean") * 2.25
            ce = F.cross_entropy(sl[:, :-1].float().reshape(-1, V), bx[:, 1:].reshape(-1))
            lh = 0.0
            if need_hid:
                for hs, ht in zip(sh, th):
                    hsf, htf = hs.float(), ht.float()
                    lh = lh + (F.mse_loss(hsf, htf) / htf.pow(2).mean().clamp(min=1e-6) + (1 - F.cosine_similarity(hsf, htf, -1)).mean())
                lh = lh / len(sh)
            ((0.85 * kl + 0.15 * ce + hid_w * lh + 1e-4 * zl) / args.accum).backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if student.router: student.router.commit_bias_update()
        sched.step()
        if step % 200 == 0 or step == args.steps:
            sp, util = eval_ppl(student, std_ev_b, True)
            ep_s = f" | {eng_name} {eval_ppl(student, eng_ev_b, True)[0]:.2f}" if eng_ev_b else ""
            print(f"  step {step:4d}/{args.steps} [{'INT4' if use_qat else 'FP  '}] | Stdlib {sp:.2f}{ep_s} | {util} | {time.time()-t0:.0f}s", flush=True)

    save_ckpt(args.save_ckpt, student, tok, args.teacher, prev_steps + args.steps, True)
    print(f"Saved -> {args.save_ckpt} (elapsed {time.time()-t0:.0f}s)")

if __name__ == "__main__":
    main()