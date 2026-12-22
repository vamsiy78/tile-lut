import argparse
import gc
import struct
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

def align64(n): return (n + 63) & ~63

def quant_g32_int8_np(W_t):
    W = np.nan_to_num(W_t.detach().cpu().float().numpy(), nan=0.0, posinf=0.0, neginf=0.0)
    V, d = W.shape
    wg = W.reshape(V, d // 32, 32)
    sc = np.maximum(np.maximum(np.abs(wg).max(axis=-1, keepdims=True), 1e-6) / 127.0, 1e-4).astype(np.float16)
    q = np.clip(np.round(wg / sc.astype(np.float32)), -128, 127).astype(np.int8)
    w_rec = (q.astype(np.float32) * sc.astype(np.float32)).reshape(V, d)
    return q.reshape(V, d), sc.reshape(V, d // 32), torch.from_numpy(w_rec)

def pack_codes4_np(codes_t, out_f, in_f, v_dim):
    nc = in_f // v_dim
    assert nc % 4 == 0
    nc4 = nc // 4
    c = codes_t.detach().cpu().numpy().astype(np.uint8).reshape(2, out_f, nc)
    cr = c.reshape(2, out_f, nc4, 4).transpose(2, 1, 3, 0)
    w0 = (cr[..., 0, 0].astype(np.uint32)
          | (cr[..., 0, 1].astype(np.uint32) << 8)
          | (cr[..., 1, 0].astype(np.uint32) << 16)
          | (cr[..., 1, 1].astype(np.uint32) << 24))
    w1 = (cr[..., 2, 0].astype(np.uint32)
          | (cr[..., 2, 1].astype(np.uint32) << 8)
          | (cr[..., 3, 0].astype(np.uint32) << 16)
          | (cr[..., 3, 1].astype(np.uint32) << 24))
    return np.stack([w0, w1], axis=-1).astype("<u4")

class LUTLinearRef(nn.Module):
    def __init__(self, codes_u8, cb16, ix16, ao16, bias32, out_f, in_f):
        super().__init__()
        self.out_f, self.in_f = out_f, in_f
        self.register_buffer("codes", codes_u8.to(torch.uint8).contiguous())
        self.register_buffer("cb", cb16.float())
        self.register_buffer("ix", ix16.float())
        self.register_buffer("ao", ao16.float())
        self.register_buffer("bias", bias32.float())

    def forward(self, x):
        c0 = self.codes[0].to(torch.int32)
        c1 = self.codes[1].to(torch.int32)
        W = (self.cb[0][c0] + self.cb[1][c1]).view(self.out_f, self.in_f)
        y = F.linear(x.float() * self.ix, W) * self.ao + self.bias
        return y.to(x.dtype)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="flash3b_qwen15b_lut2b.pt")
    ap.add_argument("--out", default="flash3b_qwen15b_lut2b.f3bl")
    args = ap.parse_args()

    t0 = time.time()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    teacher_id, v_dim, n_cb = ck["teacher"], int(ck["v_dim"]), int(ck["n_cb"])
    sd = ck["state_dict"]
    assert n_cb == 2, "F3BL v1 expects n_cb=2"

    tok = AutoTokenizer.from_pretrained(teacher_id)
    cfg = AutoConfig.from_pretrained(teacher_id)
    V = int(cfg.vocab_size)
    d = int(cfg.hidden_size)
    n_heads = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    head_dim = getattr(cfg, "head_dim", d // n_heads)
    kv_dim = n_kv * head_dim
    n_layers = int(cfg.num_hidden_layers)
    inter = int(cfg.intermediate_size)
    rms_eps = float(cfg.rms_norm_eps)
    rope_theta = float(getattr(cfg, "rope_theta", 1000000.0))
    tie_lm = bool(getattr(cfg, "tie_word_embeddings", True))
    max_seq = 2048

    # Zero-RAM meta skeleton -> populate ONLY compact uint8 LUT + INT8 embeddings (~3 GB even for 7B!)
    with torch.device("meta"):
        base = AutoModelForCausalLM.from_config(cfg)
    rot_cls = type(base.model.rotary_emb)
    try:
        base.model.rotary_emb = rot_cls(config=cfg)
    except TypeError:
        base.model.rotary_emb = rot_cls(cfg)

    wte_q, wte_sc, wte_rec = quant_g32_int8_np(sd["model.embed_tokens.weight"])
    base.model.embed_tokens = nn.Embedding.from_pretrained(wte_rec.float(), freeze=True)
    ln_f_w = sd["model.norm.weight"].float()
    base.model.norm.weight = nn.Parameter(ln_f_w, requires_grad=False)

    if not tie_lm and "lm_head.weight" in sd:
        lm_q, lm_sc, lm_rec = quant_g32_int8_np(sd["lm_head.weight"])
        lm_lin = nn.Linear(d, V, bias=False)
        lm_lin.weight = nn.Parameter(lm_rec.float(), requires_grad=False)
        base.lm_head = lm_lin
        del lm_rec
    else:
        lm_q, lm_sc = None, None
        lm_lin = nn.Linear(d, V, bias=False)
        lm_lin.weight = nn.Parameter(wte_rec.float(), requires_grad=False)
        base.lm_head = lm_lin

    buf = bytearray()
    def write_aligned(arr_bytes):
        buf.extend(arr_bytes)
        pad = align64(len(buf)) - len(buf)
        if pad: buf.extend(b"\x00" * pad)

    write_aligned(wte_q.tobytes())
    write_aligned(wte_sc.astype("<f2").tobytes())
    write_aligned(ln_f_w.numpy().astype("<f4").tobytes())
    if not tie_lm and lm_q is not None:
        write_aligned(lm_q.tobytes())
        write_aligned(lm_sc.astype("<f2").tobytes())
    del wte_q, wte_sc, lm_q, lm_sc

    proj_specs = [
        ("self_attn.q_proj", d, d),
        ("self_attn.k_proj", kv_dim, d),
        ("self_attn.v_proj", kv_dim, d),
        ("self_attn.o_proj", d, d),
        ("mlp.gate_proj", inter, d),
        ("mlp.up_proj", inter, d),
        ("mlp.down_proj", d, inter),
    ]

    for l in range(n_layers):
        ln1 = sd[f"model.layers.{l}.input_layernorm.weight"].float()
        ln2 = sd[f"model.layers.{l}.post_attention_layernorm.weight"].float()
        blk = base.model.layers[l]
        blk.input_layernorm.weight = nn.Parameter(ln1, requires_grad=False)
        blk.post_attention_layernorm.weight = nn.Parameter(ln2, requires_grad=False)
        write_aligned(ln1.numpy().astype("<f4").tobytes())
        write_aligned(ln2.numpy().astype("<f4").tobytes())

        for pname, out_f, in_f in proj_specs:
            pre = f"model.layers.{l}.{pname}"
            codes = sd.get(f"{pre}.codes", sd.get(f"{pre}.codes_i32"))
            cb16 = sd[f"{pre}.codebooks"].float().to(torch.float16)
            ix16 = sd[f"{pre}.inv_x_rms"].float().to(torch.float16)
            ao16 = sd[f"{pre}.alpha_out"].float().to(torch.float16)
            bias = sd[f"{pre}.bias"].float() if f"{pre}.bias" in sd else torch.zeros(out_f, dtype=torch.float32)

            par_n, attr_n = pname.split(".")
            setattr(getattr(blk, par_n), attr_n, LUTLinearRef(codes, cb16, ix16, ao16, bias, out_f, in_f))

            pk = pack_codes4_np(codes, out_f, in_f, v_dim)
            write_aligned(pk.tobytes())
            write_aligned(cb16.numpy().astype("<f2").tobytes())
            write_aligned(ix16.numpy().astype("<f2").tobytes())
            write_aligned(ao16.numpy().astype("<f2").tobytes())
            write_aligned(bias.numpy().astype("<f4").tobytes())

    del ck, sd
    gc.collect()
    payload_bytes = len(buf)

    base.eval()
    ref_ids = tok.encode("def parse_config(path, defaults=None):\n    ", add_special_tokens=False)
    eng_ids = tok.encode("The theory of general relativity describes gravity as", add_special_tokens=False)
    with torch.no_grad():
        ref_logits = base(torch.tensor([ref_ids], dtype=torch.long), use_cache=False).logits[0, -1].float().numpy().astype("<f4")
    del base
    gc.collect()

    vocab_bytes = bytearray()
    vocab_offs = [0]
    n_tok = len(tok)
    for i in range(V):
        if i < n_tok:
            try: s = tok.decode([i], skip_special_tokens=False)
            except Exception: s = ""
        else:
            s = ""
        b = s.encode("utf-8", errors="ignore")
        vocab_bytes.extend(b)
        vocab_offs.append(len(vocab_bytes))

    hdr = struct.pack(
        "<24I",
        0x4633424C, 1, V, max_seq, d, n_heads, n_kv, head_dim, n_layers, inter,
        v_dim, n_cb, 1 if tie_lm else 0,
        struct.unpack("<I", struct.pack("<f", rms_eps))[0],
        struct.unpack("<I", struct.pack("<f", rope_theta))[0],
        payload_bytes & 0xFFFFFFFF, (payload_bytes >> 32) & 0xFFFFFFFF,
        len(ref_ids), len(eng_ids), 1, 0, 0, 0, 0
    )
    hdr = hdr + b"\x00" * (128 - len(hdr))

    with open(args.out, "wb") as f:
        f.write(hdr)
        f.write(buf)
        f.write(struct.pack("<I", 0x53454E54))
        f.write(np.array(ref_ids, dtype="<u4").tobytes())
        f.write(np.array(eng_ids, dtype="<u4").tobytes())
        f.write(ref_logits.tobytes())
        f.write(np.array(vocab_offs, dtype="<u4").tobytes())
        f.write(vocab_bytes)
        cur = f.tell()
        pad16k = ((cur + 16383) & ~16383) - cur
        if pad16k:
            f.write(b"\x00" * pad16k)

    tot_mb = (cur + pad16k) / 1e6
    print(f"Exported F3BL -> {args.out} ({tot_mb:.2f} MB file | {payload_bytes/1e6:.2f} MB payload | V={v_dim} {n_cb}x256 + INT8 emb) in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
