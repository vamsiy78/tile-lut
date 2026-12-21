import argparse
import struct
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

def align64(n): return (n + 63) & ~63

def quant_g32_int8_np(W_t):
    W = W_t.detach().cpu().float().numpy()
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
    # Transpose to (nc4, out_f, 4, 2) -> uint32 pair (uint2) per (group, row)
    cr = c.reshape(2, out_f, nc4, 4).transpose(2, 1, 3, 0)
    w0 = (cr[..., 0, 0].astype(np.uint32)
          | (cr[..., 0, 1].astype(np.uint32) << 8)
          | (cr[..., 1, 0].astype(np.uint32) << 16)
          | (cr[..., 1, 1].astype(np.uint32) << 24))
    w1 = (cr[..., 2, 0].astype(np.uint32)
          | (cr[..., 2, 1].astype(np.uint32) << 8)
          | (cr[..., 3, 0].astype(np.uint32) << 16)
          | (cr[..., 3, 1].astype(np.uint32) << 24))
    return np.stack([w0, w1], axis=-1).astype("<u4")  # (nc4, out_f, 2)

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
    base = AutoModelForCausalLM.from_pretrained(teacher_id, dtype=torch.float32)
    cfg = base.config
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

    # Reconstruct exact FP16-LUT + INT8-emb FP32 model for exact PyTorch reference logits!
    wte_q, wte_sc, wte_rec = quant_g32_int8_np(sd["model.embed_tokens.weight"])
    base.model.embed_tokens.weight.data.copy_(wte_rec)
    base.model.norm.weight.data.copy_(sd["model.norm.weight"].float())
    if not tie_lm and "lm_head.weight" in sd:
        lm_q, lm_sc, lm_rec = quant_g32_int8_np(sd["lm_head.weight"])
        base.lm_head.weight.data.copy_(lm_rec)
    else:
        lm_q, lm_sc = None, None

    buf = bytearray()
    def write_aligned(arr_bytes):
        buf.extend(arr_bytes)
        pad = align64(len(buf)) - len(buf)
        if pad: buf.extend(b"\x00" * pad)

    write_aligned(wte_q.tobytes())
    write_aligned(wte_sc.astype("<f2").tobytes())
    write_aligned(sd["model.norm.weight"].float().numpy().astype("<f4").tobytes())
    if not tie_lm and lm_q is not None:
        write_aligned(lm_q.tobytes())
        write_aligned(lm_sc.astype("<f2").tobytes())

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
        base.model.layers[l].input_layernorm.weight.data.copy_(ln1)
        base.model.layers[l].post_attention_layernorm.weight.data.copy_(ln2)
        write_aligned(ln1.numpy().astype("<f4").tobytes())
        write_aligned(ln2.numpy().astype("<f4").tobytes())

        for pname, out_f, in_f in proj_specs:
            pre = f"model.layers.{l}.{pname}"
            codes = sd[f"{pre}.codes"]
            cb16 = sd[f"{pre}.codebooks"].float().to(torch.float16)
            ix16 = sd[f"{pre}.inv_x_rms"].float().to(torch.float16)
            ao16 = sd[f"{pre}.alpha_out"].float().to(torch.float16)
            bias = sd[f"{pre}.bias"].float() if f"{pre}.bias" in sd else torch.zeros(out_f, dtype=torch.float32)

            # Reconstruct exact quantized weight on base model for reference logits
            cf = cb16.float()
            W_rec = (cf[0][codes[0].long()] + cf[1][codes[1].long()]).view(out_f, in_f)
            W_eff = (W_rec * ix16.float().unsqueeze(0)) * ao16.float().unsqueeze(1)
            sub = base.model.layers[l]
            for part in pname.split("."): sub = getattr(sub, part)
            sub.weight.data.copy_(W_eff)
            if sub.bias is not None:
                sub.bias.data.copy_(bias)

            pk = pack_codes4_np(codes, out_f, in_f, v_dim)
            write_aligned(pk.tobytes())
            write_aligned(cb16.numpy().astype("<f2").tobytes())
            write_aligned(ix16.numpy().astype("<f2").tobytes())
            write_aligned(ao16.numpy().astype("<f2").tobytes())
            write_aligned(bias.numpy().astype("<f4").tobytes())

    payload_bytes = len(buf)

    # Compute exact FP32 reference logits for parity check
    base.eval()
    ref_ids = tok.encode("def parse_config(path, defaults=None):\n    ", add_special_tokens=False)
    eng_ids = tok.encode("The theory of general relativity describes gravity as", add_special_tokens=False)
    with torch.no_grad():
        ref_logits = base(torch.tensor([ref_ids], dtype=torch.long), use_cache=False).logits[0, -1].float().numpy().astype("<f4")

    # Export vocabulary strings
    vocab_bytes = bytearray()
    vocab_offs = [0]
    n_tok = len(tok)
    for i in range(V):
        if i < n_tok:
            try:
                s = tok.decode([i], skip_special_tokens=False)
            except Exception:
                s = ""
        else:
            s = ""
        b = s.encode("utf-8", errors="ignore")
        vocab_bytes.extend(b)
        vocab_offs.append(len(vocab_bytes))

    # 128-byte Header (magic = "F3BL" = 0x4633424C)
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
        f.write(struct.pack("<I", 0x53454E54))  # SENT
        f.write(np.array(ref_ids, dtype="<u4").tobytes())
        f.write(np.array(eng_ids, dtype="<u4").tobytes())
        f.write(ref_logits.tobytes())
        f.write(np.array(vocab_offs, dtype="<u4").tobytes())
        f.write(vocab_bytes)
        # Pad total file size to 16 KB boundary for zero-copy macOS mmap makeBuffer(bytesNoCopy:)
        cur = f.tell()
        pad16k = ((cur + 16383) & ~16383) - cur
        if pad16k:
            f.write(b"\x00" * pad16k)

    tot_mb = (cur + pad16k) / 1e6
    print(f"Exported F3BL -> {args.out} ({tot_mb:.2f} MB file | {payload_bytes/1e6:.2f} MB payload | V={v_dim} {n_cb}x256 + INT8 emb) in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
