import argparse, math, struct, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]

MAGIC_V2 = 0x46334232  # "F3B2"
SENTINEL = 0x53454E54

def align64(n): return (n + 63) & ~63
def write_aligned(f, arr):
    raw = np.ascontiguousarray(arr).tobytes()
    f.write(raw)
    pad = align64(len(raw)) - len(raw)
    if pad: f.write(b"\x00" * pad)
    return len(raw) + pad

def quantize_pack_int4(seeds, gain, transpose_cr=False):
    w = seeds.float() * gain.float()
    rms = w.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-6)
    mx = w.abs().amax(-1, keepdim=True).clamp(min=1e-6)
    sc = (torch.minimum(mx, 2.7 * rms) / 7.0).clamp(min=1e-4).to(torch.float16)
    q = (torch.clamp(torch.round(w / sc.float()), -8.0, 7.0).to(torch.int32) + 8).to(torch.uint8)
    pk = (q[..., 0::2] & 0x0F) | ((q[..., 1::2] & 0x0F) << 4)
    sc = sc.squeeze(-1)
    if transpose_cr:
        pk, sc = pk.permute(1, 0, 2).contiguous(), sc.permute(1, 0).contiguous()
    return pk.cpu().numpy(), sc.cpu().numpy()

def fbits(x): return struct.unpack("<I", struct.pack("<f", float(x)))[0]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="flash3b_smollm2_sp25.pt")
    ap.add_argument("--out", default="flash3b_smollm2_sp25.f3b")
    args = ap.parse_args()

    t0 = time.time()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    d, n_h, n_kvh, h_d = ck["d"], ck["n_heads"], ck["n_kv_heads"], ck["head_dim"]
    n_l, v_sz = ck["n_layers"], ck["vocab_size"]
    d_inter, sp_inter = ck["dense_inter"], ck["sparse_inter"]
    is_sp = 1 if ck["mode"] != "dense" else 0
    dense_l0 = 1 if is_sp else 0
    k_b = ck["k_basis"]
    tie_lm = 1 if ck["tie_lm_head"] else 0

    if is_sp:
        n_tiles = sp_inter // 32
        af = 0.25 if ck["mode"] == "sparse25" else 0.125
        act_t = int(round(n_tiles * af))
        n_sh = max(1, act_t // 4)
        k_rt = act_t - n_sh
        bneck = int(sd["router.down.weight"].shape[0])
        r_scale = 1.15 if (k_rt / float(n_tiles - n_sh)) < 0.15 else 1.25
    else:
        n_tiles, n_sh, k_rt, bneck, r_scale = d_inter // 32, 0, 0, 32, 1.0

    tok = AutoTokenizer.from_pretrained(ck["teacher"])
    ref_ids = ck["ref_ids"].view(-1).to(torch.uint32).numpy()
    eng_ids = np.array(tok.encode("The theory of general relativity describes gravity as", add_special_tokens=False), dtype=np.uint32)
    ref_logits = ck["ref_last_logits"].view(-1).float().numpy()
    v_offs = np.zeros(v_sz + 1, dtype=np.uint32); chunks = []; cur = 0
    for tid in range(v_sz):
        b = tok.decode([tid], clean_up_tokenization_spaces=False).encode("utf-8", errors="replace")
        chunks.append(b); cur += len(b); v_offs[tid + 1] = cur
    v_bytes = b"".join(chunks)

    with open(args.out, "wb") as f:
        f.write(b"\x00" * 128)
        pay = 0
        pay += write_aligned(f, sd["wte.weight"].float().to(torch.float16).numpy())
        pay += write_aligned(f, sd["norm_f.weight"].float().numpy())
        if not tie_lm:
            pay += write_aligned(f, sd["lm_head_w"].float().to(torch.float16).numpy())
        if is_sp:
            n_sp = n_l - dense_l0
            pay += write_aligned(f, sd["router.down.weight"].float().numpy())
            pay += write_aligned(f, sd["router.ln.weight"].float().numpy())
            pay += write_aligned(f, sd["router.ln.bias"].float().numpy())
            pay += write_aligned(f, sd["router.layer_code"].float().numpy())
            pay += write_aligned(f, torch.stack([sd[f"router.up.{s}.weight"].float() for s in range(n_sp)]).numpy())
            pay += write_aligned(f, torch.stack([sd[f"router.up.{s}.bias"].float() for s in range(n_sp)]).numpy())
            pay += write_aligned(f, sd["router.bias"].float().numpy())

        bases = sd["bank.bases"].float()
        seed_b, eff_p = 0, 0
        for l in range(n_l):
            pfx = f"blocks.{l}"
            pay += write_aligned(f, sd[f"{pfx}.ln1.weight"].float().numpy())
            pay += write_aligned(f, sd[f"{pfx}.subln_attn.weight"].float().numpy())
            pay += write_aligned(f, sd[f"{pfx}.ln2.weight"].float().numpy())
            pay += write_aligned(f, sd[f"{pfx}.subln_ffn.weight"].float().numpy())
            for pi in range(7):
                pay += write_aligned(f, (F.normalize(bases[l, pi], dim=-1) * math.sqrt(32.0)).to(torch.float16).numpy())
            for pn, tr in (("q", False), ("k", False), ("v", False), ("o", False), ("gate", False), ("up", False), ("down", True)):
                seeds, gain = sd[f"{pfx}.{pn}.seeds"], sd[f"{pfx}.{pn}.gain"]
                bk = f"{pfx}.{pn}.bias"
                bias = sd[bk].float() if bk in sd else torch.zeros(seeds.shape[0] * 32)
                pk, sc = quantize_pack_int4(seeds, gain, transpose_cr=tr)
                pay += write_aligned(f, pk); pay += write_aligned(f, sc); pay += write_aligned(f, bias.numpy())
                seed_b += seeds.shape[0] * seeds.shape[1] * 18
                eff_p += seeds.shape[0] * seeds.shape[1] * 1024

        f.write(struct.pack("<I", SENTINEL))
        f.write(ref_ids.tobytes()); f.write(eng_ids.tobytes()); f.write(ref_logits.tobytes())
        f.write(v_offs.tobytes()); f.write(v_bytes)
        f.seek(0)
        hdr = struct.pack(
            "<28I",
            MAGIC_V2, 2, v_sz, 2048, d, n_h, n_kvh, h_d, n_l, d_inter, sp_inter, k_b,
            is_sp, n_tiles, n_sh, k_rt, bneck, fbits(r_scale), fbits(ck["rms_eps"]),
            fbits(ck["rope_theta"]), 1 if ck["has_qkv_bias"] else 0, tie_lm,
            pay & 0xFFFFFFFF, (pay >> 32) & 0xFFFFFFFF, len(ref_ids), len(eng_ids), 1, dense_l0,
        )
        f.write(hdr + b"\x00" * (128 - len(hdr)))

    print(f"Exported F3B2 -> {args.out} ({pay/1e6:.2f} MB payload | {seed_b/1e6:.2f} MB seeds = {seed_b*8/eff_p:.3f} b/w) in {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()