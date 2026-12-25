#!/usr/bin/env python3
"""
16GB-safe MLX baseline & golden parity dumper for Loyal-Puli-1.5-30B + 4-bit DFlash-2.
Measures:
  1) Target-only T=1 decode tok/s + peak RAM
  2) Exact golden reference (/tmp/puli15_ref.npz) for native Swift/Metal parity
  3) Puli-1.5 + 4-bit DFlash-2 tok/s & acceptance rate across GUESSES = 3, 7, 11, 15
"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

mx.set_cache_limit(512 * 1024 * 1024)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_prequant_dflash2(df_dir: Path, dflash_mod, target_cfg: dict):
    cfg = json.loads((df_dir / "config.json").read_text())
    dflash = cfg.get("dflash_config", {})
    rope = cfg.get("rope_parameters") or cfg.get("rope_scaling")
    layer_types = tuple(cfg.get("layer_types") or ["sliding_attention"] * cfg["num_hidden_layers"])
    config = dflash_mod.DFlashConfig(
        hidden_size=cfg["hidden_size"],
        num_hidden_layers=cfg["num_hidden_layers"],
        num_attention_heads=cfg["num_attention_heads"],
        num_key_value_heads=cfg["num_key_value_heads"],
        head_dim=cfg["head_dim"],
        intermediate_size=cfg["intermediate_size"],
        vocab_size=cfg["vocab_size"],
        rms_norm_eps=cfg["rms_norm_eps"],
        rope_theta=cfg.get("rope_theta", (rope or {}).get("rope_theta", 500000.0)),
        max_position_embeddings=cfg["max_position_embeddings"],
        block_size=int(dflash.get("block_size", 16)),
        target_layer_ids=tuple(dflash["target_layer_ids"]),
        num_target_layers=cfg["num_target_layers"],
        mask_token_id=int(dflash["mask_token_id"]),
        rope_scaling=rope,
        layer_types=layer_types,
        sliding_window=cfg.get("sliding_window"),
        final_logit_softcapping=float(dflash.get("final_logit_softcapping", target_cfg.get("final_logit_softcapping", 20.0))),
        input_embedding_scale=float(dflash.get("input_embedding_scale", 1.0)),
        output_multiplier=float(dflash.get("output_multiplier", target_cfg.get("output_multiplier", 1.0))),
        conv_kernel_size=int(dflash.get("conv_kernel_size", 2)),
        conv_group_size=int(dflash.get("conv_group_size", 16)),
        selector_rank=int(dflash.get("selector_rank", 256)),
        selector_top_k=int(dflash.get("selector_top_k", 16)),
        is_causal=cfg.get("is_causal"),
    )
    model = dflash_mod.DFlash2DraftModel(config)
    # Only quantize layers that have .scales in the pre-quantized safetensors
    weights = mx.load(str(df_dir / "model.safetensors"))
    quant_prefixes = {k[: -len(".scales")] for k in weights if k.endswith(".scales")}
    nn.quantize(
        model,
        group_size=64,
        bits=4,
        class_predicate=lambda path, m: isinstance(m, nn.Linear) and path in quant_prefixes,
    )
    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())
    mx.clear_cache()
    return model


def dump_golden_ref(puli, prompt_ids, out_path="/tmp/puli15_ref.npz"):
    c = puli.c
    eps, pe = c["rms_norm_eps"], c["post_norm_eps"]
    ids_mx = mx.array([prompt_ids], dtype=mx.int32)
    x = puli.embed(ids_mx)
    mx.eval(x)
    embed_last = np.array(x[0, -1].astype(mx.float32))

    cache = puli.cache()
    n = ids_mx.shape[1]
    layer0_last = None
    for i, (L, kv) in enumerate(zip(puli.layers, cache)):
        h = mx.fast.rms_norm(x, L["input_layernorm"], eps)
        at = kv.offset
        q = mx.fast.rms_norm(L["q_proj"](h).reshape(1, n, 32, 128), None, eps).transpose(0, 2, 1, 3) * c["qk_scale_factor"]
        k = mx.fast.rms_norm(L["k_proj"](h).reshape(1, n, 2, 128), None, eps).transpose(0, 2, 1, 3)
        v = L["v_proj"](h).reshape(1, n, 2, 128).transpose(0, 2, 1, 3)
        if L["rope"]:
            q = mx.fast.rope(q, 128, traditional=False, base=L["rope"], scale=1.0, offset=at)
            k = mx.fast.rope(k, 128, traditional=False, base=L["rope"], scale=1.0, offset=at)
        mask = None
        if n > 1:
            mask = kv.make_mask(n, window_size=c["sliding_window"], return_array=True) if L["local"] else kv.make_mask(n, return_array=False, window_size=None)
        k, v = kv.update_and_fetch(k.astype(mx.float16), v.astype(mx.float16))
        y = mx.fast.scaled_dot_product_attention(q.astype(mx.float16), k, v, scale=128 ** -0.5, mask=mask)
        y = y.transpose(0, 2, 1, 3).reshape(1, n, -1).astype(mx.float32) * mx.sigmoid(L["self_attn_gate"](h))
        x = x + mx.fast.rms_norm(L["o_proj"](y), L["post_attention_layernorm"], pe)
        h = mx.fast.rms_norm(x, L["pre_feedforward_layernorm"], eps)
        g = L["mlp_gate"](h)
        y = L["down_proj"](g * mx.sigmoid(g) * L["up_proj"](h))
        x = x + mx.fast.rms_norm(y, L["post_feedforward_layernorm"], pe)
        mx.eval(x, kv.state)
        if i == 0:
            layer0_last = np.array(x[0, -1].astype(mx.float32))

    logits = puli.head(mx.fast.rms_norm(x[:, -1:], puli.norm, eps))
    mx.eval(logits)
    logits_np = np.array(logits[0, 0].astype(mx.float32))
    top5 = np.argsort(logits_np)[-5:][::-1]
    print(f"Golden Ref Prefill ({n} tok) | Top-5 IDs: {top5.tolist()} | Top-5 Logits: {[round(float(logits_np[t]), 3) for t in top5]}")

    # Generate 48 greedy tokens for baseline T=1 speed & parity
    toks = [int(top5[0])]
    t0 = time.perf_counter()
    for _ in range(47):
        y = puli(mx.array([[toks[-1]]], dtype=mx.int32), cache)
        nxt = int(y[0, -1].argmax().item())
        toks.append(nxt)
    dt = time.perf_counter() - t0
    print(f"Target-only T=1 MLX (48 tok): {47 / dt:.2f} tok/s | Peak RAM: {mx.get_peak_memory()/1e9:.2f} GB")

    np.savez(
        out_path,
        prompt_ids=np.array(prompt_ids, dtype=np.int32),
        embed_last=embed_last,
        layer0_last=layer0_last,
        final_logits=logits_np,
        greedy_tokens=np.array(toks, dtype=np.int32),
    )
    print(f"Saved golden reference to {out_path}")
    return toks


def bench_dflash(puli, drafter, dflash_mod, puli_mod, prompt_ids, guesses, max_new=128):
    drafter.embed_tokens = puli_mod.Embedder(puli)
    drafter.lm_head = puli.head
    cache = puli.cache()
    taps = drafter.config.target_layer_ids

    t_pf = time.perf_counter()
    y, h = puli(mx.array([prompt_ids], dtype=mx.int32), cache, taps)
    mx.eval(y, h)
    pf_dt = time.perf_counter() - t_pf

    last = int(y[0, -1].argmax().item())
    out = [last]
    dc = drafter.make_cache()
    for k in dc:
        k.offset = len(prompt_ids) - h.shape[1]

    steps = 0
    total_acc = 0
    t_dec = time.perf_counter()
    while len(out) < max_new:
        inp = mx.array([[last] + [drafter.config.mask_token_id] * guesses], dtype=mx.int32)
        guess, _, _ = drafter.propose(inp, h, dc, temperature=0.0, logits_start=1)
        ver_ids = mx.concatenate([mx.array([[last]], dtype=mx.int32), guess], axis=1)
        if ver_ids.shape[1] <= 8:
            y, h = puli(ver_ids, cache, taps)
        else:
            # Explicit full-window verify for W=12, 16 (puli_mlx truncates lm_head to x[:,-1:] when n > 8)
            c = puli.c; eps, pe = c["rms_norm_eps"], c["post_norm_eps"]
            xv = puli.embed(ver_ids); nv = ver_ids.shape[1]; seen_v = []
            for li, (L, kv) in enumerate(zip(puli.layers, cache)):
                hv = mx.fast.rms_norm(xv, L["input_layernorm"], eps); at = kv.offset
                qv = mx.fast.rms_norm(L["q_proj"](hv).reshape(1, nv, 32, 128), None, eps).transpose(0, 2, 1, 3) * c["qk_scale_factor"]
                kv_k = mx.fast.rms_norm(L["k_proj"](hv).reshape(1, nv, 2, 128), None, eps).transpose(0, 2, 1, 3)
                kv_v = L["v_proj"](hv).reshape(1, nv, 2, 128).transpose(0, 2, 1, 3)
                if L["rope"]:
                    qv = mx.fast.rope(qv, 128, traditional=False, base=L["rope"], scale=1.0, offset=at)
                    kv_k = mx.fast.rope(kv_k, 128, traditional=False, base=L["rope"], scale=1.0, offset=at)
                mask = kv.make_mask(nv, window_size=c["sliding_window"], return_array=True) if L["local"] else kv.make_mask(nv, return_array=False, window_size=None)
                kv_k, kv_v = kv.update_and_fetch(kv_k.astype(mx.float16), kv_v.astype(mx.float16))
                yv = mx.fast.scaled_dot_product_attention(qv.astype(mx.float16), kv_k, kv_v, scale=128 ** -0.5, mask=mask)
                yv = yv.transpose(0, 2, 1, 3).reshape(1, nv, -1).astype(mx.float32) * mx.sigmoid(L["self_attn_gate"](hv))
                xv = xv + mx.fast.rms_norm(L["o_proj"](yv), L["post_attention_layernorm"], pe)
                hv = mx.fast.rms_norm(xv, L["pre_feedforward_layernorm"], eps); gv = L["mlp_gate"](hv)
                yv = L["down_proj"](gv * mx.sigmoid(gv) * L["up_proj"](hv))
                xv = xv + mx.fast.rms_norm(yv, L["post_feedforward_layernorm"], pe)
                if li in taps: seen_v.append(xv)
                mx.eval(xv, kv.state)
            y = puli.head(mx.fast.rms_norm(xv, puli.norm, eps))
            h = mx.concatenate(seen_v, -1)
        y_ids = y.argmax(-1)
        mx.eval(guess, y_ids, h)
        g_list = guess[0].tolist()
        y_list = y_ids[0].tolist()
        good = next((i for i in range(guesses) if g_list[i] != y_list[i]), guesses)
        extra = y_list[good]
        dflash_mod._trim_recent_cache(cache, guesses - good)
        h = h[:, : good + 1]
        new_toks = g_list[:good] + [extra]
        out.extend(new_toks)
        last = new_toks[-1]
        steps += 1
        total_acc += good
        if any(t in (200001, 200008) for t in new_toks):
            break
    dec_dt = time.perf_counter() - t_dec
    tps = (len(out) - 1) / max(dec_dt, 1e-6)
    avg_step = (len(out) - 1) / max(steps, 1)
    print(
        f"  [DFlash-2 GUESSES={guesses:2d} (W={guesses+1:2d})] {len(out):3d} tok in {dec_dt:5.2f}s = {tps:5.1f} tok/s "
        f"| avg_tok/step={avg_step:.2f} (acc={total_acc/max(steps,1):.2f}/{guesses}) | pf={pf_dt:.2f}s | peak={mx.get_peak_memory()/1e9:.2f} GB"
    )
    return out


def main():
    def cached_snap(repo_id: str) -> Path:
        base = Path.home() / ".cache/huggingface/hub" / ("models--" + repo_id.replace("/", "--")) / "snapshots"
        snaps = sorted([d for d in base.iterdir() if d.is_dir()], key=lambda d: d.stat().st_mtime, reverse=True)
        assert snaps, f"No cached snapshot for {repo_id}"
        return snaps[0]

    puli_dir = cached_snap("LoyalAI/Loyal-Puli-1.5-30B")
    puli30_dir = cached_snap("LoyalAI/Loyal-Puli-30B")
    df_dir = cached_snap("seudonym/Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit")

    dflash_mod = load_module("dflash_mlx", puli30_dir / "dflash_mlx.py")
    puli_mod = load_module("puli_mlx", puli30_dir / "puli_mlx.py")

    tok = AutoTokenizer.from_pretrained(str(puli_dir), local_files_only=True)
    prompt = "Write a clean Python implementation of Dijkstra's shortest path algorithm using heapq with type annotations."
    prompt_ids = list(tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        return_dict=False,
        reasoning_strength="low",
        add_generation_prompt=True,
    ))
    print(f"Prompt tokens: {len(prompt_ids)}")

    t0 = time.perf_counter()
    puli = puli_mod.Puli(puli_dir)
    print(f"Loaded Puli-1.5 in {time.perf_counter()-t0:.1f}s | Peak RAM: {mx.get_peak_memory()/1e9:.2f} GB")

    ref_toks = dump_golden_ref(puli, prompt_ids)
    print("Target greedy sample:", repr(tok.decode(ref_toks[:36])))
    mx.clear_cache()

    print("\nLoading pre-quantized 4-bit DFlash-2 drafter (1.87 GB)...")
    t1 = time.perf_counter()
    drafter = load_prequant_dflash2(df_dir, dflash_mod, puli.c)
    print(f"Loaded DFlash-2 in {time.perf_counter()-t1:.1f}s | Combined Peak RAM: {mx.get_peak_memory()/1e9:.2f} GB")

    for g in (3, 7, 11, 15):
        out = bench_dflash(puli, drafter, dflash_mod, puli_mod, prompt_ids, guesses=g, max_new=128)
        match = (out[: min(len(out), len(ref_toks))] == ref_toks[: min(len(out), len(ref_toks))])
        print(f"    Lossless match vs T=1 greedy (first {min(len(out), len(ref_toks))} tok): {'EXACT MATCH' if match else 'DIFF (check softcap/mult)'}")
        mx.clear_cache()


if __name__ == "__main__":
    main()
