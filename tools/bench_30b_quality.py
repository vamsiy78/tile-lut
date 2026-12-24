#!/usr/bin/env python3
"""
Apples-to-apples 30B quality & speed benchmark:
  - Logit-exact MCQ suite: MMLU-200, ARC-Challenge-200, BoolQ-100 (500 items, seed=42)
  - Supports backends: flash3b (--eval_stdin), llama (llama-server /completion), mlx (mlx_lm)
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer


def build_suite(n_mmlu=200, n_arc=200, n_boolq=100, seed=42):
    tasks = {}

    ds_m = list(load_dataset("cais/mmlu", "all", split="test"))
    random.Random(seed).shuffle(ds_m)
    tasks["MMLU"] = [
        (
            f"The following is a multiple choice question about {ex['subject'].replace('_', ' ')}.\n\n"
            f"{ex['question']}\nA. {ex['choices'][0]}\nB. {ex['choices'][1]}\nC. {ex['choices'][2]}\nD. {ex['choices'][3]}\nAnswer:",
            [" A", " B", " C", " D"],
            int(ex["answer"]),
        )
        for ex in ds_m[:n_mmlu]
    ]

    ds_a = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"))
    random.Random(seed).shuffle(ds_a)
    arc_items = []
    letters = ["A", "B", "C", "D", "E"]
    for ex in ds_a:
        if len(arc_items) >= n_arc:
            break
        labels, texts = ex["choices"]["label"], ex["choices"]["text"]
        if ex["answerKey"] not in labels or len(texts) > 5:
            continue
        gold = labels.index(ex["answerKey"])
        opts = "\n".join(f"{letters[i]}. {t}" for i, t in enumerate(texts))
        conts = [f" {letters[i]}" for i in range(len(texts))]
        arc_items.append((f"Question: {ex['question']}\n{opts}\nAnswer:", conts, gold))
    tasks["ARC-Chal"] = arc_items

    ds_b = list(load_dataset("google/boolq", split="validation"))
    random.Random(seed).shuffle(ds_b)
    tasks["BoolQ"] = [
        (
            f"{ex['passage'][:650]}\nQuestion: {ex['question']}?\nAnswer:",
            [" yes", " no"],
            0 if ex["answer"] else 1,
        )
        for ex in ds_b[:n_boolq]
    ]
    return tasks


def eval_flash3b(bin_path, model_path, extra_args, tasks, tok):
    cmd = [bin_path, model_path, "--eval_stdin"] + extra_args
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    ready = proc.stdout.readline().strip()
    if ready != "READY":
        err = proc.stderr.read()
        raise RuntimeError(f"flash3b failed to start: got {ready!r}, stderr={err}")

    results = {}
    t0 = time.time()
    tot_toks = 0
    for tname, items in tasks.items():
        correct = 0
        t_start = time.time()
        for idx, (prompt, conts, gold) in enumerate(items):
            p_ids = tok.encode(prompt, add_special_tokens=False)
            c_ids = [tok.encode(c, add_special_tokens=False)[-1] for c in conts]
            tot_toks += len(p_ids)
            line = " ".join(map(str, p_ids)) + " | " + " ".join(map(str, c_ids)) + "\n"
            proc.stdin.write(line)
            proc.stdin.flush()
            out = proc.stdout.readline().strip().split()
            scores = [float(x) for x in out[: len(c_ids)]]
            pred = max(range(len(scores)), key=lambda k: scores[k])
            if pred == gold:
                correct += 1
            if (idx + 1) % 50 == 0 or (idx + 1) == len(items):
                acc = 100.0 * correct / (idx + 1)
                print(f"  [{tname:8s}] {idx+1:3d}/{len(items)}  acc={acc:5.1f}%  ({time.time()-t_start:5.1f}s)", flush=True)
        results[tname] = round(100.0 * correct / len(items), 2)

    proc.stdin.close()
    proc.wait()
    dt = time.time() - t0
    results["Avg"] = round(sum(results.values()) / len(results), 2)
    results["eval_sec"] = round(dt, 1)
    results["prefill_tok_s"] = round(tot_toks / max(dt, 1e-6), 1)
    return results


def eval_llama_server(server_url, tasks, tok):
    results = {}
    t0 = time.time()
    tot_toks = 0
    for tname, items in tasks.items():
        correct = 0
        t_start = time.time()
        for idx, (prompt, conts, gold) in enumerate(items):
            p_ids = tok.encode(prompt, add_special_tokens=False)
            c_ids = [tok.encode(c, add_special_tokens=False)[-1] for c in conts]
            tot_toks += len(p_ids)
            # Bias only candidate tokens by +100 so they always appear in top n_probs with exact relative logprobs
            logit_bias = [[cid, 100.0] for cid in c_ids]
            payload = json.dumps({
                "prompt": p_ids,
                "n_predict": 1,
                "temperature": 0.0,
                "n_probs": len(c_ids) + 4,
                "logit_bias": logit_bias,
                "cache_prompt": False,
            }).encode()
            req = urllib.request.Request(
                f"{server_url}/completion",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode())
            entry = data["completion_probabilities"][0]
            probs = entry.get("top_logprobs") or entry.get("top_probs") or entry.get("probs") or []
            by_id = {x["id"]: x.get("logprob", math.log(max(x.get("prob", 1e-30), 1e-30))) for x in probs}
            scores = [by_id.get(cid, -1e9) for cid in c_ids]
            pred = max(range(len(scores)), key=lambda k: scores[k])
            if pred == gold:
                correct += 1
            if (idx + 1) % 50 == 0 or (idx + 1) == len(items):
                acc = 100.0 * correct / (idx + 1)
                print(f"  [{tname:8s}] {idx+1:3d}/{len(items)}  acc={acc:5.1f}%  ({time.time()-t_start:5.1f}s)", flush=True)
        results[tname] = round(100.0 * correct / len(items), 2)
    dt = time.time() - t0
    results["Avg"] = round(sum(results.values()) / len(results), 2)
    results["eval_sec"] = round(dt, 1)
    results["prefill_tok_s"] = round(tot_toks / max(dt, 1e-6), 1)
    return results


def eval_mlx(model_id, tasks, tok):
    import mlx.core as mx
    from mlx_lm import load

    model, _ = load(model_id)
    results = {}
    t0 = time.time()
    tot_toks = 0
    for tname, items in tasks.items():
        correct = 0
        t_start = time.time()
        for idx, (prompt, conts, gold) in enumerate(items):
            p_ids = tok.encode(prompt, add_special_tokens=False)
            c_ids = [tok.encode(c, add_special_tokens=False)[-1] for c in conts]
            tot_toks += len(p_ids)
            x = mx.array([p_ids], dtype=mx.int32)
            logits = model(x)[0, -1, :]
            mx.eval(logits)
            scores = [float(logits[cid].item()) for cid in c_ids]
            pred = max(range(len(scores)), key=lambda k: scores[k])
            if pred == gold:
                correct += 1
            if (idx + 1) % 50 == 0 or (idx + 1) == len(items):
                acc = 100.0 * correct / (idx + 1)
                print(f"  [{tname:8s}] {idx+1:3d}/{len(items)}  acc={acc:5.1f}%  ({time.time()-t_start:5.1f}s)", flush=True)
        results[tname] = round(100.0 * correct / len(items), 2)
    dt = time.time() - t0
    results["Avg"] = round(sum(results.values()) / len(results), 2)
    results["eval_sec"] = round(dt, 1)
    results["prefill_tok_s"] = round(tot_toks / max(dt, 1e-6), 1)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["flash3b", "llama", "mlx"], required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--bin", default="./bin/flash3b_lut_moe_engine")
    ap.add_argument("--model", default="/Users/vamsiy/Documents/GitHub/test_speed/flash3b_qwen3_30b_a3b.f3bm")
    ap.add_argument("--extra", default="--lm_int4")
    ap.add_argument("--server_url", default="http://127.0.0.1:8081")
    ap.add_argument("--n_mmlu", type=int, default=200)
    ap.add_argument("--n_arc", type=int, default=200)
    ap.add_argument("--n_boolq", type=int, default=100)
    ap.add_argument("--out", default="bench_results/mcq_30b.json")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-30B-A3B-Instruct-2507", local_files_only=True)
    tasks = build_suite(args.n_mmlu, args.n_arc, args.n_boolq)
    print(f"\n=== Evaluating [{args.label}] ({args.backend}) on MMLU-{args.n_mmlu} / ARC-Chal-{args.n_arc} / BoolQ-{args.n_boolq} ===", flush=True)

    if args.backend == "flash3b":
        res = eval_flash3b(args.bin, args.model, args.extra.split() if args.extra.strip() else [], tasks, tok)
    elif args.backend == "llama":
        res = eval_llama_server(args.server_url, tasks, tok)
    else:
        res = eval_mlx(args.model, tasks, tok)

    print(f"RESULT [{args.label}]: MMLU={res['MMLU']:.2f}% | ARC-Chal={res['ARC-Chal']:.2f}% | BoolQ={res['BoolQ']:.2f}% | Avg={res['Avg']:.2f}% ({res['eval_sec']}s, {res['prefill_tok_s']} tok/s)", flush=True)

    out_p = Path(args.out)
    data = json.loads(out_p.read_text()) if out_p.exists() else {}
    data[args.label] = res
    out_p.write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
