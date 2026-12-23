import argparse
import json
import math
import os
import random
import subprocess
import time
from collections import defaultdict
from datasets import load_dataset
from transformers import AutoTokenizer

ENGINE = "/Users/vamsiy/Documents/GitHub/tile-lut/bin/flash3b_lut_moe_engine"
MODEL  = "/Users/vamsiy/Documents/GitHub/test_speed/flash3b_qwen3_30b_a3b.f3bm"
REPO   = "Qwen/Qwen3-30B-A3B-Instruct-2507"
DEFAULT_OUT = "/Users/vamsiy/Documents/GitHub/tile-lut/lut/eval/results_30b_moe.json"


def wilson_half_width(ok, n, z=1.95996):
    if n == 0:
        return 0.0
    p = ok / n
    denom = 1.0 + z * z / n
    hw = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return hw * 100.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["tight", "full", "quick"], default="tight")
    ap.add_argument("--tasks", default="arc_c,arc_e,mmlu,boolq")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--engine", default=ENGINE)
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()

    limits = {
        "quick": {"arc_e": 100,  "arc_c": 100,  "mmlu": 114,   "boolq": 100},
        "tight": {"arc_e": 500,  "arc_c": None, "mmlu": 570,   "boolq": 500},
        "full":  {"arc_e": None, "arc_c": None, "mmlu": None,  "boolq": None},
    }[args.preset]

    tok = AutoTokenizer.from_pretrained(REPO)

    def single_id(s):
        ids = tok.encode(s, add_special_tokens=False)
        assert len(ids) == 1, f"Expected single token for {s!r}, got {ids}"
        return ids[0]

    LETTERS = ["A", "B", "C", "D", "E"]
    ABCDE = [single_id(" " + ch) for ch in LETTERS]
    YESNO = [single_id(" Yes"), single_id(" No")]

    state = {}
    if os.path.exists(args.out):
        state = json.loads(open(args.out).read())
    run_key = f"{args.preset}"
    results = state.setdefault(run_key, {})

    def save_state():
        tmp = args.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(state, f, indent=2)
        os.replace(tmp, args.out)

    proc = subprocess.Popen(
        [args.engine, args.model, "--eval_stdin"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
    )
    ready = proc.stdout.readline().strip()
    assert ready == "READY", f"Engine startup failed: {ready}"
    print(f"Metal 30.5B engine READY | preset={args.preset} | checkpoint={args.out}\n", flush=True)

    def score_one(prompt_text, cand_ids):
        p_ids = tok.encode(prompt_text, add_special_tokens=False)
        if len(p_ids) > 960:
            p_ids = p_ids[-960:]
        proc.stdin.write(" ".join(map(str, p_ids)) + " | " + " ".join(map(str, cand_ids)) + "\n")
        proc.stdin.flush()
        out = proc.stdout.readline().strip().split()
        scores = [float(x) for x in out[:-1]]
        return max(range(len(scores)), key=lambda i: scores[i])

    def build_task_items(task):
        lim = limits[task]
        if task in ("arc_e", "arc_c"):
            subset = "ARC-Easy" if task == "arc_e" else "ARC-Challenge"
            ds = list(load_dataset("allenai/ai2_arc", subset, split="test"))
            random.Random(42).shuffle(ds)
            items = []
            for ex in ds:
                labs = ex["choices"]["label"]
                txts = ex["choices"]["text"]
                if ex["answerKey"] not in labs or len(txts) > len(LETTERS):
                    continue
                gold = labs.index(ex["answerKey"])
                opts = "\n".join(f"{LETTERS[i]}. {txts[i]}" for i in range(len(txts)))
                items.append((f"Question: {ex['question']}\n{opts}\nAnswer:", ABCDE[:len(txts)], gold))
                if lim is not None and len(items) >= lim:
                    break
            return subset, items

        if task == "mmlu":
            ds = list(load_dataset("cais/mmlu", "all", split="test"))
            if lim is None:
                chosen = ds
            else:
                by_sub = defaultdict(list)
                for ex in ds:
                    by_sub[ex["subject"]].append(ex)
                rng = random.Random(42)
                subjects = sorted(by_sub.keys())
                per_sub = max(1, lim // len(subjects))
                chosen = []
                for s in subjects:
                    arr = by_sub[s]
                    rng.shuffle(arr)
                    chosen.extend(arr[:per_sub])
            items = []
            for ex in chosen:
                c = ex["choices"]
                prompt = f"Question: {ex['question']}\nA. {c[0]}\nB. {c[1]}\nC. {c[2]}\nD. {c[3]}\nAnswer:"
                items.append((prompt, ABCDE[:4], int(ex["answer"])))
            return "MMLU", items

        if task == "boolq":
            ds = list(load_dataset("google/boolq", split="validation"))
            random.Random(42).shuffle(ds)
            if lim is not None:
                ds = ds[:lim]
            items = []
            for ex in ds:
                passage = ex["passage"][:1800]
                prompt = f"Passage: {passage}\nQuestion: {ex['question']}?\nAnswer (Yes or No):"
                items.append((prompt, YESNO, 0 if ex["answer"] else 1))
            return "BoolQ", items

        raise ValueError(f"Unknown task: {task}")

    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]
    for task in task_list:
        label, items = build_task_items(task)
        total = len(items)
        rec = results.get(task, {"label": label, "done": 0, "ok": 0, "total": total, "elapsed_s": 0.0})
        if rec.get("total") != total:
            rec = {"label": label, "done": 0, "ok": 0, "total": total, "elapsed_s": 0.0}
        results[task] = rec

        if rec["done"] >= total:
            acc = 100.0 * rec["ok"] / total
            hw = wilson_half_width(rec["ok"], total)
            print(f"  [CACHED] {label:<14}: {acc:5.2f}% ±{hw:4.2f}% ({rec['ok']}/{total}) [{rec['elapsed_s']:.1f}s]", flush=True)
            continue

        t0 = time.time()
        start_i = rec["done"]
        if start_i > 0:
            print(f"  [RESUME] {label:<14}: continuing from {start_i}/{total}...", flush=True)
        for idx in range(start_i, total):
            prompt, cands, gold = items[idx]
            pred = score_one(prompt, cands)
            rec["ok"] += int(pred == gold)
            rec["done"] = idx + 1
            if (idx + 1) % 50 == 0 or (idx + 1) == total:
                dt = time.time() - t0
                rec["elapsed_s"] = round(rec["elapsed_s"] + dt, 1)
                t0 = time.time()
                save_state()
                acc = 100.0 * rec["ok"] / rec["done"]
                hw = wilson_half_width(rec["ok"], rec["done"])
                rate = rec["elapsed_s"] / rec["done"]
                eta_m = rate * (total - rec["done"]) / 60.0
                print(f"  {label:<14}: {rec['done']:5d}/{total} | {acc:5.2f}% ±{hw:4.2f}% | {rate:.2f}s/Q | ETA {eta_m:4.1f}m", flush=True)

    proc.stdin.close()
    proc.wait()

    print("\n================================================================================")
    print(f"Qwen3-30B-A3B-Instruct-2507 TileLUT-MoE (2.01 b/w, 8.27 GB, 45.5 tok/s) [{args.preset}]")
    accs = []
    for task in task_list:
        r = results[task]
        acc = 100.0 * r["ok"] / r["total"]
        hw = wilson_half_width(r["ok"], r["total"])
        accs.append(acc)
        print(f"  {r['label']:<14}: {acc:5.2f}% ±{hw:4.2f}% ({r['ok']}/{r['total']})")
    if accs:
        print(f"  {'4-Task AVG':<14}: {sum(accs)/len(accs):5.2f}%")
    print("================================================================================")


if __name__ == "__main__":
    main()
