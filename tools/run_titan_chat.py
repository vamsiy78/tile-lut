#!/usr/bin/env python3
"""Interactive / Single-Prompt Streaming CLI for FlashTitan-320B (GLM-5.3-Flash)."""
import argparse, subprocess, sys
from transformers import AutoTokenizer

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="models/glm53_titan")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--max_new", type=int, default=256)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top_p", type=float, default=1.0, help="Dynamic expert top-P (e.g. 0.90 speeds up ~1.3x)")
    ap.add_argument("--ram_slots", type=int, default=1150, help="Global NVMe LRU slots (~7.25 GB @ 1150)")
    ap.add_argument("--ctx", type=int, default=8192)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained("zai-org/GLM-5.3-Flash")
    prompt = args.prompt or input("Prompt> ")
    if hasattr(tok, "apply_chat_template"):
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True)
    else:
        ids = tok(prompt, add_special_tokens=True)["input_ids"]

    cmd = [
        "./bin/flash_titan_320b", args.model_dir,
        "--prompt_ids", ",".join(str(x) for x in ids),
        "--max_new", str(args.max_new),
        "--temp", str(args.temp),
        "--top_p", str(args.top_p),
        "--ram_slots", str(args.ram_slots),
        "--ctx", str(args.ctx),
        "--stream_ids",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1)
    gen_ids = []
    printed = ""
    for line in proc.stdout:
        tid = int(line.strip())
        gen_ids.append(tid)
        text = tok.decode(gen_ids, skip_special_tokens=True)
        delta = text[len(printed):]
        if delta:
            sys.stdout.write(delta)
            sys.stdout.flush()
            printed = text
    proc.wait()
    print()

if __name__ == "__main__":
    main()
