#!/usr/bin/env python3
"""
Hard Generative Benchmark + Live SSE Speed Probe for OpenAI-compatible servers:
  - 10 executable Python algorithmic tasks (sandboxed unit tests)
  - 10 multi-step arithmetic / GSM8K-style reasoning tasks (exact final answer)
  -  5 strict JSON tool-call schema tasks (no markdown, exact keys & types)
  -  3 warmed SSE streaming speed probes (TTFT + pure decode tok/s)
"""
import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

CODE_TASKS = [
    (
        "lru_cache",
        "Write a Python class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key: int) -> int` (returns -1 if missing), `put(self, key: int, value: int) -> None`, and `clear(self) -> None`. Return ONLY Python code.",
        """
c = LRUCache(2)
c.put(1, 10); c.put(2, 20)
assert c.get(1) == 10
c.put(3, 30)
assert c.get(2) == -1
assert c.get(3) == 30
c.put(3, 300)
assert c.get(3) == 300
c.clear()
assert c.get(1) == -1 and c.get(3) == -1
""",
    ),
    (
        "merge_intervals",
        "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping intervals and returns them sorted by start. Return ONLY Python code.",
        """
assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge_intervals([[4,5],[1,4]]) == [[1,5]]
assert merge_intervals([]) == []
assert merge_intervals([[5,7],[1,2],[2,5]]) == [[1,7]]
""",
    ),
    (
        "topo_sort",
        "Write a Python function `topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` for directed graph nodes `0..n-1` where `(u, v)` means `u` must precede `v`. Return any valid topological ordering, or `[]` if a cycle exists. Return ONLY Python code.",
        """
r1 = topo_sort(4, [(0,1),(0,2),(1,3),(2,3)])
assert len(r1) == 4 and set(r1) == {0,1,2,3}
pos = {v: i for i, v in enumerate(r1)}
assert pos[0] < pos[1] and pos[0] < pos[2] and pos[1] < pos[3] and pos[2] < pos[3]
assert topo_sort(3, [(0,1),(1,2),(2,0)]) == []
assert len(topo_sort(3, [])) == 3
""",
    ),
    (
        "eval_expr",
        "Write a Python function `eval_expr(s: str) -> int` that evaluates a math expression containing non-negative integers, `+`, `-`, `*`, `/` (truncating toward zero), parentheses `(...)`, and spaces WITHOUT using `eval` or `exec`. Return ONLY Python code.",
        """
assert eval_expr("3 + 2 * 2") == 7
assert eval_expr(" (1 + (4 + 5 + 2) - 3) + (6 + 8) ") == 23
assert eval_expr("14 - 3 / 2") == 13
assert eval_expr("(2 + 3) * (4 - 6)") == -10
assert eval_expr("100 / (2 + 3) * 2") == 40
""",
    ),
    (
        "min_window",
        "Write a Python function `min_window(s: str, t: str) -> str` returning the shortest substring of `s` containing every character of `t` (with multiplicity), or `''` if none exists. Return ONLY Python code.",
        """
assert min_window("ADOBECODEBANC", "ABC") == "BANC"
assert min_window("a", "a") == "a"
assert min_window("a", "aa") == ""
assert min_window("aaflslflsldkalskaaa", "aaa") == "aaa"
""",
    ),
    (
        "dijkstra",
        "Write a Python function `shortest_paths(n: int, edges: list[tuple[int, int, int]], src: int) -> list[int]` for a directed graph with non-negative weights `(u, v, w)` returning shortest distances from `src` to each node `0..n-1` (use `-1` for unreachable). Return ONLY Python code.",
        """
assert shortest_paths(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0) == [0, 3, 1, 4]
assert shortest_paths(3, [(0,1,5)], 0) == [0, 5, -1]
assert shortest_paths(1, [], 0) == [0]
""",
    ),
    (
        "trie",
        "Write a Python class `Trie` with `insert(word: str)`, `search(word: str) -> bool`, `starts_with(prefix: str) -> bool`, and `delete(word: str) -> bool` (returns True if word existed and was removed, False otherwise, without breaking other words sharing prefixes). Return ONLY Python code.",
        """
tr = Trie()
tr.insert("apple"); tr.insert("app")
assert tr.search("apple") and tr.search("app") and tr.starts_with("ap")
assert tr.delete("app") is True
assert not tr.search("app") and tr.search("apple") and tr.starts_with("app")
assert tr.delete("app") is False
assert tr.delete("apple") is True
assert not tr.starts_with("a")
""",
    ),
    (
        "median_two_sorted",
        "Write a Python function `find_median(a: list[int], b: list[int]) -> float` that returns the median of two sorted integer arrays in O(log(min(m, n))) time. Return ONLY Python code.",
        """
assert find_median([1, 3], [2]) == 2.0
assert find_median([1, 2], [3, 4]) == 2.5
assert find_median([], [1]) == 1.0
assert find_median([0, 0], [0, 0]) == 0.0
assert find_median([1, 2, 5, 9], [3, 4, 6, 7, 8]) == 5.0
""",
    ),
    (
        "wildcard_match",
        "Write a Python function `is_match(s: str, p: str) -> bool` implementing wildcard matching where `?` matches any single character and `*` matches any sequence of characters (including empty), matching the entire string `s`. Return ONLY Python code.",
        """
assert is_match("aa", "a") is False
assert is_match("aa", "*") is True
assert is_match("cb", "?a") is False
assert is_match("adceb", "*a*b") is True
assert is_match("acdcb", "a*c?b") is False
assert is_match("", "***") is True
""",
    ),
    (
        "rle_codec",
        "Write Python functions `encode(s: str) -> str` and `decode(s: str) -> str` for run-length encoding of ASCII letters where consecutive runs of length >= 1 become `<count><char>` (e.g. `'aaabbc'` -> `'3a2b1c'`, `''` -> `''`) and `decode` handles multi-digit counts like `'12a3b'`. Return ONLY Python code.",
        """
assert encode("aaabbc") == "3a2b1c"
assert encode("") == ""
assert decode("12a3b") == "aaaaaaaaaaaabbb"
for s in ["", "a", "zzzzzzzzzzzzxyyy", "abbbbbbbbbbbbbbbbc"]:
    assert decode(encode(s)) == s
""",
    ),
]

MATH_TASKS = [
    ("m1", "A server processes 48 requests per second for 25 minutes, then suffers a slowdown and processes 30 requests per second for 15 minutes. How many total requests did it process? End your reply with `FINAL: <number>`.", 99000),
    ("m2", "A store buys 120 jackets at $45 each. It sells 75 jackets at $70 each, 30 jackets at $55 each, and the rest at $35 each. What is the total profit in dollars? End your reply with `FINAL: <number>`.", 2025),
    ("m3", "Two trains start 540 km apart and travel toward each other. Train A travels at 72 km/h and Train B leaves 1 hour later at 90 km/h. How many hours after Train A starts do they meet? Give an exact decimal or integer. End your reply with `FINAL: <number>`.", 3.8889),
    ("m4", "If 3x + 5y = 47 and 2x - y = 14, what is the value of x^2 + y^2? End your reply with `FINAL: <number>`.", 97),
    ("m5", "A tank is filled by Pipe A in 6 hours and by Pipe B in 10 hours, while Drain C empties it in 15 hours. Starting empty, all three are opened together for 2 hours, then Drain C is closed. How many additional hours are needed to fill the tank? Give an exact decimal. End your reply with `FINAL: <number>`.", 2.25),
    ("m6", "How many integers between 1 and 1000 inclusive are divisible by 3 or 5, but NOT by 15? End your reply with `FINAL: <number>`.", 401),
    ("m7", "A GPU cluster costs $18,000 and depreciates by 20% in year 1 and 25% of its remaining value in year 2. What is its value after year 2 in dollars? End your reply with `FINAL: <number>`.", 10800),
    ("m8", "In a class of 40 students, 24 take Python, 18 take Rust, and 7 take neither. How many students take BOTH Python and Rust? End your reply with `FINAL: <number>`.", 9),
    ("m9", "A car averages 60 km/h for the first 180 km and 90 km/h for the next 180 km. What is its average speed for the entire 360 km trip in km/h? End your reply with `FINAL: <number>`.", 72),
    ("m10", "What is the remainder when 7^100 is divided by 13? End your reply with `FINAL: <number>`.", 9),
]

JSON_TASKS = [
    (
        "j1_weather",
        'Output ONLY a valid JSON object (no markdown fences, no prose) representing a tool call to `get_weather` with arguments `city`="Bengaluru", `units`="celsius", `days`=5. Schema: {"tool": string, "arguments": {"city": string, "units": string, "days": integer}}.',
        lambda o: o.get("tool") == "get_weather" and isinstance(o.get("arguments"), dict) and o["arguments"].get("city") == "Bengaluru" and o["arguments"].get("units") == "celsius" and o["arguments"].get("days") == 5 and type(o["arguments"].get("days")) is int,
    ),
    (
        "j2_sql_filter",
        'Output ONLY a valid JSON object (no markdown fences, no prose) with keys `table` ("orders"), `filters` (array of 2 objects: status="paid" and amount_gt=500), and `limit` (integer 25). Schema: {"table": string, "filters": [{"field": string, "op": string, "value": any}], "limit": integer}.',
        lambda o: o.get("table") == "orders" and isinstance(o.get("filters"), list) and len(o["filters"]) == 2 and o.get("limit") == 25 and all(isinstance(f, dict) and {"field", "op", "value"}.issubset(f.keys()) for f in o["filters"]),
    ),
    (
        "j3_nested_k8s",
        'Output ONLY a valid JSON object (no markdown fences, no prose) for a deployment spec: {"name": "api-gw", "replicas": 3, "ports": [80, 443], "autoscaling": {"enabled": true, "min": 2, "max": 10}}.',
        lambda o: o == {"name": "api-gw", "replicas": 3, "ports": [80, 443], "autoscaling": {"enabled": True, "min": 2, "max": 10}},
    ),
    (
        "j4_extract",
        'Extract entities from "Invoice #INV-9042 dated 2026-11-18 from Acme Corp for $1,245.50 (unpaid)" as ONLY a valid JSON object (no markdown fences, no prose) matching: {"invoice_id": string, "date": string, "vendor": string, "amount": number, "paid": boolean}.',
        lambda o: o.get("invoice_id") == "INV-9042" and o.get("date") == "2026-11-18" and o.get("vendor") == "Acme Corp" and abs(float(o.get("amount", 0)) - 1245.5) < 1e-6 and o.get("paid") is False,
    ),
    (
        "j5_multi_tool",
        'Output ONLY a valid JSON object (no markdown fences, no prose) with key `calls` containing a list of 2 tool calls: first `search_docs` with `query`="metal sram", second `open_file` with `path`="engine.swift" and `line`=42. Schema: {"calls": [{"name": string, "args": object}]}.',
        lambda o: isinstance(o.get("calls"), list) and len(o["calls"]) == 2 and o["calls"][0].get("name") == "search_docs" and o["calls"][0].get("args", {}).get("query") == "metal sram" and o["calls"][1].get("name") == "open_file" and o["calls"][1].get("args", {}).get("path") == "engine.swift" and o["calls"][1].get("args", {}).get("line") == 42,
    ),
]


def chat_complete(url, model, prompt, max_tokens=512):
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }).encode()
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode())
    dt = time.perf_counter() - t0
    text = data["choices"][0]["message"].get("content") or ""
    usage = data.get("usage") or {}
    return text, usage, dt


def stream_speed_probe(url, model, prompt, max_tokens=160):
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    comp_tokens = None
    with urllib.request.urlopen(req, timeout=240) as resp:
        for raw in resp:
            ln = raw.decode("utf-8", errors="ignore").strip()
            if not ln.startswith("data:"):
                continue
            body = ln[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except Exception:
                continue
            if obj.get("usage") and obj["usage"].get("completion_tokens"):
                comp_tokens = int(obj["usage"]["completion_tokens"])
            ch = obj.get("choices") or []
            if ch:
                delta = ch[0].get("delta") or {}
                if delta.get("content"):
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
    t_end = time.perf_counter()
    n_tok = comp_tokens if (comp_tokens and comp_tokens > 1) else chunks
    ttft = (t_first - t0) if t_first else (t_end - t0)
    dec_dt = max((t_end - t_first) if t_first else (t_end - t0), 1e-6)
    dec_tps = max(n_tok - 1, 1) / dec_dt
    return ttft, dec_tps, n_tok


def extract_python(text):
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S | re.I)
    return m.group(1).strip() if m else text.strip()


def run_python_test(code_str, test_str):
    script = code_str + "\n\n" + test_str + "\nprint('PASS')\n"
    try:
        r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=5)
        return r.returncode == 0 and "PASS" in r.stdout
    except Exception:
        return False


def check_math(text, gold):
    m = re.findall(r"FINAL\s*:\s*\$?\s*(-?\d+(?:,\d+)*(?:\.\d+)?)", text, re.I)
    if not m:
        nums = re.findall(r"-?\d+(?:,\d+)*(?:\.\d+)?", text)
        if not nums:
            return False
        cand = nums[-1]
    else:
        cand = m[-1]
    try:
        val = float(cand.replace(",", ""))
        return abs(val - gold) <= max(1e-2, abs(gold) * 2e-3)
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", default="bench_results/gen_30b.json")
    args = ap.parse_args()

    print(f"\n=== Hard Generative + Speed Benchmark [{args.label}] ({args.url}) ===", flush=True)

    # Warmup + 3 live SSE streaming speed probes
    _ = stream_speed_probe(args.url, args.model, "Count from 1 to 10.", max_tokens=32)
    probes = [
        "Explain how CPU L1/L2 caches and branch predictors work in 6 concise bullet points.",
        "Write a clean Python implementation of a min-heap priority queue with push, pop, and peek methods.",
        "Compare TCP vs QUIC across handshake latency, head-of-line blocking, and connection migration.",
    ]
    ttfts, tpss = [], []
    for pr in probes:
        ttft, tps, ntok = stream_speed_probe(args.url, args.model, pr, max_tokens=160)
        ttfts.append(ttft); tpss.append(tps)
        print(f"  [SpeedProbe] {ntok:3d} tok | TTFT={ttft*1000:5.0f} ms | Decode={tps:5.1f} tok/s", flush=True)

    code_pass, code_det = 0, {}
    for name, prompt, tests in CODE_TASKS:
        txt, _, _ = chat_complete(args.url, args.model, prompt, max_tokens=640)
        ok = run_python_test(extract_python(txt), tests)
        code_pass += int(ok)
        code_det[name] = ok
        print(f"  [Code:{name:17s}] {'PASS' if ok else 'FAIL'}", flush=True)

    math_pass, math_det = 0, {}
    for name, prompt, gold in MATH_TASKS:
        txt, _, _ = chat_complete(args.url, args.model, prompt, max_tokens=512)
        ok = check_math(txt, gold)
        math_pass += int(ok)
        math_det[name] = ok
        print(f"  [Math:{name:4s}] {'PASS' if ok else 'FAIL'}", flush=True)

    json_pass, json_det = 0, {}
    for name, prompt, validator in JSON_TASKS:
        txt, _, _ = chat_complete(args.url, args.model, prompt, max_tokens=256)
        raw = txt.strip()
        ok = False
        if not raw.startswith("```"):
            try:
                ok = bool(validator(json.loads(raw)))
            except Exception:
                ok = False
        json_pass += int(ok)
        json_det[name] = ok
        print(f"  [JSON:{name:14s}] {'PASS' if ok else 'FAIL'}", flush=True)

    tot = code_pass + math_pass + json_pass
    res = {
        "code": f"{code_pass}/{len(CODE_TASKS)}",
        "math": f"{math_pass}/{len(MATH_TASKS)}",
        "json": f"{json_pass}/{len(JSON_TASKS)}",
        "total_pct": round(100.0 * tot / 25.0, 1),
        "decode_tok_s": round(sum(tpss) / len(tpss), 1),
        "ttft_ms": round(1000.0 * sum(ttfts) / len(ttfts), 0),
        "code_detail": code_det,
        "math_detail": math_det,
        "json_detail": json_det,
    }
    print(f"RESULT [{args.label}]: Code={res['code']} | Math={res['math']} | JSON={res['json']} | Total={res['total_pct']}% | Live Decode={res['decode_tok_s']} tok/s | TTFT={res['ttft_ms']:.0f} ms", flush=True)

    out_p = Path(args.out)
    data = json.loads(out_p.read_text()) if out_p.exists() else {}
    data[args.label] = res
    out_p.write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
