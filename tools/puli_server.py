#!/usr/bin/env python3
"""
Zero-dependency OpenAI-compatible HTTP server for FlashPuli v3.0 (30B + Native Metal DFlash-2).
Endpoints:
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions  (streaming SSE + non-streaming JSON, reasoning_content + content)
"""
import argparse
import json
import re
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from transformers import AutoTokenizer


def cached_snap(repo_id: str) -> Path:
    base = Path.home() / ".cache/huggingface/hub" / ("models--" + repo_id.replace("/", "--")) / "snapshots"
    snaps = sorted([d for d in base.iterdir() if d.is_dir()], key=lambda d: d.stat().st_mtime, reverse=True)
    assert snaps, f"No cached snapshot for {repo_id}"
    return snaps[0]


_USER_REPLY_RE = re.compile(r"<\|eom\|>\s*(?:<\|start\|>assistant)?\s*(?:to=user)?<\|message\|>")
_SELF_HDR_RE = re.compile(r"^\s*to=self<\|message\|>")
_DIRECT_USER_RE = re.compile(r"^\s*(?:to=user)?<\|message\|>")
_SPECIALS = ("<|eot|>", "<|end_of_text|>", "<|eom|>", "<|start|>", "<|message|>")

def _normalize_messages(raw_messages: list[dict]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for m in raw_messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("type") in ("text", "input_text", "output_text"):
                    parts.append(str(item.get("text", "")))
            content = "\n".join(x for x in parts if x)
        elif content is None:
            content = ""
        else:
            content = str(content)

        if role == "developer":
            role = "system"
        elif role == "tool":
            role = "user"
            name = m.get("name") or m.get("tool_call_id") or "tool"
            content = f"[Tool output ({name})]\n{content}"
        elif role not in ("system", "user", "assistant"):
            role = "user"
        out.append({"role": role, "content": content})
    return out



class EngineBackend:
    def __init__(self, bin_path: str, target_path: str, draft_path: str, ctx: int, default_guesses: int, default_think_budget: int):
        puli_dir = cached_snap("LoyalAI/Loyal-Puli-1.5-30B")
        self.tok = AutoTokenizer.from_pretrained(str(puli_dir), local_files_only=True)
        self.default_guesses = default_guesses
        self.default_think_budget = default_think_budget
        self.stop_ids = {200001, 200008}
        self.no_think_suffix = self.tok.encode(" to=user", add_special_tokens=False) + [200023]
        self.force_exit_ids = [200007, 200022] + self.tok.encode("assistant to=user", add_special_tokens=False) + [200023]
        self.kv_ids: list[int] = []
        self.lock = threading.Lock()

        self.proc = subprocess.Popen(
            [bin_path, target_path, draft_path, "--serve", "--ctx", str(ctx)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        ready = self.proc.stdout.readline().strip()
        if not ready.startswith("READY"):
            raise RuntimeError(f"Engine failed to start: {ready!r}")
        _, self.load_ms, self.max_seq = ready.split()
        print(f"FlashPuli v3.0 server engine loaded in {self.load_ms} ms (ctx={self.max_seq})", flush=True)

    def _send(self, cmd: str):
        assert self.proc.stdin is not None
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def stream_chat(self, req: dict):
        messages = _normalize_messages(req.get("messages") or [])
        req_model = str(req.get("model") or "")
        max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 1024)
        temp = float(req.get("temperature", 0.6))
        top_p = float(req.get("top_p", 0.95))
        no_think = bool(req.get("no_think", req_model.endswith("-fast")))
        reasoning_strength = str(req.get("reasoning_strength", "low"))
        guesses = int(req.get("guesses", self.default_guesses))
        adaptive = bool(req.get("adaptive", True))
        think_budget = 0 if no_think else int(req.get("think_budget", self.default_think_budget))
        stop_seqs = req.get("stop") or []
        if isinstance(stop_seqs, str):
            stop_seqs = [stop_seqs]

        full_ids = list(
            self.tok.apply_chat_template(
                messages,
                tokenize=True,
                return_dict=False,
                reasoning_strength=reasoning_strength,
                add_generation_prompt=True,
            )
        )
        if no_think:
            full_ids.extend(self.no_think_suffix)

        with self.lock:
            fids = ",".join(str(x) for x in self.force_exit_ids)
            self._send(
                f"CONFIG temp={temp} top_p={top_p} adaptive={1 if adaptive else 0} "
                f"think_budget={think_budget} force_ids={fids}"
            )
            assert self.proc.stdout.readline().strip() == "OK"

            if self.kv_ids and len(full_ids) >= len(self.kv_ids) and full_ids[: len(self.kv_ids)] == self.kv_ids:
                delta = full_ids[len(self.kv_ids) :]
            else:
                if self.kv_ids:
                    self._send("RESET")
                    assert self.proc.stdout.readline().strip() == "OK"
                self.kv_ids = []
                delta = full_ids

            self._send(f"APPEND {max_tokens} {guesses} " + " ".join(str(x) for x in delta))

            gen_ids: list[int] = []
            pf_n, pf_ms = len(delta), 0.0
            mode = "direct" if no_think else "detect"
            r_pos, c_pos = 0, 0
            r_start, c_start = 0, 0
            finish_reason = "stop"

            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError("Engine exited unexpectedly")
                parts = line.strip().split()
                if not parts:
                    continue
                tag = parts[0]

                if tag == "PF":
                    pf_n, pf_ms = int(parts[1]), float(parts[2])
                elif tag == "TOK":
                    for x in parts[4:]:
                        tid = int(x)
                        if tid in self.stop_ids:
                            continue
                        gen_ids.append(tid)
                    decoded = self.tok.decode(gen_ids, skip_special_tokens=False)

                    if mode == "detect":
                        m_self = _SELF_HDR_RE.match(decoded)
                        m_dir = _DIRECT_USER_RE.match(decoded)
                        if m_self:
                            mode = "think"
                            r_start = m_self.end()
                            r_pos = r_start
                        elif m_dir:
                            mode = "answer"
                            c_start = m_dir.end()
                            c_pos = c_start
                        elif len(gen_ids) >= 6 and "<|message|>" not in decoded:
                            mode = "direct"
                            c_start = 0
                            c_pos = 0

                    if mode == "think":
                        m_u = _USER_REPLY_RE.search(decoded)
                        if m_u:
                            # Flush remaining reasoning before `<|eom|>`
                            rem_r = decoded[r_pos : m_u.start()]
                            if rem_r:
                                yield ("reasoning", rem_r)
                            mode = "answer"
                            c_start = m_u.end()
                            c_pos = c_start
                        else:
                            # Hold back a small tail in case `<|eom|>` is mid-token
                            eom_idx = decoded.find("<|eom|>", r_pos)
                            safe_end = eom_idx if eom_idx != -1 else len(decoded)
                            chunk_r = decoded[r_pos:safe_end]
                            if chunk_r:
                                yield ("reasoning", chunk_r)
                                r_pos = safe_end

                    if mode in ("answer", "direct"):
                        chunk_c = decoded[c_pos:]
                        for sp in _SPECIALS:
                            chunk_c = chunk_c.replace(sp, "")
                        if chunk_c:
                            yield ("content", chunk_c)
                            c_pos = len(decoded)

                elif tag == "DONE":
                    kv_pos = int(parts[1])
                    total_gen = int(parts[2])
                    dec_ms = float(parts[3])
                    df_steps = int(parts[4])
                    avg_tok = float(parts[5])
                    avg_d = float(parts[6])
                    avg_v = float(parts[7])
                    t1_steps = int(parts[8]) if len(parts) > 8 else 0
                    self.kv_ids = (full_ids + gen_ids)[:kv_pos]
                    if total_gen >= max_tokens:
                        finish_reason = "length"
                    tps = (max(total_gen - 1, 1) * 1000.0) / max(dec_ms, 1e-3)
                    pf_tps = (pf_n * 1000.0) / max(pf_ms, 1e-3)
                    yield (
                        "done",
                        {
                            "finish_reason": finish_reason,
                            "prompt_tokens": len(full_ids),
                            "prefilled_tokens": pf_n,
                            "completion_tokens": total_gen,
                            "prefill_ms": round(pf_ms, 1),
                            "prefill_tps": round(pf_tps, 2),
                            "decode_ms": round(dec_ms, 1),
                            "decode_tps": round(tps, 2),
                            "df2_steps": df_steps,
                            "df2_avg_tok_per_step": round(avg_tok, 2),
                            "t1_steps": t1_steps,
                            "draft_ms": round(avg_d, 1),
                            "verify_ms": round(avg_v, 1),
                        },
                    )
                    break
                elif tag == "ERR":
                    raise RuntimeError(line.strip())

    def close(self):
        try:
            self._send("QUIT")
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


def make_handler(engine: EngineBackend, model_name: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(f"[HTTP] {self.address_string()} - {fmt % args}", flush=True)

        def _json(self, code: int, obj: dict):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            if path == "/health":
                self._json(200, {"status": "ok", "model": model_name, "engine": "FlashPuli v3.0 + DFlash-2"})
            elif path in ("/v1/models", "/models"):
                now = int(time.time())
                self._json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {"id": model_name, "object": "model", "created": now, "owned_by": "local", "context_window": int(engine.max_seq)},
                            {"id": f"{model_name}-fast", "object": "model", "created": now, "owned_by": "local", "context_window": int(engine.max_seq)},
                        ],
                    },
                )
            else:
                self._json(404, {"error": {"message": f"Unknown path {self.path}"}})

        def do_POST(self):
            if self.path.split("?", 1)[0].rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                self._json(404, {"error": {"message": f"Unknown path {self.path}"}})
                return
            clen = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(clen)
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._json(400, {"error": {"message": f"Invalid JSON: {e}"}})
                return

            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            req_model = req.get("model") or model_name
            stream = bool(req.get("stream", False))

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                def send_sse(payload: dict):
                    try:
                        self.wfile.write(("data: " + json.dumps(payload) + "\n\n").encode("utf-8"))
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass

                send_sse({
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": req_model,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                })
                for ev, val in engine.stream_chat(req):
                    if ev == "reasoning":
                        send_sse({
                            "id": cid, "object": "chat.completion.chunk", "created": created, "model": req_model,
                            "choices": [{"index": 0, "delta": {"reasoning_content": val}, "finish_reason": None}],
                        })
                    elif ev == "content":
                        send_sse({
                            "id": cid, "object": "chat.completion.chunk", "created": created, "model": req_model,
                            "choices": [{"index": 0, "delta": {"content": val}, "finish_reason": None}],
                        })
                    elif ev == "done":
                        send_sse({
                            "id": cid, "object": "chat.completion.chunk", "created": created, "model": req_model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": val["finish_reason"]}],
                            "usage": {
                                "prompt_tokens": val["prompt_tokens"],
                                "completion_tokens": val["completion_tokens"],
                                "total_tokens": val["prompt_tokens"] + val["completion_tokens"],
                            },
                            "timings": val,
                        })
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                r_chunks, c_chunks, stats = [], [], {}
                for ev, val in engine.stream_chat(req):
                    if ev == "reasoning":
                        r_chunks.append(val)
                    elif ev == "content":
                        c_chunks.append(val)
                    elif ev == "done":
                        stats = val
                msg = {"role": "assistant", "content": "".join(c_chunks).strip()}
                if r_chunks:
                    msg["reasoning_content"] = "".join(r_chunks).strip()
                self._json(
                    200,
                    {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": req_model,
                        "choices": [{"index": 0, "message": msg, "finish_reason": stats.get("finish_reason", "stop")}],
                        "usage": {
                            "prompt_tokens": stats.get("prompt_tokens", 0),
                            "completion_tokens": stats.get("completion_tokens", 0),
                            "total_tokens": stats.get("prompt_tokens", 0) + stats.get("completion_tokens", 0),
                        },
                        "timings": stats,
                    },
                )

    return Handler


def main():
    ap = argparse.ArgumentParser(description="OpenAI-compatible server for FlashPuli v3.0 (30B + DFlash-2)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--model", default="loyal-puli-1.5-30b")
    ap.add_argument("--bin", default="/Users/vamsiy/Documents/GitHub/tile-lut/bin/flash_puli_dflash2")
    ap.add_argument("--target", default="/Users/vamsiy/Documents/GitHub/test_speed/flash_puli15_tm2.f3gp")
    ap.add_argument("--draft", default="/Users/vamsiy/Documents/GitHub/test_speed/dflash2_puli15.df2")
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--guesses", type=int, default=7)
    ap.add_argument("--think_budget", type=int, default=256)
    args = ap.parse_args()

    engine = EngineBackend(args.bin, args.target, args.draft, args.ctx, args.guesses, args.think_budget)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine, args.model))
    print(f"OpenAI API listening on http://{args.host}:{args.port}/v1 (model={args.model})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        srv.server_close()
        engine.close()


if __name__ == "__main__":
    main()
