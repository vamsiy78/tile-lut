#!/usr/bin/env python3
"""
Interactive streaming CLI for FlashPuli v3.0 (Loyal-Puli-1.5-30B + Native Metal DFlash-2).
Features:
  - 64x64 single-pass prefill + adaptive DFlash-2 W=8 <-> T=1 switching
  - Lossless speculative rejection sampling (--temp, --top_p)
  - Clean Muse Glimmer 1.5 channel parsing (`to=self` -> `to=user`) + --think_budget cap
  - Instant reply mode (--no_think / /nothink) + multi-turn KV prefix reuse
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path
from transformers import AutoTokenizer


def cached_snap(repo_id: str) -> Path:
    base = Path.home() / ".cache/huggingface/hub" / ("models--" + repo_id.replace("/", "--")) / "snapshots"
    snaps = sorted([d for d in base.iterdir() if d.is_dir()], key=lambda d: d.stat().st_mtime, reverse=True)
    assert snaps, f"No cached snapshot for {repo_id}"
    return snaps[0]


_USER_REPLY_RE = re.compile(r"<\|eom\|>\s*(?:<\|start\|>assistant)?\s*(?:to=user)?<\|message\|>")
_DIRECT_USER_RE = re.compile(r"^\s*(?:to=user)?<\|message\|>")


class PuliSession:
    def __init__(
        self,
        bin_path: str,
        target_path: str,
        draft_path: str,
        ctx: int,
        reasoning: str,
        guesses: int,
        max_tokens: int,
        no_think: bool,
        temp: float,
        top_p: float,
        adaptive: bool,
        think_budget: int,
    ):
        puli_dir = cached_snap("LoyalAI/Loyal-Puli-1.5-30B")
        self.tok = AutoTokenizer.from_pretrained(str(puli_dir), local_files_only=True)
        self.reasoning = reasoning
        self.guesses = guesses
        self.max_tokens = max_tokens
        self.no_think = no_think
        self.temp = temp
        self.top_p = top_p
        self.adaptive = adaptive
        self.think_budget = think_budget
        self.messages: list[dict[str, str]] = []
        self.kv_ids: list[int] = []
        self.stop_ids = {200001, 200008}
        self.no_think_suffix = self.tok.encode(" to=user", add_special_tokens=False) + [200023]
        self.force_exit_ids = [200007, 200022] + self.tok.encode("assistant to=user", add_special_tokens=False) + [200023]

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
        _, load_ms, max_seq = ready.split()
        self.sync_config()
        mode = f"DFlash-2 W={guesses + 1}{' (adaptive)' if adaptive else ''}" if guesses > 0 else "T=1"
        think_s = "off (/nothink)" if no_think else f"{reasoning} (budget={think_budget})"
        print(
            f"FlashPuli v3.0 ready in {load_ms} ms "
            f"(ctx={max_seq}, mode={mode}, temp={temp}, top_p={top_p}, reasoning={think_s})"
        )

    def _send(self, cmd: str):
        assert self.proc.stdin is not None
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def sync_config(self):
        fids = ",".join(str(x) for x in self.force_exit_ids)
        self._send(
            f"CONFIG temp={self.temp} top_p={self.top_p} "
            f"adaptive={1 if self.adaptive else 0} "
            f"think_budget={0 if self.no_think else self.think_budget} "
            f"force_ids={fids}"
        )
        ack = self.proc.stdout.readline().strip()
        assert ack == "OK", f"Unexpected CONFIG ack: {ack!r}"

    def reset(self):
        self._send("RESET")
        ack = self.proc.stdout.readline().strip()
        assert ack == "OK", f"Unexpected RESET ack: {ack!r}"
        self.messages.clear()
        self.kv_ids.clear()

    def _clear_status(self, width: int):
        if width > 0:
            sys.stdout.write("\r" + " " * width + "\r")
            sys.stdout.flush()

    def ask(self, user_text: str, show_reasoning: bool = False):
        self.messages.append({"role": "user", "content": user_text})
        full_ids = list(
            self.tok.apply_chat_template(
                self.messages,
                tokenize=True,
                return_dict=False,
                reasoning_strength=self.reasoning,
                add_generation_prompt=True,
            )
        )
        if self.no_think:
            full_ids.extend(self.no_think_suffix)

        if self.kv_ids and len(full_ids) >= len(self.kv_ids) and full_ids[: len(self.kv_ids)] == self.kv_ids:
            delta = full_ids[len(self.kv_ids) :]
        else:
            if self.kv_ids:
                self._send("RESET")
                assert self.proc.stdout.readline().strip() == "OK"
            self.kv_ids = []
            delta = full_ids

        status = f"[prefilling {len(delta)} tok...]"
        sys.stdout.write(status)
        sys.stdout.flush()
        status_w = len(status)

        id_str = " ".join(str(x) for x in delta)
        self._send(f"APPEND {self.max_tokens} {self.guesses} {id_str}")

        pf_n, pf_ms = 0, 0.0
        gen_ids: list[int] = []
        printed_idx = 0
        ans_start: int | None = 0 if (self.no_think or show_reasoning) else None
        status_cleared = False

        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Engine process exited unexpectedly")
            parts = line.strip().split()
            if not parts:
                continue
            tag = parts[0]

            if tag == "PF":
                pf_n, pf_ms = int(parts[1]), float(parts[2])
                if ans_start is not None:
                    self._clear_status(status_w)
                    status_w = 0
                    status_cleared = True
            elif tag == "TOK":
                for x in parts[4:]:
                    tid = int(x)
                    if tid in self.stop_ids:
                        continue
                    gen_ids.append(tid)

                decoded = self.tok.decode(gen_ids, skip_special_tokens=False)

                if show_reasoning or self.no_think:
                    if not status_cleared:
                        self._clear_status(status_w)
                        status_w = 0
                        status_cleared = True
                    chunk = decoded[printed_idx:]
                    if chunk:
                        sys.stdout.write(chunk)
                        sys.stdout.flush()
                        printed_idx = len(decoded)
                else:
                    if ans_start is None:
                        m_user = _USER_REPLY_RE.search(decoded)
                        if m_user:
                            ans_start = m_user.end()
                            printed_idx = ans_start
                            self._clear_status(status_w)
                            status_w = 0
                            status_cleared = True
                        elif not decoded.lstrip().startswith("to=self"):
                            m_dir = _DIRECT_USER_RE.match(decoded)
                            if m_dir:
                                ans_start = m_dir.end()
                                printed_idx = ans_start
                                self._clear_status(status_w)
                                status_w = 0
                                status_cleared = True
                            elif len(gen_ids) >= 6 and "<|message|>" not in decoded:
                                ans_start = 0
                                printed_idx = 0
                                self._clear_status(status_w)
                                status_w = 0
                                status_cleared = True
                        if ans_start is None:
                            new_st = f"[thinking... {len(gen_ids)} tok]"
                            pad = max(0, status_w - len(new_st))
                            sys.stdout.write("\r" + new_st + " " * pad)
                            sys.stdout.flush()
                            status_w = max(status_w, len(new_st))

                    if ans_start is not None:
                        chunk = decoded[printed_idx:]
                        for sp in ("<|eot|>", "<|end_of_text|>", "<|eom|>"):
                            chunk = chunk.replace(sp, "")
                        if chunk:
                            sys.stdout.write(chunk)
                            sys.stdout.flush()
                            printed_idx = len(decoded)

            elif tag == "DONE":
                kv_pos = int(parts[1])
                total_gen = int(parts[2])
                dec_ms = float(parts[3])
                df_steps = int(parts[4])
                avg_tok = float(parts[5])
                avg_d = float(parts[6])
                avg_v = float(parts[7])
                t1_steps = int(parts[8]) if len(parts) > 8 else 0

                if not status_cleared:
                    self._clear_status(status_w)

                full_decoded = self.tok.decode(gen_ids, skip_special_tokens=False)
                if ans_start is None:
                    sys.stdout.write("[hit max_tokens while thinking — try /nothink or /budget 200]\n")
                    sys.stdout.write(full_decoded)
                    sys.stdout.flush()
                    clean_reply = full_decoded
                else:
                    clean_reply = full_decoded[ans_start:]
                    for sp in ("<|eot|>", "<|end_of_text|>", "<|eom|>"):
                        clean_reply = clean_reply.replace(sp, "")

                self.messages.append({"role": "assistant", "content": clean_reply.strip()})
                all_so_far = full_ids + gen_ids
                self.kv_ids = all_so_far[:kv_pos]

                tps = (max(total_gen - 1, 1) * 1000.0) / max(dec_ms, 1e-3)
                pf_tps = (pf_n * 1000.0) / max(pf_ms, 1e-3)
                mode_info = f"df2:{df_steps} ({avg_tok:.2f}t/s) t1:{t1_steps}" if df_steps > 0 else f"t1:{t1_steps}"
                print(
                    f"\n\n[pf: {pf_n} tok in {pf_ms/1000:.2f}s ({pf_tps:.1f} t/s) | "
                    f"dec: {total_gen} tok in {dec_ms/1000:.2f}s = {tps:.2f} tok/s | "
                    f"{mode_info} | draft {avg_d:.1f}ms / verify {avg_v:.1f}ms]"
                )
                break
            elif tag == "ERR":
                self._clear_status(status_w)
                print(f"\n[Engine error: {line.strip()}]")
                break

    def close(self):
        try:
            self._send("QUIT")
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


def main():
    ap = argparse.ArgumentParser(description="Interactive streaming CLI for FlashPuli v3.0 (30B + DFlash-2)")
    ap.add_argument("--bin", default="/Users/vamsiy/Documents/GitHub/tile-lut/bin/flash_puli_dflash2")
    ap.add_argument("--target", default="/Users/vamsiy/Documents/GitHub/test_speed/flash_puli15_tm2.f3gp")
    ap.add_argument("--draft", default="/Users/vamsiy/Documents/GitHub/test_speed/dflash2_puli15.df2")
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--guesses", type=int, default=7, help="Draft guesses (0 = pure T=1, 7 = DFlash-2 W=8)")
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--temp", type=float, default=0.6, help="Sampling temperature (0 = greedy)")
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--no_adaptive", action="store_true", help="Disable auto DF2 <-> T=1 switching")
    ap.add_argument("--think_budget", type=int, default=256, help="Max tokens in to=self before forcing user answer (0 = unlimited)")
    ap.add_argument("--reasoning", choices=["low", "medium", "high"], default="low")
    ap.add_argument("--no_think", action="store_true", help="Skip to=self reasoning for instant answers")
    ap.add_argument("--show_reasoning", action="store_true", help="Stream to=self reasoning live")
    ap.add_argument("--prompt", default="", help="One-shot prompt (omit for interactive REPL)")
    args = ap.parse_args()

    sess = PuliSession(
        args.bin, args.target, args.draft, args.ctx, args.reasoning, args.guesses,
        args.max_tokens, args.no_think, args.temp, args.top_p, not args.no_adaptive, args.think_budget,
    )
    try:
        if args.prompt:
            sess.ask(args.prompt, show_reasoning=args.show_reasoning)
            return
        print("Commands: /nothink | /thought | /temp <F> | /budget <N> | /adaptive | /guesses <0|7> | /max <N> | /reset | /quit\n")
        show_r = args.show_reasoning
        while True:
            try:
                user_in = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_in:
                continue
            if user_in == "/quit":
                break
            if user_in == "/reset":
                sess.reset()
                print("[KV cache cleared]")
                continue
            if user_in == "/thought":
                show_r = not show_r
                print(f"[show_reasoning={show_r}]")
                continue
            if user_in == "/nothink":
                sess.no_think = not sess.no_think
                sess.sync_config()
                print(f"[no_think={sess.no_think}]")
                continue
            if user_in == "/adaptive":
                sess.adaptive = not sess.adaptive
                sess.sync_config()
                print(f"[adaptive={sess.adaptive}]")
                continue
            if user_in.startswith("/temp "):
                sess.temp = float(user_in.split()[1])
                sess.sync_config()
                print(f"[temp={sess.temp}]")
                continue
            if user_in.startswith("/budget "):
                sess.think_budget = int(user_in.split()[1])
                sess.sync_config()
                print(f"[think_budget={sess.think_budget}]")
                continue
            if user_in.startswith("/guesses "):
                sess.guesses = int(user_in.split()[1])
                print(f"[guesses={sess.guesses}]")
                continue
            if user_in.startswith("/max "):
                sess.max_tokens = int(user_in.split()[1])
                print(f"[max_tokens={sess.max_tokens}]")
                continue
            print("Puli> ", end="", flush=True)
            sess.ask(user_in, show_reasoning=show_r)
    finally:
        sess.close()


if __name__ == "__main__":
    main()
