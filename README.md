# TileLUT

Two standalone, zero-Python **Swift + Metal** ultra-low-bit LLM inference engines and matching PyTorch PTQ/distillation toolchains, built and profiled on an **Apple M4 MacBook Air (10-core GPU, 16 GB unified memory)**.

- **`Flash3b-Tile` (`0.141 b/w`, `.f3b`):** Learned tile-basis INT4 seeds with sparse MoE-style tile routing (`TileRouterV4`). Compresses transformer linear weights to **~17.6 GB per 1T effective parameters** and runs fused QKV / Gate+Up SwiGLU Metal SIMD kernels at up to **375.9 tok/s** (GPT-2 `Sp-25%`) and **187.9 tok/s** (30L SmolLM2-135M `Sp-25%`).
- **`Flash3b-LUT` (`0.50-2.02 b/w`, `.f3bl`):** Zero-multiply two-pass SRAM lookup-table engine using continuous FP16 residual vector codebooks (`2x256`) + `uint8` indices + Group-32 INT8 tied embeddings/LM head, loaded via page-aligned zero-copy `mmap`. Compresses **Qwen2.5-1.5B** to **584.5 MB** (`16.88` Stdlib / `21.97` WT2 PPL, **61.7 tok/s** wall, `cos 0.999999` PyTorch parity) and benchmarks dense **32B (`7.82 GB`)** and **70B (`8.59 GB`)** blocks natively inside 16 GB RAM.

> **Naming note:** Originally prototyped under the working name `flash3b`; source filenames, sub-engine labels (`Flash3b-Tile` / `Flash3b-LUT`), and `.f3b`/`.f3bl` binary headers retain that prefix for compatibility.

> **Scope note:** Model throughput figures for `32B`, `70B`, and `1T` are projected from measured single-block Metal timings multiplied by layer count (not full trained checkpoints with multi-layer KV cache and `lm_head`). All `GPT-2`, `SmolLM2-135M`, and `Qwen2.5-1.5B` parity, perplexity, and decode numbers are measured end-to-end.

---

## Headline Results (Apple M4 MacBook Air, 16 GB)

### End-to-End Trained / Compressed Models

| Track | Model | Linear Bits | Weight / File Size | Quality (Stdlib / Eval) | PyTorch Parity (`cos`, Top-5) | Wall (`tok/s`) | GPU (`tok/s`) |
|---|---|---:|---|---|---|---:|---:|
| **Tile (`F3B1`)** | GPT-2 `Sp-25%` (`12L`, `240.6M` eff.) | `0.141 b/w` | `4.23 MB` seeds (`FP16` head) | `31.41` code / `173.09` WT2 | `0.999997` (`5/5`) | `304.8` | `344.2` |
| **Tile (`F3B1`)** | GPT-2 `Sp-25%` (`--int4_lm_head`) | `0.141 b/w` | `4.23 MB` seeds + INT4 head | *(same ckpt)* | `0.998583` (`4/5`, Top-1 PASS) | **`375.9`** | **`430.7`** |
| **Tile (`F3B1`)** | GPT-2 `Sp-12.5%` (`12L`, `448.3M` eff.) | `0.141 b/w` | `7.88 MB` seeds (`FP16` head) | *(bench)* | — | `292.2` | `329.1` |
| **Tile (`F3B2`)** | SmolLM2-135M `Sp-25%` (`30L`, `337.1M` eff.) | `0.141 b/w` | `5.93 MB` seeds / `79.8 MB` `.f3b` | `91.79` Stdlib / `284.57` FW-Edu | `0.999996` (`5/5`) | `174.7` | `188.8` |
| **Tile (`F3B2`)** | SmolLM2-135M `Sp-25%` (`--int4_lm_head`) | `0.141 b/w` | `5.93 MB` seeds + INT4 head | *(same ckpt)* | `0.989493` (`5/5`, Top-1 PASS) | **`187.9`** | **`204.8`** |
| **LUT (`F3BL`)** | **Qwen2.5-1.5B** (`28L`, `1.31B` linear) | **`2.02 b/w`** | **`331.5 MB` lin / `584.5 MB` `.f3bl`** | **`16.88` Stdlib / `21.97` WT2** | **`0.999999` (`5/5`)** | **`61.7`** | **`63.3`** |

*Teacher baselines: `SmolLM2-135M` FP32 = `12.07` Stdlib / `20.82` FineWeb-Edu (`11.50` / `20.86` on WT2 split); `Qwen2.5-1.5B` FP16 = `8.97` Stdlib / `12.25` WT2 (Group-32 INT8 tied embeddings add only `+0.00` / `+0.01` PPL).*

### Single-Block Scale Benchmarks (Projected Full-Model Speed)

| Track | Architecture | Effective / Active | Total Weight RAM | Block Time | Speed vs. Dense INT4 | Projected (`tok/s`) |
|---|---|---|---|---:|---:|---:|
| **Tile** | 1T-Dim Block (`55L`, `d=16384`, `Sp-12.5%`) | `18.25B` / `3.22B` per blk | `17.65 GB` seeds (~`17.9 GB` total) | `5.37 ms/blk` | **`3.68x`** (vs. active INT4) | `~3.4` |
| **LUT `v2`** | Qwen2.5-32B Dense (`64L`, `2.01 b/w`) | `31.2B` / `31.2B` | **`7.82 GB`** (Q4 OOMs @ `17.55 GB`) | `2.58 ms/blk` | `1.19x` (`47.4 GB/s`) | `~6.1` |
| **LUT `v1`** | Llama-3-70B Dense (`80L`, `1.00 b/w`) | `68.5B` / `68.5B` | **`8.59 GB`** (Q4 OOMs @ `38.50 GB`) | **`1.86 ms/blk`** | **`2.66x`** (`57.9 GB/s`) | **`~6.7`** |

---

## Key Hardware Finding: Apple M4 SRAM Gather Roof

Sweeping five distinct Metal kernel designs (`v1`-`v5`) exposed a consistent empirical ceiling on the M4's 10 GPU cores:

- **Sequential coalesced DRAM peak:** `89.4-111.5 GB/s` (`dense_q4_matvec` and `char4` Group-32 INT8 `lm_head`).
- **Random threadgroup SRAM / `simd_shuffle` gather peak:** **`~58-71 billion` random lookups/sec**, regardless of kernel topology:
  - `v1`/`v2` two-pass `2x256` SRAM LUT (`1` `half` lookup/byte) -> **`47.4-57.9 GB/s`**
  - `v4` `4x16` register `simd_shuffle` (`2` shuffles/byte, `0 B` SRAM) -> **`57.5-70.4 B` shuffles/s** (`28.7-34.5 GB/s`)
  - `v5` direct codebook-in-SRAM (`2` or `4` `half4` loads/byte, 1 barrier) -> **`61.6-71.2 B` loads/s** (`17.9-30.9 GB/s`)
  - `v3` direct L1/L2 row-major (`128 KB`/SIMDgroup working set) -> `8.6-12.4 GB/s` (L1 thrashing)

Because Pass 1 collapses 8-16 weights down to **one scalar `half` lookup per byte of indices**, two-pass `2x256` SRAM LUT (`v1`/`v2`) is the fastest topology among all five variants on Apple M4. Full tables and ablation logs live in [BENCHMARKS.md](BENCHMARKS.md).

---

## Repository Layout

```text
tile-lut/
├── build.sh                    # Compiles all Swift/Metal engines & benches into bin/
├── requirements.txt            # Python dependencies for training/PTQ/export
├── BENCHMARKS.md               # Complete M4 benchmark tables, ablations & kernel sweep
├── FORMATS.md                  # Binary layouts for .f3b (F3B1/F3B2) and .f3bl (F3BL)
├── tile/
│   ├── engines/                # flash3b_engine_v2.swift, flash3b_engine_v3.swift (+ 1T bench)
│   └── training/               # flash3b_distill_v3.py, export_f3b_v2.py, PTQ ablations
└── lut/
    ├── engines/                # flash3b_lut_engine.swift, flash3b_lut_engine_v2.swift
    ├── bench/                  # v1-v5 SRAM / L1 / simd_shuffle / direct-CB microbenchmarks
    └── training/               # flash3b_lut_ptq.py, flash3b_lut_v2_ptq.py, polish & export_f3bl.py
```

---

## Quickstart (macOS Apple Silicon)

### 1. Build All Metal Engines & Benchmarks

```bash
./build.sh
```

### 2. Run `Flash3b-Tile` (`0.141 b/w`)

```bash
python3 -m pip install -r requirements.txt

# Distill SmolLM2-135M (30L, Sp-25%) -> export F3B2 -> benchmark on Metal v3
python3 tile/training/flash3b_distill_v3.py \
  --teacher HuggingFaceTB/SmolLM2-135M --mode sparse25 --sparse_mult 4 --steps 1200 \
  --save_ckpt smollm2_sp25.pt
python3 tile/training/export_f3b_v2.py --ckpt smollm2_sp25.pt --out smollm2_sp25.f3b
./bin/flash3b_engine_v3 smollm2_sp25.f3b --int4_lm_head --bench_tokens 128
```

### 3. Run `Flash3b-LUT` (`2.02 b/w`, Zero-Multiply)

```bash
# Exact 8x8 Hessian K-Means + Beam-8 + Guarded Block Adam + KL polish on Qwen2.5-1.5B
python3 lut/training/flash3b_lut_v2_ptq.py \
  --teacher Qwen/Qwen2.5-1.5B --v_dim 8 --n_cb 2 --block_steps 25 --polish_steps 150 \
  --save_ckpt qwen15b_lut2b.pt

# Export 16 KB-aligned zero-copy mmap .f3bl and run fused Metal v2
python3 lut/training/export_f3bl.py --ckpt qwen15b_lut2b.pt --out qwen15b_lut2b.f3bl
./bin/flash3b_lut_engine_v2 qwen15b_lut2b.f3bl --bench_tokens 128
```

### 4. Reproduce the M4 LUT Kernel Sweep (`v1`-`v5`)

```bash
./bin/flash3b_lut_bench
./bin/flash3b_lut_bench_v2
./bin/flash3b_lut_bench_v3
./bin/flash3b_lut_shuffle_bench
./bin/flash3b_lut_bench_v5
```

---

## Known Limitations

- **Greedy vocab matching in Swift CLIs:** Prompts passed via `--prompt` use longest-prefix matching against the embedded vocabulary rather than a full BPE merge table.
- **Token-by-token prompt prefill:** No batched `T > 1` prefill kernels yet; context length is capped at `1024`/`2048` in the prototype runtime headers.
- **Sub-1-bit quality gap on small models:** `0.141 b/w` excels at extreme memory/speed scaling, while competitive accuracy per GB on pretrained weights currently requires `1.0-2.0 b/w` (`Flash3b-LUT`) plus larger models (`7B-32B`) and longer Stage-2 KL polish.
- **Block-projected large-model numbers:** `32B`, `70B`, and `1T` speeds measure isolated blocks rather than end-to-end trained checkpoints.

## License

MIT — see [LICENSE](LICENSE).
