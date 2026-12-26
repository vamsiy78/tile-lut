# TileLUT

Standalone, zero-Python **Swift + Metal** ultra-low-bit LLM inference engines and matching PyTorch PTQ/distillation toolchains, built and benchmarked end-to-end on an **Apple M4 MacBook Air (10-core GPU, 16 GB unified memory)**.

- **`Flash3b-Tile` (`0.141 b/w`, `.f3b`):** Learned tile-basis INT4 seeds with sparse MoE-style tile routing (`TileRouterV4`). Compresses transformer linear weights to **~17.6 GB per 1T effective parameters** and runs fused QKV / Gate+Up SwiGLU Metal SIMD kernels at up to **375.9 tok/s** (GPT-2 `Sp-25%`) and **187.9 tok/s** (30L SmolLM2-135M `Sp-25%`).
- **`Flash3b-LUT` (`0.50-2.02 b/w`, `.f3bl`):** Zero-multiply two-pass lookup-table engine using Adaptive Cholesky-U LDLQ + Multiplicative-Scale STE KL polish over FP16 residual vector codebooks (`2x256`) + `uint8` indices + Group-32 INT8 embeddings/LM head, loaded via page-aligned zero-copy `mmap` (`<1s` cold load). Runs **Qwen2.5-1.5B (`584.5 MB`, `79.0 tok/s`)**, **Qwen2.5-3B (`1.04 GB`, `48.0 tok/s`)**, and disk-streamed **Qwen2.5-7B (`2.80 GB`, `23.9 tok/s`, `59.8%` 4-task zero-shot avg with 0 backprop)** natively inside 16 GB RAM at `0.999999-1.000000` PyTorch cosine parity.
- **`FlashHolo-Diff v1.0` (Phase 3: `TileLUT-Holo` 64 KB Shared L2 Basis + `FlashDiff-Metal` `B=16` AMX Block-Diffusion, `.holo`):** Trains ONE `64 KB` cross-layer shared basis (`4096x8`, `Mean |cos|=0.9491`) shared across all 28 layers via MPS Block-8 Vector-LDLQ (`2.00 b/w`, `264.0 MB`, `78.74` PPL — 23% lower PPL than Phase 1 QTIP) paired with `64x16` AMX kernels and a single-read `32x16` AMX INT8 LM head supporting both causal and bidirectional-within-block KV-cached diffusion. Hits **`1,594 GB/s` (`1.59 TB/s`)** effective FP16 weight bandwidth on Qwen3-8B shapes (`B=16` AMX; `1,590 GB/s` Holo `1.0 b/w`, `MaxErr=0.00000`) and runs **Qwen3-0.6B (`37.9 ms` mmap)** at **`238.7 tok/s` `T=1` trunk** (`4.19 ms`), **`724.1 tok/s` Raw16**, and **`181.0-241.4 tok/s`** 4/3-step Block-Diffusion (zero drafter) with **`0.999949`** PyTorch parity (`5/5`, `64/64` Jacobi greedy).
- **`FlashWarp-rANS v1.0` (`1.7-2.9 b/w`, `.wrans` + M4 CPU L2 SME Drafter):** Pair-Symbol (`V=2`) Zero-Shuffle 32-lane SRAM Warp-rANS v2 lossless entropy codec + Block-1024 FWHT + native C/Accelerate exact `B=1` Blocked GPTQ (`ECSQ-5/7/9`) + overlapped **6.5 MB M4 CPU 16 MB P-core L2 SME micro-drafter**. Hits **`785 GB/s`** FP16-equiv on Qwen3-8B shapes (`1.71 b/w`, `T=8`), **`326.9 GB/s`** CPU L2 bandwidth (**`-11.2%` zero-contention** concurrent GPU overlap, `138 us/step` draft), and runs **Qwen3-0.6B (`316.0 MB`, `2.88 b/w`, `24.30` PPL)** at **`1.000000` `T=1/T=8` cosine** (`0.999990` PyTorch parity, `64/64` exact speculative greedy parity).
- **`FlashQTIP-Sparse v1.1` (`1.5-2.0 b/w`, `.fqts`):** Zero-LUT register-only QTIP trellis synthesis (`3-op` FP16 bit-hash, `L=12` row-continuous GPU Reverse-Cholesky U-LDLQ) + in-SRAM Fast Walsh-Hadamard Transform + zero-CPU-sync GPU Weighted-TEAL dynamic neuron compaction + neuron-contiguous sparse `W_down^T` (`T=1` SRAM & `T=8` `64x8` AMX) + single-read `32x8` AMX INT8 LM head. Hits **`1,213 GB/s`** effective FP16 weight bandwidth on Qwen3-8B shapes (`1.5 b/w`, `T=8 AMX`, `MaxErr=0.00001`) and runs **Qwen3-0.6B (`264.1 MB`, `29.9 ms` mmap)** end-to-end at **`163.1 tok/s`** (`T=1` GPU, `217.9` trunk-only) and **`567.2 tok/s`** raw `T=8` (**`283.6 tok/s`** at `4t/step`) with **`0.999992`** PyTorch cosine parity (`5/5` Top-5).
- **`FlashInkling v2.4` & `FlashPuli` + Native Metal `DFlash-2` (`.ink2` / `.f3gp` / `.tm2` / `.df2`):** Standalone Swift + Metal engines with native **DFlash-2 speculative decoding** (`445.8 MB` `.df2` 5-layer drafter + 2-tap dynamic convolutions + Rank-256 candidate selector). `FlashInkling v2.4` runs looped Sparse MoE (**Inkling-2-Mini**: 24L -> 48 visits across 3 loop passes, 128 experts `topK=8` in `NF3`/`NF2`, 192 short-conv states, Group-32 INT8 KV, **`9.90 GB`**) inside 16 GB RAM on an M4 Air at **`29.03 tok/s`** on 500-token Python coding (**`1.47x`** over `19.74 tok/s` raw AR), **`68.8 tok/s`** warm prefill, and **`128/128` / `501/501`** exact greedy parity. `FlashPuli` pairs 30B-class `.f3gp`/`.tm2` target weights with native Metal DFlash-2, interactive chat (`tools/puli_chat.py`), and an HTTP server (`tools/puli_server.py`).
- **`Flash3b-LUT MoE` (`2.01 b/w`, `.f3bm`):** Extends `Flash3b-LUT` to Sparse MoE with **shared-codebook expert routing** — one layer-wide `2x256` codebook and LUT for `gate_proj` and one for `up_proj` serve all 8 active experts in a single fused SwiGLU dispatch. Disk-streams **Qwen3-30B-A3B-Instruct-2507 (`61.04 GB` BF16 -> `8.27 GB` `.f3bm`, 0 backprop)** inside 16 GB RAM and ~27 GiB free SSD, prefilling at **`211.3 tok/s`** (`4.85s` for `1,024` tokens via `12.5 KB` SRAM AMX + GPU expert bucketing) and decoding at **`59.4 tok/s (65.6 tok/s `--lm_int4`, 72.7 tok/s `--topk 6`)` wall (`46.5` GPU)** with **`11.56 / 11.79` PPL** and **`86.7%` 4-task zero-shot avg** (`2,742` questions: full ARC-C `1,172`, ARC-E `500`, 57-subject MMLU `570`, BoolQ `500`) at **`0.999856` cosine parity**.

> **Naming note:** Originally prototyped under the working name `flash3b`; source filenames, sub-engine labels (`Flash3b-Tile` / `Flash3b-LUT` / `Flash3b-LUT MoE`), and `.f3b`/`.f3bl`/`.f3bm` binary headers retain that prefix for compatibility.

> **Scope note:** Model throughput figures for `32B`, `70B`, and `1T` are projected from measured single-block Metal timings multiplied by layer count (not full trained checkpoints with multi-layer KV cache and `lm_head`). All `GPT-2`, `SmolLM2-135M`, `Qwen2.5-1.5B`, `Qwen2.5-3B`, `Qwen2.5-7B`, `Qwen3-30B-A3B-Instruct-2507`, and `Inkling-2-Mini` parity, perplexity, accuracy, and decode numbers are measured end-to-end.

---

## Headline Results: `Flash3b-LUT v3` & `MoE v2` vs. Apple `MLX` (M4 Air, 16 GB)

Dense `Qwen2.5` rows were evaluated on Python `Stdlib` and `WikiText-2` raw validation splits (`20 x 192` tokens) and zero-shot multiple-choice splits (**ARC-Easy** `n=200`, **ARC-Challenge** `n=200`, **MMLU** 57-subject `n=250`, **BoolQ** `n=200`). `Qwen3-30B-A3B` (`TileLUT-MoE`) reports `10 x 192` PPL on the same splits and verified `--preset tight` zero-shot accuracy (**ARC-Easy** `n=500`, **ARC-Challenge** full `n=1,172`, **MMLU** stratified 10x57 `n=570`, **BoolQ** `n=500`; `2,742` total questions). Decode speeds are measured on **`flash3b_lut_engine_v3`** / **`flash3b_lut_moe_engine`** (`wall / GPU`).

| Model & Engine | File / Disk | Stdlib PPL | WT2 PPL | ARC-E | ARC-C | MMLU | BoolQ | Avg Acc | M4 Air Decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-1.5B** `MLX FP16` | `2,955 MB` | `8.97` | `12.24` | `74.5%` | `42.5%` | `60.8%` | `72.0%` | `62.5%` | `32.3 tok/s` |
| **Qwen2.5-1.5B** `MLX Q4 (g64)` | `839 MB` | `10.40` | `14.55` | `71.0%` | `39.0%` | `54.0%` | `73.0%` | `59.2%` | `106.8 tok/s` |
| **Qwen2.5-1.5B** `MLX Q2 (g32)` | `563 MB` | `5,873.99` | `4,878.61` | `32.0%` | `22.5%` | `25.2%` | `42.5%` | `30.6%` | `148.9 tok/s` |
| **Qwen2.5-1.5B** **`TileLUT v3.4`** (`2.02 b/w`) | **`584.5 MB`** | **`14.52`** | **`21.55`** | **`57.0%`** | **`33.0%`** | **`28.4%`** | **`64.0%`** | **`45.6%`** | **`79.0 / 81.7 tok/s`** |
| **Qwen2.5-3B** `MLX FP16` | `5,897 MB` | `8.00` | `10.57` | `76.5%` | `43.0%` | `62.4%` | `75.0%` | `64.2%` | `16.3 tok/s` |
| **Qwen2.5-3B** `MLX Q4 (g64)` | `1,667 MB` | `9.34` | `11.65` | `79.0%` | `43.0%` | `61.6%` | `64.0%` | `61.9%` | `55.6 tok/s` |
| **Qwen2.5-3B** `MLX Q2 (g32)` | `1,115 MB` | `294,501.54` | `74,142.81` | `26.0%` | `29.0%` | `25.2%` | `38.0%` | `29.6%` | `79.7 tok/s` |
| **Qwen2.5-3B** **`TileLUT v3.3`** (`2.02 b/w`) | **`1,037.0 MB`** | **`12.53`** | **`20.19`** | **`63.5%`** | **`34.5%`** | **`29.6%`** | **`65.5%`** | **`48.3%`** | **`48.0 / 49.0 tok/s`** |
| **Qwen2.5-7B** **`TileLUT v3.2`** (`2.01 b/w`, Pure S1) | **`2,804.7 MB`** | **`13.15`** | **`20.22`** | **`70.0%`** | **`42.5%`** | **`49.2%`** | **`77.5%`** | **`59.8%`** | **`23.9 / 24.1 tok/s`** |
| **Qwen3-30B-A3B-Instruct-2507** **`TileLUT-MoE v5`** (`2.01 b/w`, Pure S1)* | **`8.27 GB`** | **`11.56`** | **`11.79`** | **`97.2%`** | **`91.1%`** | **`73.0%`** | **`85.4%`** | **`86.7%`** | **`45.5 / 46.5 tok/s`** |

*Standard Q4 (~17.2-18.6 GB) overflows 16 GB unified memory into SSD swap; `TileLUT-MoE` fits with ~7.7 GB headroom. Accuracy row uses `--preset tight` (`2,742` questions: ARC-E `500`, full ARC-C `1,172`, 57-subject MMLU `570`, BoolQ `500`).*

### Key Takeaways from the `1.5B -> 3B -> 7B -> 30B-A3B MoE` Sweep

- **2-bit vector quantization vs. scalar 2-bit (`MLX Q2`):** On Qwen2.5's outlier-heavy activations, scalar `MLX Q2 (g32)` collapses to random guessing (`30.6%` on `1.5B`, `29.6%` on `3B`, `294K` Stdlib PPL). `TileLUT` beats same-size `MLX Q2 (g32)` by **+15.0 pts (`1.5B`)** and **+18.7 pts (`3B`)** while using **78 MB less disk** on `3B` (`1,037 MB` vs. `1,115 MB`).
- **MMLU inflection point at `7B` (zero backprop):** Pure zero-backprop Stage-1 Reverse-Cholesky LDLQ (`flash3b_lut_v3_stream7b.py`, streamed layer-by-layer from a `15.23 GB` FP16 checkpoint inside `16 GB` RAM in `42.8 min`) jumps **+19.6 pts on MMLU (`29.6% -> 49.2%`)**, hits **`77.5%` on BoolQ**, and reaches **`59.8%` avg accuracy** — beating `1.5B MLX Q4` (`59.2%`) in less RAM than `1.5B FP16` (`2.80 GB` vs. `2.96 GB`) with **zero Stage-2 KL polish**.
- **Stage-1 Pure LDLQ progression (0 gradient steps):** `1.5B`: `20.16 / 35.54` -> `3B`: `16.31 / 27.35` -> `7B`: `13.15 / 20.22` (Stdlib / WT2 PPL).
- **Shared-codebook MoE breakthrough (`Qwen3-30B-A3B`, `48L`, `128` experts, top-8):** Because all 128 experts share the same input vector per layer, sharing one layer-wide `2x256` codebook for `gate_proj` and one for `up_proj` matched per-expert codebooks on `L00` (`1.42%` vs. `1.42%` DeltaRelMSE, `+0.01%` diff) and let Pass 1 build one LUT serving all 8 active experts. Streamed across 16 ~4 GB shards (max 2 shards on disk, deleted after each layer, `245.0m` wall total with ~3.5-4.9 MB/s typical downloads and ~106-126s/layer compute), `TileLUT-MoE` hits **`11.56 / 11.79` PPL** (`1.09%` `L47` DeltaRelMSE), **`45.5 tok/s` wall** (`54.4 tok/s` blocks-only, `3.11 ms` `INT8 lm_head` at `106.2 GB/s`), and **`86.7%` 4-task avg** (`91.1%` full ARC-C, `73.0%` 57-subject MMLU).
- **Exact Metal parity:** `1.5B` (`cos 0.999999`, `5/5` Top-5, `641 ms` load), `3B` (`cos 0.999999`, `5/5` Top-5, `863 ms` load), `7B` (`cos 1.000000`, `5/5` Top-5, `255 ms` load), and `Qwen3-30B-A3B` (`cos 0.999856`, `5/5` Top-5, `174 ms` warm load / `374 ms` v1 cold).

---

## `Flash3b-Tile` (`0.141 b/w`) & Block-Scale Benchmarks (Apple M4 Air)

### End-to-End `Flash3b-Tile` Models

| Track | Model | Linear Bits | Weight / File Size | Quality (Stdlib / Eval) | PyTorch Parity (`cos`, Top-5) | Wall (`tok/s`) | GPU (`tok/s`) |
|---|---|---:|---|---|---|---:|---:|
| **Tile (`F3B1`)** | GPT-2 `Sp-25%` (`12L`, `240.6M` eff.) | `0.141 b/w` | `4.23 MB` seeds (`FP16` head) | `31.41` code / `173.09` WT2 | `0.999997` (`5/5`) | `304.8` | `344.2` |
| **Tile (`F3B1`)** | GPT-2 `Sp-25%` (`--int4_lm_head`) | `0.141 b/w` | `4.23 MB` seeds + INT4 head | *(same ckpt)* | `0.998583` (`4/5`, Top-1 PASS) | **`375.9`** | **`430.7`** |
| **Tile (`F3B1`)** | GPT-2 `Sp-12.5%` (`12L`, `448.3M` eff.) | `0.141 b/w` | `7.88 MB` seeds (`FP16` head) | *(bench)* | — | `292.2` | `329.1` |
| **Tile (`F3B2`)** | SmolLM2-135M `Sp-25%` (`30L`, `337.1M` eff.) | `0.141 b/w` | `5.93 MB` seeds / `79.8 MB` `.f3b` | `91.79` Stdlib / `284.57` FW-Edu | `0.999996` (`5/5`) | `174.7` | `188.8` |
| **Tile (`F3B2`)** | SmolLM2-135M `Sp-25%` (`--int4_lm_head`) | `0.141 b/w` | `5.93 MB` seeds + INT4 head | *(same ckpt)* | `0.989493` (`5/5`, Top-1 PASS) | **`187.9`** | **`204.8`** |

### Single-Block Scale Benchmarks (Projected Full-Model Speed)

| Track | Architecture | Effective / Active | Total Weight RAM | Block Time | Speed vs. Dense INT4 | Projected (`tok/s`) |
|---|---|---|---|---:|---:|---:|
| **Tile** | 1T-Dim Block (`55L`, `d=16384`, `Sp-12.5%`) | `18.25B` / `3.22B` per blk | `17.65 GB` seeds (~`17.9 GB` total) | `5.37 ms/blk` | **`3.68x`** (vs. active INT4) | `~3.4` |
| **LUT `v2`** | Qwen2.5-32B Dense (`64L`, `2.01 b/w`) | `31.2B` / `31.2B` | **`7.82 GB`** (Q4 OOMs @ `17.55 GB`) | `2.58 ms/blk` | `1.19x` (`47.4 GB/s`) | `~6.1` |
| **LUT `v1`** | Llama-3-70B Dense (`80L`, `1.00 b/w`) | `68.5B` / `68.5B` | **`8.59 GB`** (Q4 OOMs @ `38.50 GB`) | **`1.86 ms/blk`** | **`2.66x`** (`57.9 GB/s`) | **`~6.7`** |

---

## Key Hardware Finding: Apple M4 Hybrid L1/L2 + 4 KB SRAM & MoE Fusion

Profiling `flash3b_lut_engine_v2` against five microbenchmark topologies (`v1`-`v5`) and real `Qwen2.5-3B` layer shapes exposed both the M4's random-gather ceiling and a **`+26%` to `+38%`** end-to-end speedup shipped in **`flash3b_lut_engine_v3`**:

- **Sequential coalesced DRAM peak:** `106.2-109.3 GB/s` (`char4` Group-32 INT8 `lm_head`).
- **Random SRAM / `simd_shuffle` gather roof:** `~58-71 billion` random lookups/sec (`v1`/`v2` two-pass `2x256` SRAM LUT achieves `47.4-57.9 GB/s` on `32B`/`70B` blocks; `v4` `simd_shuffle` and `v5` direct-CB sit at `17.9-34.5 GB/s`).
- **`v2 -> v3` Hybrid Engine speedup (zero `.f3bl` changes):** `v2` starved M4's 10 GPU cores at `22-30` threadgroups with `8 KB` SRAM staging barriers. Switching small-LUT projections (`QKV`, `O`, `Gate+Up`) to **zero-barrier direct L1/L2 reads with 128-TG Split-K** and `down_proj` (large `1.4-2.4 MB` LUT) to **4 KB SRAM `TILE_C=4` + 128-TG Split-K** boosted end-to-end throughput across every scale:
  - **Qwen2.5-1.5B:** `60.4 -> 79.0 tok/s` wall (`81.7` GPU, `100.9 tok/s` blocks-only, `33.5 GB/s` LUT BW)
  - **Qwen2.5-3B:** `38.2 -> 48.0 tok/s` wall (`49.0` GPU, `57.6 tok/s` blocks-only, `40.3 GB/s` LUT BW)
  - **Qwen2.5-7B:** `23.9 tok/s` wall (`24.1` GPU, `27.7 tok/s` blocks-only, `45.4 GB/s` LUT BW)
- **`v1 -> v2` MoE Engine speedup (zero `.f3bm` changes):** Fused Q+K+V LUT build and matvec, parallel 16-TG FP16 router, zero-barrier `float4` SIMD GQA attention, and 96-TG fused 8-expert Gate+Up+SwiGLU:
  - **Qwen3-30B-A3B Decode (`v1 -> v2`):** `38.3 -> 45.5 tok/s` wall (`39.0 -> 46.5` GPU, `44.5 -> 54.4 tok/s` blocks-only, `30.2 -> 37.0 GB/s` active LUT BW)
  - **Qwen3-30B-A3B Batched AMX Prefill (`v5`, `1,024` tok):** `38.4 -> 211.3 tok/s` (`26.64s -> 4.85s` TTFT, **`5.50x`** vs. `T=1`, `Cosine 0.999984`, `Top-5 5/5`) via `12.5 KB` SRAM `BM=32, BN=32` `simdgroup_half8x8` AMX + zero-atomic GPU expert bucketing

Full microbenchmark sweeps and ablation logs live in [BENCHMARKS.md](BENCHMARKS.md).

---

## `FlashTitan-320B` (Phase 4: 321.3B `zai-org/GLM-5.3-Flash` on 16 GB M4 Air)

Runs the 321.3B sparse MoE (`glm5_next`: 34 KDA + 11 KPool-DSA Absorbed NoPE MLA + 4-stream 20-iter Sinkhorn `mHC` + 42×288 routed experts) on a base 16 GB M4 Air using **`Q3_U` (`3.0 b/w`) Always-Active Core (`3.68 GB` RAM)** + **`Q2_U` (`2.0 b/w`) Routed Experts (`~78 GB` SSD)** streamed directly into unified Metal RAM via a **zero-copy `F_NOCACHE` NVMe LRU ring**.

### Verified Hardware & Real Layer-3 (`7.25B` Params) Results (Apple M4 Air, 16 GB)

| Milestone | Measured Result | Parity / Notes |
|---|---|---|
| **M4.1 Uncached NVMe (`F_NOCACHE`) + GPU Overlap** | **`3.66 GB/s`** random `3 MiB` `pread`; **`99.0%` SSD hidden** @ 80% hit (`37.0 ms` wall vs `35.6 ms` GPU) | `107 MB/tok` cold SSD reads for `1.4 ms` penalty |
| **M4.2 Real Layer-3 288-Expert Analysis** | Pairwise cosine = `0.0005` (orthogonal); FWHT kurtosis = `3.00–3.03` | Freed `3.17 GB` RAM → **`7.43 GB`** hot expert ring (`~1,181` experts) |
| **M4.3 Native Metal `glm5_next` Kernels** | `mHC ×90`: **`2.54 ms`** (`35×`); `Router ×42`: **`3.60 ms`**; `KDA ×34L`: **`8.06 ms`**; `MLA @ 2K ×11L`: **`12.17 ms`** | **`1.000000`** cosine vs `transformers` across all 5 subsystems |
| **M4.4 Real Layer-3 End-to-End (`layer_03.core` + `.experts`)** | `47.0 s` MPS pack (`95.2 MB` core + `1.73 GiB` experts); **`3.03 GB/s`** cold NVMe; `4.64 ms/L` warm GPU | **`Cosine = 1.000000`** (`MaxAbsErr = 0.00053`) vs PyTorch; **`0.970397`** vs raw FP8 (`4/4` router exact) |

---

## `FlashHolo-Diff v1.0` (Phase 3: 64 KB Shared L2 Basis + `B=16` AMX Block-Diffusion)

Unifies **TileLUT-Holo** (one `64 KB` cross-layer shared dictionary pinned in GPU L1/L2 across every layer, encoded with MPS Block-8 Vector-LDLQ) and **FlashDiff-Metal** (`64x16` AMX parallel block-diffusion + single-read `32x16` AMX LM head, zero external drafter).

### Hardware Speed-of-Light (M4 Air, 16 GB, Qwen3-8B Shapes `12288x4096`, Cold Ring)

| Kernel / Mode | `T=1` FP16 Equiv | `T=8` AMX FP16 Equiv | **`B=16` AMX FP16 Equiv** | CPU Parity |
|---|---:|---:|---:|---:|
| **`TileLUT-Holo D=8` (`512 KB` L2, `2.0 b/w`)** | `159 GB/s` | `922 GB/s` | **`1,423 GB/s`** | `MaxErr = 0.00000` |
| **`TileLUT-Holo D=16` (`1.0 MB` L2, `1.0 b/w`)** | **`296 GB/s`** | `1,171 GB/s` | **`1,590 GB/s`** | `MaxErr = 0.00000` |
| **`FlashDiff-Metal QTIP 1.5 b/w` (`Zero-LUT Reg`)** | `344 GB/s` | `1,201 GB/s` | **`1,594 GB/s` (`1.59 TB/s`)** | `MaxErr = 0.00001` |

### End-to-End `Qwen/Qwen3-0.6B` (`.holo`, `264.0 MB`, ONE `64 KB` Basis, `2.00 b/w`, `37.9 ms` mmap)

| Mode | Latency (GPU / Wall) | Throughput | Parity |
|---|---|---|---|
| **`T=1` Autoregressive** | `4.19 ms` trunk + `4.21 ms` LM (`9.02 ms` wall) | **`238.7 tok/s` trunk** / `110.9 tok/s` wall | `5/5`, **`0.999949`** vs PyTorch |
| **`T=8` AMX Verify** | `12.48 ms` trunk + `4.13 ms` LM (`17.05 ms` wall) | `469.2 tok/s` Raw8 / `234.6 tok/s` Spec4 | `5/5`, **`0.999959`** vs `T=1` |
| **`B=16` AMX Block-Diffusion (Bidir KV)** | `18.84 ms` trunk + `2.81 ms` LM (`22.10 ms` wall) | **`724.1 tok/s` Raw16** / **`181.0` (4-step) / `241.4` (3-step)** | `5/5`, **`0.999959`** (`64/64` Jacobi) |

```bash
swiftc -O -framework Metal -framework Foundation lut/bench/phase3_holo_diff_bench.swift -o bin/phase3_holo_diff_bench
swiftc -O -framework Metal -framework Foundation lut/engines/flash_holo_diff.swift -o bin/flash_holo_diff

python3 tools/pack_holo_diff.py Qwen/Qwen3-0.6B --out flash_holo_qwen3_06b.holo
./bin/flash_holo_diff flash_holo_qwen3_06b.holo --bench_tokens 128 --bench_t8 16 --bench_b16 16 --jacobi_b16 64
```

---

## `FlashWarp-rANS v1.0` (Phase 2: 32-Lane SRAM Warp-rANS + M4 CPU L2 SME Drafter)

Breaks fixed-width quantization waste with a **Pair-Symbol (`V=2`) Zero-Shuffle 32-Lane SRAM rANS** decoder (`1` coalesced DRAM burst per tile, `1` prefix-sum per 4,096 weights, `0` inner-loop warp shuffles) paired with **M4's 16 MB P-core L2 + Accelerate/SME** for zero-DRAM overlapped speculative drafting.

### Hardware Speed-of-Light (M4 Air, 16 GB)

| Component / Mode | Measured Throughput / Latency | Effective FP16 BW / Isolation | Parity |
|---|---:|---:|---:|
| **Warp-rANS v2 `Ternary` (`1.71 b/w`, 8B MLP)** | `5.60 ms` (`T=1`) / `8.20 ms` (`T=8`) | `144 GB/s` (`T=1`) / **`785 GB/s`** (`T=8`) | `MaxErr = 0.00161` |
| **Warp-rANS v2 `ECSQ-9` (`2.83 b/w`, 8B MLP)** | `6.20 ms` (`T=1`) / `8.49 ms` (`T=8`) | `130 GB/s` (`T=1`) / **`759 GB/s`** (`T=8`) | `MaxErr = 0.00241` |
| **M4 CPU P-Core L2 Sweep (`2-14 MB` vs `32 MB`)** | **`326.9 GB/s`** (`2 MB`) -> `72.3 GB/s` (`32 MB`) | `46 us/step` (`10.5 MB` micro-drafter) | — |
| **GPU 128 MB Cold-DRAM + 10.5 MB CPU L2 Overlap** | `1.67 ms` (`80.3 GB/s`) vs `1.88 ms` alone | **`-11.2%` overhead** (`455` free draft steps) | L2-isolated |

### End-to-End `Qwen/Qwen3-0.6B` (`.wrans`, `316.0 MB`, `ECSQ-9` `2.88 b/w`, `34.8 ms` mmap)

| Metric | Measured Result |
|---|---|
| **Quantization Quality (`B=1` Blocked GPTQ)** | **`0.58%`** avg `H-RelMSE`, **`24.30` PPL** (`4.2x` better than Phase 1's `102.2`) |
| **Parity (`PyTorch` / `T=1 vs T=8` / `Spec W=4`)** | `5/5`, **`0.999990`** / **`1.000000`** / **`64/64` exact greedy** |
| **Throughput (`T=1` / `T=8` / `CPU L2 Draft`)** | `63.4 tok/s` GPU / `239.6 tok/s` Raw8 (`119.8` @ `4t/step`) / **`138 us/step`** |

```bash
clang -O3 -march=native -DACCELERATE_NEW_LAPACK -shared -fPIC -framework Accelerate tools/wrans_codec.c -o bin/libwrans_codec.dylib
swiftc -O -Xcc -DACCELERATE_NEW_LAPACK -framework Metal -framework Foundation -framework Accelerate lut/engines/flash_warp_rans.swift -o bin/flash_warp_rans
swiftc -O -framework Metal -framework Foundation lut/bench/warp_rans_bench.swift -o bin/warp_rans_bench
swiftc -O -Xcc -DACCELERATE_NEW_LAPACK -framework Metal -framework Foundation -framework Accelerate lut/bench/sme_l2_drafter_bench.swift -o bin/sme_l2_drafter_bench

python3 tools/pack_warp_rans.py Qwen/Qwen3-0.6B --out flash_wrans_qwen3_06b.wrans --levels 9
./bin/flash_warp_rans flash_wrans_qwen3_06b.wrans --bench_tokens 128 --bench_t8 16 --spec_bench 64 --spec_w 4
```

---

## `FlashQTIP-Sparse v1.1` (Phase 1: Register-Only QTIP + Dynamic Neuron Sparsity)

Breaks past `Flash3b-LUT`'s `~55 GB/s` random SRAM-gather ceiling by eliminating codebooks entirely: weights are synthesized on the fly inside GPU registers via a 3-op FP16 bit-hash (`1.5` ALU ops/weight, `extract_bits` pure-32-bit parallel slicing) after Fast Walsh-Hadamard rotation, paired with **GPU Reverse-Cholesky U-LDLQ** (`bin/qtip_quant`) and **Weighted-TEAL** neuron-contiguous skipping on `W_up` and `W_down^T`.

### Kernel Speed-of-Light (M4 Air, 16 GB, Qwen3-8B Shapes `d=4096, inter=12288, 36L`)

| Kernel / Operation | Measured Latency / BW | Effective FP16 Weight BW | CPU Parity |
|---|---:|---:|---:|
| **`FWHT-4096` (16 KB SRAM)** | `27.9 us` (`T=1`) / `29.8 us` (`T=8`) | — | `MaxErr = 0.0000000` |
| **Pure32 QTIP `1.5 b/w` (`T=1`)** | `32.3 GB/s` | `344 GB/s` equiv | `MaxErr = 0.00457` |
| **Pure32 QTIP `1.5 b/w` (`T=8`, `64x8` AMX)** | `14.2 GB/s` (8 tokens/read) | **`1,213 GB/s` (`1.21 TB/s`)** | `MaxErr = 0.00001` |
| **Sparse `W_up + W_down^T` (`25%` active, `T=8` AMX)** | `5.2 + 5.8 ms` (`36L`, `4.26x` vs `100%`) | `68.1 tok/s` 36L 8B trunk (`4t/step`) | `DownAMX MaxErr = 0.00020` |

### End-to-End `Qwen/Qwen3-0.6B` (`.fqts`, `264.1 MB`, `2.0 b/w` U-LDLQ, `29.9 ms` mmap)

| Weighted-TEAL `tau` | Avg Active MLP (`T=1` / `T=8`) | `T=1` GPU (`Full` / `Trunk`) | `T=8` AMX Step (`LM = 1.8 ms`) | `Raw8` / `Spec(4t/step)` | Parity (`PyTorch` / `T1-T8`) |
|---|---:|---:|---:|---:|---|
| **`0.00` (Dense)** | `100.0%` / `100.0%` | `147.7` / `190.8 tok/s` | `14.64 ms` | `546.5` / `273.2 tok/s` | `5/5`, `0.999992` / `0.999993` |
| **`0.30`** | `64.1%` / `84.9%` | `154.7` / `204.5 tok/s` | `14.46 ms` | `553.4` / `276.7 tok/s` | — |
| **`0.50`** | `45.6%` / `64.8%` | **`163.1`** / **`217.9 tok/s`** | **`14.10 ms`** | **`567.2`** / **`283.6 tok/s`** | — |

```bash
swiftc -O -framework Metal -framework Foundation tools/qtip_quant.swift -o bin/qtip_quant
swiftc -O -framework Metal -framework Foundation lut/engines/flash_qtip_sparse.swift -o bin/flash_qtip_sparse
swiftc -O -framework Metal -framework Foundation lut/bench/qtip_sparse_bench.swift -o bin/qtip_sparse_bench

python3 tools/pack_qtip_sparse.py Qwen/Qwen3-0.6B --out flash_qtip_qwen3_06b.fqts --attn_bits 2.0 --mlp_bits 2.0
./bin/flash_qtip_sparse flash_qtip_qwen3_06b.fqts --tau 0.30 --bench_tokens 128 --bench_t8 16 --profile
```

---

## `FlashInkling v2.4` + Native Metal `DFlash-2` Speculative Decoding (M4 Air, 16 GB)

End-to-end native Metal implementation of **Inkling-2-Mini** (24 layers unrolled to **48 visits** across 3 loop passes, 128-expert `topK=8` MoE in `NF3`/`NF2`, 192 causal short-conv states, Group-32 INT8 KV cache, **`9.90 GB`** `.ink2`) paired with **`incoai/Inkling-2-Mini-DFlash2`** (5-layer drafter with 2-tap dynamic convolutions and Rank-256 `after_correction` candidate selector, **`445.8 MB`** `.df2`).

| Benchmark (M4 Air, 16 GB, Greedy) | Raw AR (`W=1`) | `v2.4` `DFlash-2` (`W=4`) | `v2.4` `DFlash-2` (`W=8`) | Speedup | Parity |
|---|---:|---:|---:|---:|---|
| **Sky Blue (128 tok)** | `21.31 tok/s` (`46.7 ms`) | **`25.38 tok/s`** (`avg 2.29`, `D=9.3 ms`, `V=80.1 ms`) | — | **`1.19x`** | `128/128` (`W1==W4`) |
| **Dijkstra Python (500 tok)** | `19.74 tok/s` (`50.4 ms`) | `28.83 tok/s` (`avg 2.73`, `D=9.6 ms`, `V=84.4 ms`) | **`29.03 tok/s`** (`avg 3.88`, `D=10.5 ms`, `V=121.9 ms`) | **`1.47x`** | `501/501` (`W4==W8`) |
| **Warm Prefill** | — | **`68.8 tok/s`** | **`68.8 tok/s`** | — | Exact |

### Key Metal Optimizations (`v2.0` -> `v2.4`: `233.4 ms` -> `121.9 ms` `W=8` Verify)

- **`constant`-Cached Split-Register Dedup MoE:** Deduplicates active experts across all `W` verify tokens on-GPU (`moe_dedup_plan`, ~26-30/64 unique experts), routes active activations (`x4h`, `act4`) through Apple M4's separate `constant` cache (`constant half4*`) to avoid L1 eviction by streaming weights, and splits Gate/Up accumulators in scalar registers (`MaxErr = 0.00000`).
- **Fused AMX (`simdgroup_half8x8`) Projections & Loop Control:** Fuses `wq+gate+wr`, `wk+wv`, draft KV/MLP projections, and 3-gate/4-gate inter-pass loop controllers into AMX `64x8` / `32x8` tiles (`48x Attn Q4`: `19.2 -> 14.25 ms`, `24x Loop Ctrl`: `7.4 -> 4.9 ms`).
- **Bit-Exact 192-State Short-Conv Rollback & 4-Tap Capture:** Saves a `[T+3, C]` history trail across all 192 short-conv states during verify for exact rollback on partial acceptance, while capturing visits `[5, 23, 41, 48]` for lossless DFlash-2 context ingestion.

```bash
# Pack Inkling-2-Mini (.ink2) & DFlash-2 drafter (.df2)
python3 tools/pack_inkling2.py --out flash_inkling2_mini.ink2
python3 tools/pack_inkling2_df2.py --out dflash2_inkling2.df2

# Compile & run FlashInkling v2.4 + DFlash-2 daemon
swiftc -O -framework Metal -framework Foundation -framework Accelerate lut/engines/flash_inkling2_dflash2.swift -o bin/flash_inkling2_dflash2
./bin/flash_inkling2_dflash2 flash_inkling2_mini.ink2 dflash2_inkling2.df2 --serve --ctx 16384

# Compile FlashPuli + DFlash-2 engine (used by tools/puli_chat.py & tools/puli_server.py)
swiftc -O -framework Metal -framework Foundation -framework Accelerate lut/engines/flash_puli_dflash2.swift -o bin/flash_puli_dflash2
```

---

## Repository Layout

```text
tile-lut/
├── build.sh                    # Compiles all Swift/Metal engines & benches into bin/
├── requirements.txt            # Python dependencies for training/PTQ/export
├── BENCHMARKS.md               # Complete M4 benchmark tables, ablations & kernel sweep
├── FORMATS.md                  # Binary layouts for .f3b (F3B1/F3B2), .f3bl (F3BL) & .f3bm (F3BM)
├── tile/
│   ├── engines/                # flash3b_engine_v2.swift, flash3b_engine_v3.swift (+ 1T bench)
│   └── training/               # flash3b_distill_v3.py, export_f3b_v2.py, PTQ ablations
├── tools/                      # Packers (.fqts/.ink2/.df2/.f3gp/.tm2), qtip_quant, chat/server CLIs
└── lut/
    ├── engines/                # flash3b_lut_engine v1-v3, moe_engine, flash_qtip_sparse, flash_inkling2, flash_puli
    ├── bench/                  # v1-v5 LUT microbenchmarks + qtip_sparse_bench (M1.1 SoL)
    ├── eval/                   # eval_30b_moe_metal.py (resumable ARC/MMLU/BoolQ Metal harness)
    └── training/               # convert.py (unified dense/MoE CLI), Cholesky-U LDLQ, KL polish & streamers
```

---

## Quickstart (macOS Apple Silicon)

### 1. Build All Metal Engines & Benchmarks

```bash
./build.sh
```

### 2. Convert Any Supported Hugging Face Model (`convert.py`, `2.01 b/w`)

Auto-detects Dense (`.f3bl` v1/v2: Qwen2.5, Qwen3 with `q_norm`/`k_norm` & decoupled `q_out`, Llama 3, Mistral, SmolLM2) and Sparse MoE (`.f3bm`: Qwen3-MoE / `Qwen3-Coder-30B-A3B`) directly from `config.json`:

```bash
python3 -m pip install -r requirements.txt

# Dense Qwen3 / Qwen2.5 / Llama 3 / Mistral -> .f3bl (F3BL v1/v2)
python3 lut/training/convert.py Qwen/Qwen3-8B --out qwen3_8b.f3bl
./bin/flash3b_lut_engine_v3 qwen3_8b.f3bl --bench_tokens 128

# Sparse MoE (e.g. Qwen3-30B-A3B or Qwen3-Coder-30B-A3B) -> .f3bm (resumable, deletes finished shards)
python3 lut/training/convert.py Qwen/Qwen3-Coder-30B-A3B-Instruct \
  --out qwen3_coder_30b.f3bm --resume_dir ./coder30b_resume --delete_shards
./bin/flash3b_lut_moe_engine qwen3_coder_30b.f3bm --serve 8080 --ctx 8192
```

### 3. Run `Flash3b-LUT MoE` (`Qwen3-30B-A3B-Instruct-2507`, `2.01 b/w`, `8.27 GB`)

```bash
python3 -m pip install -r requirements.txt

# Disk-stream all 16 shards (max 2 shards on disk, resumable per layer) -> .f3bm
python3 lut/training/flash3b_lut_moe_stream30b.py \
  --out flash3b_qwen3_30b_a3b.f3bm --resume_dir ./qwen3_30b_resume

# Compile standalone engine (if not built via ./build.sh) & run benchmark / prompt
swiftc -O lut/engines/flash3b_lut_moe_engine.swift \
  -framework Metal -framework Foundation -o bin/flash3b_lut_moe_engine
./bin/flash3b_lut_moe_engine flash3b_qwen3_30b_a3b.f3bm --bench_tokens 128
./bin/flash3b_lut_moe_engine flash3b_qwen3_30b_a3b.f3bm --bench_prefill 1024
# OpenAI-compatible HTTP server (SSE streaming + automatic KV prefix cache + exact BPE)
./bin/flash3b_lut_moe_engine flash3b_qwen3_30b_a3b.f3bm --serve 8080 --ctx 8192

# Interactive multi-turn ChatML REPL (8K KV cache, Qwen3 Temp 0.7 / Top-P 0.8 / Top-K 20)
./bin/flash3b_lut_moe_engine flash3b_qwen3_30b_a3b.f3bm --chat --ctx 8192
./bin/flash3b_lut_moe_engine flash3b_qwen3_30b_a3b.f3bm --ctx 8192 \
  --prompt "Write a concise Python function using heapq to merge k sorted lists." \
  --max_tokens 256

# Resumable zero-shot Metal evaluation (quick | tight | full)
python3 lut/eval/eval_30b_moe_metal.py --preset tight \
  --engine bin/flash3b_lut_moe_engine --model flash3b_qwen3_30b_a3b.f3bm
```

### 4. Run Dense `Flash3b-LUT v3` (`2.01-2.02 b/w`, Zero-Multiply)

```bash
python3 -m pip install -r requirements.txt

# Qwen2.5-3B: Stage-1 In-Place Cholesky-U LDLQ -> Stage-2 Mult-STE KL Polish -> .f3bl -> Metal v3
python3 lut/training/flash3b_lut_v3_ldlq.py \
  --teacher Qwen/Qwen2.5-3B --cal_per_src 16 --save_ckpt qwen3b_s1.pt
python3 lut/training/flash3b_lut_v3_polish.py \
  --teacher Qwen/Qwen2.5-3B --resume_ckpt qwen3b_s1.pt --save_ckpt qwen3b_v33.pt \
  --steps 125 --bs 1 --accum 4
python3 lut/training/export_f3bl.py --ckpt qwen3b_v33.pt --out qwen3b_v33.f3bl
./bin/flash3b_lut_engine_v3 qwen3b_v33.f3bl --bench_tokens 128

# Qwen2.5-7B on 16 GB RAM: Disk-Streamed BF16+SDPA Reverse-Cholesky LDLQ (resumable per layer)
python3 lut/training/flash3b_lut_v3_stream7b.py --save_ckpt qwen7b_s1.pt
python3 lut/training/export_f3bl.py --ckpt qwen7b_s1.pt --out qwen7b_v32.f3bl
./bin/flash3b_lut_engine_v3 qwen7b_v32.f3bl --bench_tokens 128
```

### 5. Run `Flash3b-Tile` (`0.141 b/w`)

```bash
python3 tile/training/flash3b_distill_v3.py \
  --teacher HuggingFaceTB/SmolLM2-135M --mode sparse25 --sparse_mult 4 --steps 1200 \
  --save_ckpt smollm2_sp25.pt
python3 tile/training/export_f3b_v2.py --ckpt smollm2_sp25.pt --out smollm2_sp25.f3b
./bin/flash3b_engine_v3 smollm2_sp25.f3b --int4_lm_head --bench_tokens 128
```

### 6. Reproduce the M4 LUT Kernel Sweep (`v1`-`v5`)

```bash
./bin/flash3b_lut_bench
./bin/flash3b_lut_bench_v2
./bin/flash3b_lut_bench_v3
./bin/flash3b_lut_shuffle_bench
./bin/flash3b_lut_bench_v5
```

---

## Known Limitations

- **Small-model MMLU retention at 2 bits:** At `1.5B` and `3B`, `2.02 b/w` retains strong ARC-Easy/BoolQ performance and beats `MLX Q2` by `+15-19 pts`, but still lags `4-bit` (`MLX Q4`) on factual MMLU (`28.4-29.6%` vs. `54.0-61.6%`). Scaling to `7B` (`49.2%` MMLU / `59.8%` avg) and `30B-A3B MoE` (`73.0%` MMLU / `86.7%` avg across `2,742` questions) substantially closes this gap even before Stage-2 KL polish.
- **Greedy vocab matching & single-token prefill in Swift CLIs:** The `Qwen3-30B-A3B` perplexity row uses `10 x 192` validation tokens (vs. `20 x 192` on dense `Qwen2.5`), while zero-shot accuracy uses `--preset tight` (`2,742` questions); full-split evaluation is supported via `lut/eval/eval_30b_moe_metal.py --preset full`. `flash3b_lut_moe_engine` v5 supports batched AMX prompt prefill (`--prefill_chunk` up to `512`, `211.3 tok/s`), exact Hugging Face `tokenizer.json` byte-level BPE (auto-discovered or via `--tokenizer`, falling back to longest-prefix matching if absent), configurable `--ctx` up to `32768`, Qwen3 `temp 0.7 / top-p 0.8 / top-k 20 / presence_penalty 1.0` sampling, and an OpenAI-compatible `--serve` HTTP/SSE server with KV prefix caching and OpenAI `tools`/`tool_calls` support (Qwen3 JSON + XML); dense `.f3bl` CLIs remain single-token (`T=1`), greedy, longest-prefix matching with a `1024`/`2048` cap.
- **Block-projected large-model numbers:** `32B`, `70B`, and `1T` speeds measure isolated blocks rather than end-to-end trained checkpoints.

## License

MIT — see [LICENSE](LICENSE).
