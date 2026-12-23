# TileLUT Empirical Benchmarks (Apple M4 MacBook Air, 16 GB)

All runs executed locally on macOS Apple Silicon (10-core Apple M4 GPU, 16 GB unified memory).

---

## 1. `Flash3b-Tile` (`0.141 b/w`, `32x32`, `K=32`) — Metal Engine Progression

### SmolLM2-135M `Sp-25%` (`F3B2`, `30L`, `d=576`, `H=9/3`, `SwiGLU`, `337.1M` eff., `5.93 MB` seeds)

| Engine Configuration | Checkpoint | Parity (`cos` / MaxErr / Top-5) | Wall (`ms` / `tok/s`) | GPU (`ms` / `tok/s`) | Blocks GPU (`tok/s`) | Attn / FFN / `lm_head` (`ms`) |
|---|---|---|---:|---:|---:|---|
| `v2` (Split-K enabled) | 1,200 steps | `1.000000` / `0.0131` / `5/5` | `6.09` / `164.2` | `5.65` / `177.0` | `5.06` / `197.7` | `3.260` / `1.179` / `0.554` |
| `v2` (Split-K off, `nInAct < 32`) | 1,200 steps | `1.000000` / `0.0063` / `5/5` | `7.06` / `141.6` | `6.62` / `151.1` | `6.10` / `164.1` | `3.909` / `1.509` / `0.539` |
| `v3 --unfused` | 1,200 steps | `1.000000` / `0.0131` / `5/5` | `6.34` / `157.7` | `5.89` / `169.9` | `5.36` / `186.5` | `3.391` / `1.255` / `0.533` |
| `v3` Fused (`QKV` + `Gate/Up`) | 1,200 steps | `0.999988` / `0.1271` / `5/5` | `5.61` / `178.2` | `5.18` / `193.2` | `4.65` / `214.9` | `2.954` / `1.031` / `0.535` |
| `v3` Fused (`FP16` head) | 2,400 steps | `0.999996` / `0.0522` / `5/5` | `5.72` / `174.7` | `5.30` / `188.8` | `4.63` / `215.8` | `2.935` / `0.996` / `0.531` |
| `v3` Fused (`--int4_lm_head`) | 2,400 steps | `0.989493` / `3.9286` / `5/5` | **`5.32` / `187.9`** | **`4.88` / `204.8`** | `4.64` / `215.6` | `2.947` / `1.002` / **`0.281`** |

*Split-K ablation note:* Disabling Split-K when `nInAct < 32` regressed wall throughput by ~16% (`164.2 -> 141.6 tok/s`) because narrow `K`/`V` (6 output tiles = 1 TG) and `Q`/`O` (18 tiles = 3 TGs) left most of the M4's 10 GPU cores idle.

### GPT-2 `Sp-25%` (`F3B1`, `12L`, `d=768`, `240.6M` eff., `4.23 MB` seeds)

| Engine Configuration | Parity (`cos` / Top-5) | Wall (`ms` / `tok/s`) | GPU (`ms` / `tok/s`) | Blocks GPU (`tok/s`) | `lm_head` (`ms`) |
|---|---|---:|---:|---:|---:|
| `v2`/`v3` (`FP16` head) | `0.999997` / `5/5` | `3.28` / `304.8` | `2.91` / `344.2` | — | `0.741` |
| `v3` (`--int4_lm_head`) | `0.998583` / `4/5` (Top-1 PASS) | **`2.66` / `375.9`** | **`2.32` / `430.7`** | `2.01` / `496.9` | **`0.305`** (`2.43x`) |

Per-stage GPU breakdown @ KV=64 (`--int4_lm_head`): Embed+Norms `0.094 ms (3.8%)`, Attention `1.138 ms (45.6%)`, TileRouterV4 `0.449 ms (18.0%)`, Sparse FFN `0.509 ms (20.4%)`, `lm_head` `0.305 ms (12.2%)`.

### Distillation Curve — SmolLM2-135M `Sp-25%` (`flash3b_distill_v3.py`)

*Teacher PPL: Stdlib `12.07` | FineWeb-Edu `20.82`.*

- **Session 1** (`1,200` steps, `use_ckpt=True`, `B=4x2`, `3,470s` / `57.8 min`, `Warm SVD: 25.9%`):
  - Step `200`: Stdlib `1948.09` | FW-Edu `3862.01` (`alive=91%`)
  - Step `400`: Stdlib `373.23` | FW-Edu `947.06` (`alive=100%`)
  - Step `600`: Stdlib `238.53` | FW-Edu `579.86`
  - Step `800`: Stdlib `213.95` | FW-Edu `501.08`
  - Step `1000` (QAT + LR drop): Stdlib `150.55` | FW-Edu `396.54`
  - Step `1200`: Stdlib `137.93` | FW-Edu `360.32`
- **Session 2 Resume** (`+1,200` steps, `use_ckpt=False`, `B=8x1`, `2,612s` / `43.5 min`, `-24.7%` faster):
  - Step `200`: Stdlib `133.57` | FW-Edu `364.11`
  - Step `400`: Stdlib `124.94` | FW-Edu `358.07`
  - Step `600`: Stdlib `106.16` | FW-Edu `319.10`
  - Step `800`: Stdlib `96.47` | FW-Edu `297.76`
  - Step `1000`: Stdlib `94.38` | FW-Edu `289.05`
  - Step `1200`: **Stdlib `91.79` (`-33.5%`) | FW-Edu `284.57` (`-21.0%`)** (`alive=100%`)

---

## 2. PTQ & Bit-Rate Ablations (SmolLM2-135M)

### Zero-Training Hessian Initialization (`flash3b_hessian_ablation.py`, `32x192 = 6,144` cal tok)

| Configuration | `b/w` | `1T` Seeds | Stdlib PPL | WT2 PPL | Time |
|---|---:|---:|---:|---:|---:|
| Teacher FP32 baseline | `32.0` | — | `9.62` | `20.86` | `0.0s` |
| Teacher + Group-32 INT4 `wte`/`lm_head` | `emb4` | — | `10.42` | `24.65` | `0.0s` |
| `F3B-Ultra` `32x32 K=32` (Unweighted SVD) | `0.141` | `17.6 GB` | `485,165,195.41` | `204,867,479.79` | `8.4s` |
| `F3B-Ultra` `32x32 K=32` (Kronecker-Hessian) | `0.141` | `17.6 GB` | `250,517.87` | `362,901.06` | `17.3s` |
| `F3B-Fast` `16x16 K=16` (Kronecker-Hessian) | `0.312` | `39.1 GB` | `934,644.00` | `778,279.94` | `6.5s` |
| `F3B-IQ` `16x16 K=32` (Kronecker-Hessian) | `0.562` | `70.3 GB` | `18,310.61` | `174,231.39` | `7.6s` |

### Block-Wise Reconstruction + Global KL Polish (`32,768` cal tok, Group-32 INT8 emb)

*Teacher baseline on this eval split: Stdlib `11.50` | WT2 `20.86` (`+INT8 emb`: `11.52` | `20.89`).*

| Method | `b/w` | `1T` Weights | Stage 1 Stdlib / WT2 | Stage 2 Polish Stdlib / WT2 | Prep Time |
|---|---:|---:|---|---|---:|
| Tile-Basis `16x16 K=32` (`flash3b_block_ptq.py`, 120 blk + 250 KL) | `0.562` | `70.3 GB` | `2,123.11` / `3,897.81` | `487.23` / `438.41`* | `9.7 min` |
| `Flash3b-LUT` `V=16, 1x256` (40 blk + 200 KL) | `0.500` | `62.5 GB` | `7,323.14` / `6,915.83` | `543.23` / `568.28` | `5.6 min` |
| `Flash3b-LUT` `V=16, 2x256` (40 blk + 200 KL) | `1.000` | `125.0 GB` | `37,370.36` / `12,040.54` | `126.23` / `210.68` | `6.6 min` |
| `Flash3b-LUT` `V=8, 2x256` (40 blk + 200 KL) | **`2.000`** | `250.0 GB` | `419.59` / `851.04` | **`33.98` / `62.96`** | `7.7 min` |

*\*Spiked to `51,770.94` Stdlib at polish step 50 due to zero LR warmup under `bfloat16`; warmup added in `flash3b_lut_ptq.py` resolved this completely.*

---

## 3. `Flash3b-LUT` on Qwen2.5-1.5B (`2.02 b/w` linear, `584.55 MB` `.f3bl`)

`28L`, `d=1536`, `H=12/2`, `inter=8960`, `V=151936` (`1.31B` linear = `331.5 MB`, tied Group-32 INT8 emb = `248.0 MB`).

### Quality Progression

| Stage | Stdlib PPL | WT2 PPL | Ratio vs. FP16 (Stdlib / WT2) | Elapsed |
|---|---:|---:|---|---:|
| Teacher FP16 baseline | `8.97` | `12.25` | `1.00x` / `1.00x` | — |
| Teacher + Group-32 INT8 tied emb | `8.97` | `12.26` | `1.00x` / `1.00x` | — |
| Stage 1: Exact `8x8` Hessian K-Means + Beam-8 + Guarded Block Adam | `33.70` | `50.43` | `3.76x` / `4.12x` | `17.5 min` |
| Stage 2a: `+150` KL polish steps (`76.8K` tok, `2.10M` trainable params) | `19.73` | `25.28` | `2.20x` / `2.06x` | `24.4 min` |
| Stage 2b: `+300` KL polish steps (FW-Edu `1.50M` + WT2 `346K` + Stdlib `256K`) | **`16.88`** | **`21.97`** | **`1.88x` / `1.79x`** | `88.1 min` |

### Native Metal Engine (`flash3b_qwen15b_lut2b.f3bl`, zero-copy `mmap`)

| Engine | Load | Parity (`cos` / MeanErr / Top-5) | Full Wall (`ms` / `tok/s`) | Full GPU (`ms` / `tok/s`) | Blocks GPU (`tok/s`, `GB/s`) | INT8 `lm_head` (`ms`, `GB/s`) |
|---|---:|---|---|---:|---|---|
| `flash3b_lut_engine` (`v1`, `1024 r/TG`, `TILE_C=4`) | `219 ms` | `0.999999` / `0.00341` / `5/5` | `17.22` / `58.1` | `16.77` / `59.6` | `14.48` (`69.1`, `22.9 GB/s`) | `2.29` (`108.1 GB/s`) |
| `flash3b_lut_engine_v2` (Fused `QKV` + `Gate/Up`, `TILE_C=8`) | `280 ms` | `0.999999` / `0.00250` / `5/5` | **`16.22` / `61.7`** | **`15.80` / `63.3`** | **`13.48` (`74.2`, `24.6 GB/s`)** | `2.31` (`107.1 GB/s`) |

---

## 4. Apple M4 LUT Kernel Microarchitecture Sweep (`v1`-`v5`)

| Variant | Topology | Qwen2.5-1.5B (`0.33 GB`) | Qwen2.5-32B (`7.82 GB`, `2.01 b/w`) | Llama-3-70B (`8.59 GB`, `1.00 b/w`) | Measured Lookup / BW Rate |
|---|---|---|---|---|---|
| **`v1`** | `2x256`, `8 KB` SRAM, `256 r/TG`, `TILE_C=8` | — | `3.03 ms` (`40.3 GB/s`, `5.2 tok/s`) | **`1.86 ms` (`57.9 GB/s`, `6.7 tok/s`)** | `40.2-57.5 B` SRAM loads/s |
| **`v2`** | `2x256`, `4 KB` SRAM, `1024 r/TG`, `TILE_C=4`, Split-K | — | **`2.58 ms` (`47.4 GB/s`, `6.1 tok/s`)** | `2.09 ms` (`51.4 GB/s`, `6.0 tok/s`) | `47.2-51.2 B` SRAM loads/s |
| **`v3`** | `2x256`, direct L1/L2 row-major, `0 B` SRAM | `0.99 ms` (`11.9 GB/s`, `35.9 tok/s`) | `14.19 ms` (`8.6 GB/s`, `1.1 tok/s`) | `8.67 ms` (`12.4 GB/s`, `1.4 tok/s`) | L1 thrash (`128 KB`/SG) |
| **`v4`** | `4x16`, register `simd_shuffle`, `0 B` SRAM | `2.05 ms` (`5.7 GB/s`, `17.4 tok/s`*) | `4.26 ms` (`28.7 GB/s`, `3.7 tok/s`) | `3.11 ms` (`34.5 GB/s`, `4.0 tok/s`) | `57.5-70.4 B` shuffles/s (`2/byte`) |
| **`v5`** | `2x256`, direct CB-in-SRAM, `16 r/TG`, 1 barrier | `1.97 ms` (`6.0 GB/s`, `18.2 tok/s`) | `3.96 ms` (`30.9 GB/s`, `3.9 tok/s`) | `6.01 ms` (`17.9 GB/s`, `2.1 tok/s`) | `61.6-71.2 B` `half4`/s (`2-4/byte`) |
| **Q4 Ref** | Dense Group-32 INT4 (`4.5 b/w`) | — | `3.07 ms` (`89.4 GB/s`, `17.55 GB` OOM) | `4.93 ms` (`97.7 GB/s`, `38.50 GB` OOM) | Sequential DRAM ceiling |

*\*Cold DVFS P-state during `1.5B` warmup in `v4`.*

---

## TileLUT v3: 1.5B / 3B / 7B vs. Apple MLX & Metal Engine v3

All measurements below were run on an **Apple M4 MacBook Air (10-core GPU, 16 GB unified memory)**.

- **Perplexity splits:** Identical `20 x 192`-token validation batches from Python 3.11 `stdlib` and `Salesforce/wikitext` (`wikitext-2-raw-v1`).
- **Downstream zero-shot accuracy:** Identical shuffled (`seed=42`) multiple-choice splits matching `lm-evaluation-harness` scoring: **ARC-Easy** (`n=200`, byte-normalized `acc_norm`), **ARC-Challenge** (`n=200`, `acc_norm`), **MMLU** (`cais/mmlu` all 57 subjects, `n=250`, single-token `A/B/C/D`), and **BoolQ** (`google/boolq` validation, `n=200`, `yes/no`).
- **Decode speed:** `128`-token unbatched autoregressive decode (`T=1`). `TileLUT` runs via `bin/flash3b_lut_engine_v3` on page-aligned `mmap` `.f3bl` files; `MLX` baselines run via `mlx_lm`.

### 1. Head-to-Head Quality & Speed (`Qwen2.5-1.5B`, `3B`, `7B`)

| Model & Format | Disk / File | Peak RAM | Stdlib PPL | WT2 PPL | ARC-E | ARC-C | MMLU | BoolQ | Avg Acc | M4 Air Decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1.5B** `MLX FP16` | `2,955.4 MB` | `2,957.7 MB` | `8.97` | `12.24` | `74.5%` | `42.5%` | `60.8%` | `72.0%` | `62.5%` | `32.3 tok/s` |
| **1.5B** `MLX Q4 (g64)` | `839.3 MB` | `845.4 MB` | `10.40` | `14.55` | `71.0%` | `39.0%` | `54.0%` | `73.0%` | `59.2%` | `106.8 tok/s` |
| **1.5B** `MLX Q2 (g64)` | `471.3 MB` | `477.3 MB` | `84,462.30` | `36,564.47` | — | — | — | — | — | `157.5 tok/s` |
| **1.5B** `MLX Q2 (g32)` | `563.3 MB` | `568.7 MB` | `5,873.99` | `4,878.61` | `32.0%` | `22.5%` | `25.2%` | `42.5%` | `30.6%` | `148.9 tok/s` |
| **1.5B** **`TileLUT v3.4`** (`2.02 b/w`) | **`584.5 MB`** | **`~610 MB`** | **`14.52`** | **`21.55`** | **`57.0%`** | **`33.0%`** | **`28.4%`** | **`64.0%`** | **`45.6%`** | **`79.0 / 81.7 tok/s`** |
| **3B** `MLX FP16` | `5,896.9 MB` | `5,899.4 MB` | `8.00` | `10.57` | `76.5%` | `43.0%` | `62.4%` | `75.0%` | `64.2%` | `16.3 tok/s` |
| **3B** `MLX Q4 (g64)` | `1,666.8 MB` | `1,673.0 MB` | `9.34` | `11.65` | `79.0%` | `43.0%` | `61.6%` | `64.0%` | `61.9%` | `55.6 tok/s` |
| **3B** `MLX Q2 (g64)` | `931.1 MB` | `936.9 MB` | `1,449,350.66` | `503,083.45` | — | — | — | — | — | `84.4 tok/s` |
| **3B** `MLX Q2 (g32)` | `1,115.1 MB` | `1,120.9 MB` | `294,501.54` | `74,142.81` | `26.0%` | `29.0%` | `25.2%` | `38.0%` | `29.6%` | `79.7 tok/s` |
| **3B** **`TileLUT v3.3`** (`2.02 b/w`) | **`1,037.0 MB`** | **`~1,060 MB`** | **`12.53`** | **`20.19`** | **`63.5%`** | **`34.5%`** | **`29.6%`** | **`65.5%`** | **`48.3%`** | **`48.0 / 49.0 tok/s`** |
| **7B** **`TileLUT v3.2`** (`2.01 b/w`, Pure S1) | **`2,804.7 MB`** | **`~2.85 GB`** | **`13.15`** | **`20.22`** | **`70.0%`** | **`42.5%`** | **`49.2%`** | **`77.5%`** | **`59.8%`** | **`23.9 / 24.1 tok/s`** |

*Note: `Qwen2.5-3B` MLX TTFTs were `164.8 ms` (FP16), `63.2 ms` (Q4 g64), `52.4 ms` (Q2 g64), and `54.7 ms` (Q2 g32). `TileLUT` speeds are reported as `Wall / GPU`.*

---

### 2. Stage-1 Pure Cholesky-U LDLQ & Stage-2 Mult-STE KL Polish Curves

#### Stage-1 Pure Zero-Backprop Scaling (`8,192` calibration tokens, `V=8`, `2x256` FP16 codebooks)

| Model | FP16 Size | `.f3bl` Size | Runtime (M4 Air) | FP16 (Stdlib / WT2) | Pure Stage-1 LDLQ (Stdlib / WT2) | Final-Layer Error |
|---|---:|---:|---:|---:|---:|---:|
| **`Qwen2.5-1.5B`** (`28L`) | `3.09 GB` | `584.5 MB` | — | `8.97 / 12.24` | `20.16 / 35.54` | `18.24%` RelMSE (`L27`) |
| **`Qwen2.5-3B`** (`36L`) | `6.17 GB` | `1,037.0 MB` | `22.6 min` | `8.00 / 10.62` | `16.31 / 27.35` | `8.94%` RelMSE (`L35`) |
| **`Qwen2.5-7B`** (`28L`, disk-streamed) | `15.23 GB` | `2,804.7 MB` | `42.8 min` (`~6.5 GB` peak RAM) | — | **`13.15 / 20.22`** | `0.59%` (`L26`) / `3.20%` (`L27`) DeltaRelMSE |

#### `Qwen2.5-3B` Stage-2 Multiplicative-Scale STE KL Polish (`uint8` codes, `bs=1`, `accum=4`, `1,024 tok/step`)

| Step | Tokens Seen | Stdlib PPL | WT2 PPL | Elapsed (M4 Air) |
|---:|---:|---:|---:|---:|
| `0` (Stage-1 LDLQ) | `0` | `16.31` | `27.35` | `0.0s` |
| `25` | `25.6K` | `13.59` | `22.65` | `1,262.9s` |
| `50` | `51.2K` | `13.01` | `21.15` | `2,728.0s` |
| `75` | `76.8K` | `12.80` | `20.51` | `4,072.6s` |
| `100` | `102.4K` | `12.57` | `20.27` | `5,506.2s` |
| `125` (`v3.3` best) | `128.0K` | **`12.53`** | **`20.19`** | `6,846.6s` |

---

### 3. Metal Kernel Ablation on Real `Qwen2.5-3B` Shapes (`v2 -> v3`)

Isolated GPU kernel sweep on Apple M4 (`25`-iteration mean after `5` warmups; every variant verified `maxErr = 0.00e+00` against `v2`):

| Shape & Size | Kernel Variant | `split_k` | TGs | GPU Time | Effective BW | Speedup vs. `v2` |
|---|---|---:|---:|---:|---:|---:|
| **`3B o_proj`** (`2048x2048`, `1.05 MB` codes, `0.26 MB` LUT, Pass 1 `0.024 ms`) | `v2_tg_t8_r2_f32` (`8 KB` SRAM baseline) | `3` | `24` | `0.071 ms` | `14.7 GB/s` | `1.00x` |
| | `tg_t4_r1_h16` (`4 KB` SRAM) | `4` | `64` | `0.054 ms` | `19.3 GB/s` | `1.31x` |
| | `l1_r1_ilp4_h16` (direct L1/L2) | `4` | `64` | `0.046 ms` | `22.9 GB/s` | `1.54x` |
| | **`l1_r1_f32`** (direct L1/L2, zero barriers) | **`8`** | **`128`** | **`0.045 ms`** | **`23.4 GB/s`** | **`1.58x`** |
| **`3B gate_proj`** (`11008x2048`, `5.64 MB` codes, `0.26 MB` LUT, Pass 1 `0.029 ms`) | `v2_tg_t8_r2_f32` (`8 KB` SRAM baseline) | `1` | `43` | `0.310 ms` | `18.2 GB/s` | `1.00x` |
| | `tg_t4_r1_h16` (`4 KB` SRAM) | `8` | `688` | `0.315 ms` | `17.9 GB/s` | `0.98x` |
| | `l1_r1_f32` (direct L1/L2) | `1` | `86` | `0.263 ms` | `21.4 GB/s` | `1.18x` |
| | **`l1_r1_ilp4_h16`** (direct L1/L2, ILP=4) | **`4`** | **`344`** | **`0.240 ms`** | **`23.5 GB/s`** | **`1.29x`** |
| **`3B down_proj`** (`2048x11008`, `5.64 MB` codes, `1.41 MB` LUT, Pass 1 `0.103 ms`) | `v2_tg_t8_r2_f32` (`8 KB` SRAM baseline) | `3` | `24` | `0.568 ms` | `9.9 GB/s` | `1.00x` |
| | `l1_r1_ilp4_h16` (direct L1/L2) | `4` | `64` | `0.362 ms` | `15.6 GB/s` | `1.57x` |
| | `l1_r1_f32` (direct L1/L2) | `8` | `128` | `0.343 ms` | `16.4 GB/s` | `1.66x` |
| | **`tg_t4_r1_h16`** (`4 KB` SRAM `TILE_C=4`) | **`8`** | **`128`** | **`0.307 ms`** | **`18.4 GB/s`** | **`1.85x`** |

---

### 4. End-to-End Metal Engine `v2` vs. `v3` Throughput & Parity (`128`-Token Decode)

| Model (`.f3bl`) | Engine | Cold Load | Parity (`Cos` / `MeanErr` / `MaxErr` / Top-5) | Full Wall | Full GPU | Blocks GPU (Eff. LUT BW) | `INT8 lm_head` |
|---|---|---:|---|---:|---:|---:|---:|
| **Qwen2.5-1.5B** (`584.5 MB`, `331.5 MB` lin) | `v2` | — | `0.999999` / `5/5` | `60.4 tok/s` | `62.0 tok/s` | `72.9 tok/s` (`24.2 GB/s`) | `102.5 GB/s` |
| **Qwen2.5-1.5B** (`584.5 MB`, `331.5 MB` lin) | **`v3`** | `641 ms` | `0.999999` / `0.00359` / `0.02294` / `5/5` | **`79.0 tok/s`** (`12.66 ms`) | **`81.7 tok/s`** (`12.24 ms`) | **`100.9 tok/s`** (`33.5 GB/s`) | `2.33 ms` (`106.4 GB/s`) |
| **Qwen2.5-3B** (`1,037.0 MB`, `699.4 MB` lin) | `v2` | `354 ms` | `1.000000` / `0.00108` / `0.00703` / `5/5` | `38.2 tok/s` (`26.19 ms`) | `38.8 tok/s` (`25.74 ms`) | `44.6 tok/s` (`31.2 GB/s`) | `3.34 ms` (`98.9 GB/s`) |
| **Qwen2.5-3B** (`1,037.0 MB`, `699.4 MB` lin) | **`v3`** | `863 ms` | `0.999999` / `0.00244` / `0.01486` / `5/5` | **`48.0 tok/s`** (`20.83 ms`) | **`49.0 tok/s`** (`20.39 ms`) | **`57.6 tok/s`** (`40.3 GB/s`) | `3.02 ms` (`109.3 GB/s`) |
| **Qwen2.5-7B** (`2,804.7 MB`, `1,638.0 MB` lin) | **`v3`** | **`255 ms`** | **`1.000000`** / `0.00296` / `0.01523` / `5/5` | **`23.9 tok/s`** (`41.89 ms`) | **`24.1 tok/s`** (`41.50 ms`) | **`27.7 tok/s`** (`45.4 GB/s`) | `5.41 ms` (`107.0 GB/s`) |

---

## 5. `TileLUT-MoE`: Qwen3-30B-A3B-Instruct-2507 (`48L`, `128` Experts, Top-8, `8.272 GB` `.f3bm`)

`Qwen/Qwen3-30B-A3B-Instruct-2507` (`30.53B` total, `~3.03B` active linear + untied `lm_head`, `d=2048`, `H=32/4`, `hd=128`, `E=128`, `top-8`, `moe_inter=768`, `V=151936`, `61.04 GB` BF16; standard 4-bit MLX weights are `~17.2 GB` / `~18.8 GB` with 8K context, overflowing 16 GB RAM). Compressed to **`8.272 GB`** (`7.609 GB` across 48 `158.52 MB`-aligned layers + `0.66 GB` Group-32 INT8 `embed_tokens`/`lm_head` + norms/ref/vocab) via zero-backprop disk-streamed Reverse-Cholesky LDLQ (`flash3b_lut_moe_stream30b.py`, max 2 shards on disk, `32 x 256 = 8,192` calibration tokens across `WT2`, `Stdlib`, and `MMLU` auxiliary train).

### 1. `L00` Shared-Codebook vs. Per-Expert Ablation (`test_qwen3_30b_l0.py`)

Expert calibration hits on `L00`: `min=3`, `med=498`, `max=1581`.

| Gate/Up Codebook Topology | `L00` `DeltaRelMSE` | Quantize Time (`g/u` only) | Metal Implication |
|---|---:|---:|---|
| **Shared-CB Gate/Up** (`1` `2x256` pair/layer) | **`1.42%`** | **`49.9s`** (`89.6s/layer` total) | 1 Pass-1 LUT serves all 8 active experts |
| Per-Expert CB Gate/Up (`128` pairs/layer) | `1.42%` (`-0.01%`) | `73.8s` | 8x Pass-1 LUT overhead per layer |

### 2. Full 48-Layer Streaming Build & Perplexity (`10 x 192` val tokens, 0 backprop)

- **Wall build time:** `245.0 min` (largely bounded by `~3.5-4.9 MB/s` shard downloads; unblocked compute-only layers ran `~106-126s/layer`).
- **Selected layer `DeltaRelMSE` milestones:** `L00 1.42%` (`max|h|=2.0`), `L01 3.95%` (`90.5`), `L02 2.71%` (`784.0`), `L03 1.87%` (`1168.0`), `L21 7.56%`, `L29 16.23%`, `L33 6.74%`, `L44 6.36%`, `L46 23.30%` (`1040.0`), `L47 1.09%` (`308.0`).
- **Final 48-layer perplexity (`10 x 192`):** **Stdlib `11.56` | WT2 `11.79`** (ref prompt `'The theory of general'` top-5: `' rel'`, `'ization'`, `'ised'`, `' relativ'`, `' intelligence'`).

### 3. Native Metal Engine `v1` vs. `v2` (`flash3b_lut_moe_engine.swift`, `128`-Token Decode)

| Engine | Load | Parity (`Cos` / `MeanErr` / `MaxErr` / Top-5) | Full Wall (`ms` / `tok/s`) | Full GPU (`ms` / `tok/s`) | Blocks GPU (Active LUT BW) | `INT8 lm_head` (`ms`, `GB/s`) |
|---|---:|---|---:|---:|---:|---:|
| `v1` (initial engine) | `374 ms` (cold) | `0.999855` / `0.05301` / `0.28935` / `5/5` | `26.10` / `38.3` | `25.61` / `39.0` | `22.48` (`44.5`, `30.2 GB/s`) | `3.13` (`105.5 GB/s`) |
| **`v2`** (Fused QKV + 16-TG Router + SIMD GQA + 96-TG Gate/Up) | **`174 ms`** (warm) | **`0.999856`** / `0.05288` / `0.28882` / `5/5` | **`21.98` / `45.5`** | **`21.50` / `46.5`** | **`18.38` (`54.4`, `37.0 GB/s`)** | **`3.11` (`106.2 GB/s`)** |

*Note: `Top-1 PASS` on both versions. `v1 -> v2` delivers `+18.8%` end-to-end wall speedup with zero `.f3bm` changes. `v3` adds multi-turn ChatML `--chat`, configurable `--ctx` up to `16384` (`207 ms` load with `8,192`-token / `805 MB` KV), and Qwen3-Instruct-2507 sampling (`T=0.7`, `P=0.8`, `K=20`, `PP=1.0`), generating `256` live tokens at `42.2 tok/s` (`6.06s`). `v4` adds exact Hugging Face `tokenizer.json` byte-level BPE (`4/4` exact parity vs. `AutoTokenizer`) and an OpenAI-compatible HTTP/SSE server (`--serve`) with automatic KV prefix caching (`100%` Turn-1 cache reuse).*

#### Batched AMX Prompt Prefill (`v5`, `12.5 KB` SRAM `BM=32, BN=32` + Zero-Atomic GPU Expert Bucketing)

64-token parity vs. sequential `T=1` LUT: **Cosine `0.999984` | `MeanErr 0.03105` | `MaxErr 0.20372` | `Top-1 PASS` | `Top-5 5/5`**.

| Prefill Chunk (`--prefill_chunk`) | `1,024`-Token TTFT | Throughput | Speedup vs. `T=1` |
|---:|---:|---:|---:|
| `1` *(sequential LUT)* | `26.64s` | `38.4 tok/s` | `1.00x` |
| `64` | `9.85s` | `103.9 tok/s` | `2.70x` |
| `128` | `6.90s` | `148.4 tok/s` | `3.86x` |
| `256` | `5.43s` | `188.4 tok/s` | `4.90x` |
| **`512`** *(default)* | **`4.85s`** | **`211.3 tok/s`** | **`5.50x`** |

### 4. Zero-Shot Metal Accuracy (`eval_30b_moe_metal.py --preset tight`, `2,742` Questions)

Recorded in `lut/eval/results_30b_moe.json` on `flash3b_lut_moe_engine` (`v3`, zero-copy `mmap`, `8.272 GB` `.f3bm`). *(Earlier `n=100`/task quick check: `87.2%` avg — ARC-E `99.0%`, ARC-C `93.0%`, MMLU `71.0%`, BoolQ `86.0%`.)*

| Task | Split | Accuracy (`ok/n`) | 95% Wilson CI | Eval Time |
|---|---|---:|---:|---:|
| **ARC-Easy** | `500` shuffled test | **`97.20%`** (`486/500`) | `±1.48%` | `530.7s` |
| **ARC-Challenge** | **Full `1,172` test** | **`91.13%`** (`1068/1172`) | `±1.63%` | `1424.1s` |
| **MMLU** | `570` (`10 x 57` subjects) | **`72.98%`** (`416/570`) | `±3.64%` | `1185.3s` |
| **BoolQ** | `500` validation | **`85.40%`** (`427/500`) | `±3.10%` | `1569.3s` |
| **4-Task Average** | **`2,742` questions** | **`86.68%`** | — | **`78.5 min`** (`4709.4s`) |

### 5. Diagnostic & Negative-Result Ablations (Dense `1.5B` / `7B` on M4 Air)

- **Batched `SpecExec` / `AMX` microbenchmarks (`Qwen2.5-7B` shapes):** `simdgroup_half8x8` scaled `INT8 lm_head` cleanly (`B=8: 6.92 ms, 83.7 GB/s, 1.26 TF/s`; `B=16: 10.26 ms, 1.70 TF/s`; `B=32: 20.19 ms, 0.63 ms/tok, 8.58x vs. v3, 1.73 TF/s`). Batched `lut_amx` with `22 KB` `tg_cb` SRAM hit `4.96x-5.12x` per-token speedup at `B=32` (`o_proj 1.174 ms`, `gate_proj 4.070 ms`, `down_proj 3.529 ms`), though `B=8` remained occupancy-limited (`~7.6 GB/s` physical BW). Moving the `8 KB` codebook to Metal `constant` memory regressed `1.71x-2.65x` on divergent gathers (`o_proj 0.339 -> 0.899 ms`, `down_proj 1.372 -> 2.349 ms`).
- **`TEAL` sparsity tolerance (`Qwen2.5-7B TileLUT v3.2`, `10 x 192`, dense baseline `14.30 / 19.06`):** Element-wise (`elem-1`) `50%` sparsity on `down_proj` only stayed nearly lossless (`14.34 / 19.89`), whereas `Chunk-8` (`24.52 / 26.76`), RMS-sorted `Group-32` (`41.27 / 34.01`), and `ALL 7 projs` (`41,477+ / 9,991+`) degraded severely or collapsed because horizontal `V=8` packing and whitened outlier channels conflict with block thresholding.
- **`1.0 b/w` dense showdown (`Qwen2.5-1.5B` L14, real WT2 Hessian RelMSE):** `TileLUT V=16 + LDLQ + Beam-8` (`1.02-1.08 b/w`) scored `8.15% / 5.64% / 7.38%` (`q / gate / down`) — well below the `25.00%` i.i.d. Gaussian Shannon bound and `Fixed NanoQuant` (`U_b diag(c) V_b^T`: `47.03% / 31.19% / 49.75%`); adding block-256 Hadamard rotation (`RHT256`) gave `8.33% / 5.29% / 7.03%`. End-to-end 28-layer `Qwen2.5-1.5B` at `1.02 b/w` beat `MLX Q2` (`5,874 / 4,879`) with `Stdlib 2,451.84 / WT2 1,422.13` (`2,670.68 / 929.37` after 150-step frozen-code KL polish, `4,122.1s`), but still looped greedily — motivating the pivot to `2.01 b/w` `TileLUT-MoE` on `Qwen3-30B-A3B`.
