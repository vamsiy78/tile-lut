# TileLUT Binary Formats

All headers are **128 bytes**, little-endian `uint32` fields (floats stored as IEEE-754 bit patterns). Payload arrays are **64-byte aligned**. Every file places a `0x53454E54` (`"SENT"`) sentinel immediately after `payload_bytes`, followed by reference token IDs, optional FP32 reference logits for Metal-vs-PyTorch parity verification, and the UTF-8 vocabulary table.

---

## 1. `F3B1` — Tile-Basis MHA + GELU (GPT-2 Family)

- **Magic:** `0x46334231` (`"F3B1"`)
- **Header word indices (`u32`):**
  - `[2]` `vocab_size`, `[3]` `max_seq`, `[4]` `d`, `[5]` `n_heads`, `[6]` `n_layers`, `[7]` `ff_mult` (`dense_inter = 4*d`, `sparse_inter = ff_mult*d`), `[8]` `k_basis`, `[9]` `is_sparse`, `[10]` `n_tiles`, `[11]` `n_shared`, `[12]` `k_routed`, `[13]` `bottleneck`, `[14]` `routed_scale` (`f32`), `[15..16]` `payload_bytes` (`u64`), `[17]` `ref_len`, `[18]` `eng_len`, `[19]` `has_ref_logits`.
- **Payload layout:**
  - `wte` (`FP16`), `wpe` (`FP16`), `ln_f.weight` / `ln_f.bias` (`FP32`).
  - Optional shared `TileRouterV4` tensors (`FP32`) when `is_sparse != 0`.
  - Per layer: `ln1` (w/b), `subln_attn`, `ln2` (w/b), `subln_ffn`, 4 basis banks (`[k_basis][1024]` `FP16`), and 4 projections (`qkv`, `proj`, `fc1`, `fc2`). Each projection stores packed signed INT4 seeds (`k_basis/2` bytes/tile), `FP16` tile scale (`2` bytes/tile), and `FP32` bias.

---

## 2. `F3B2` — Tile-Basis RMSNorm + RoPE + GQA + SwiGLU (SmolLM2 / Llama / Qwen Family)

- **Magic:** `0x46334232` (`"F3B2"`)
- **Header word indices (`u32`):**
  - `[2]` `vocab_size`, `[3]` `max_seq`, `[4]` `d`, `[5]` `n_heads`, `[6]` `n_kv_heads`, `[7]` `head_dim`, `[8]` `n_layers`, `[9]` `dense_inter`, `[10]` `sparse_inter`, `[11]` `k_basis`, `[12]` `is_sparse`, `[13]` `n_tiles`, `[14]` `n_shared`, `[15]` `k_routed`, `[16]` `bottleneck`, `[17]` `routed_scale` (`f32`), `[18]` `rms_eps` (`f32`), `[19]` `rope_theta` (`f32`), `[21]` `tie_lm_head`, `[22..23]` `payload_bytes` (`u64`), `[24]` `ref_len`, `[25]` `eng_len`, `[26]` `has_ref_logits`, `[27]` `dense_l0`.
- **Payload layout:**
  - Same seed/router conventions as `F3B1`, without `wpe`, using weight-only `RMSNorm`, optional untied `lm_head` (`FP16`), **7 basis banks**, and **7 projections** per layer (`q, k, v, o, gate, up, down`).

---

## 3. `F3BL` — Zero-Multiply Residual VQ LUT (Zero-Copy `mmap`)

- **Magic:** `0x4633424C` (`"F3BL"`), **Version:** `1` (`[1]`)
- **Header word indices (`u32`):**
  - `[2]` `vocab_size`, `[3]` `max_seq`, `[4]` `d`, `[5]` `n_heads`, `[6]` `n_kv_heads`, `[7]` `head_dim`, `[8]` `n_layers`, `[9]` `inter`, `[10]` `v_dim` (`8` -> `2.0 b/w`, `16` -> `1.0 b/w`), `[11]` `n_cb` (`2`), `[12]` `tie_lm_head`, `[13]` `rms_eps` (`f32`), `[14]` `rope_theta` (`f32`), `[15..16]` `payload_bytes` (`u64`), `[17]` `ref_len`, `[18]` `eng_len`, `[19]` `has_ref_logits`.
- **Payload layout:**
  - `wte_q` (`INT8`), `wte_sc` (`Group-32 FP16`), `ln_f.weight` (`FP32`), optional untied `lm_head_q` / `lm_head_sc`.
  - Per layer: `ln1` (`FP32`), `ln2` (`FP32`), and 7 projections (`q, k, v, o, gate, up, down`).
  - Each projection stores:
    1. `codes4`: `[n_chunks/4][out_f]` of `uint2` (`8` bytes = `4` consecutive chunks x `2` `uint8` codebook indices).
    2. `codebooks`: `[2][256][v_dim]` `FP16`.
    3. `inv_x_rms`: `[in_f]` `FP16` (input SmoothQuant / RMS whitening multiplier).
    4. `alpha_out`: `[out_f]` `FP16` (per-row output norm scale).
    5. `bias`: `[out_f]` `FP32`.
- **Trailer & alignment:**
  - `0x53454E54` sentinel, `ref_ids`, `eng_ids`, optional `ref_logits` (`FP32`), `vocab_offs` (`vocab_size + 1` `u32`), UTF-8 `vocab_bytes`.
  - Total file size is padded to a **16 KB page boundary** for zero-copy macOS `mmap` + `MTLDevice.makeBuffer(bytesNoCopy:)`.
