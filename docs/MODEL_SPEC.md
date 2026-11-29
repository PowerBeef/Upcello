# Kandinsky-ImageSR-2.0 Model, Pipeline & Compute Specification

> **Upstream Sources Verified:**
> - Hugging Face Model Repo: `kandinskylab/Kandinsky-ImageSR-2.0` (`rev 7b97cf49816622f60b1b5282dab0e1d24b553171`: `model_index.json`, `transformer/config.json`, `transformer/diffusion_pytorch_model.safetensors`, `vae/config.json`, `vae/diffusion_pytorch_model.safetensors`)
> - Hugging Face Space Demo: `kandinskylab/Kandinsky-ImageSR-2.0-Demo` (`app.py`, `kandinsky_image_sr/*`)
> - Upstream Inference Package: `github.com/kandinskylab/kandinsky-image-sr` (`v1.1.1`) & `huggingface/diffusers@v0.41.0`

---

## 1. Executive Summary & Eight Foundational Discoveries

`kandinskylab/Kandinsky-ImageSR-2.0` is **not** a multi-step text-conditioned diffusion pipeline. It is a **deterministic, single-step (1-NFE) Rectified Flow super-resolution model** operating on fixed `1024 × 1024` pixel tiles (`128 × 128 × 16` FLUX.1 VAE latents -> `64 × 64 = 4,096` visual tokens), with one set of weights serving **`×1` enhancement, `×2` upscaling, and `×4` upscaling**.

1. **Offline AdaLN Pre-Baking Saves `2.29 GB` & `596M` Params vs. Unbaked AdaLN with `0.000000` Error:**
   The unbaked transformer architecture totals **4,529,059,392 params (`10.250 GB`; `4.61B` / `10.42 GB` combined with FLUX.1 VAE)**, of which **596,044,288 params (`2.384 GB`)** are FP32 AdaLN modulation layers (including `196.99M` params / `788 MB` of unused cross-attention modulation weights). Because the model strictly accepts **26 fixed `baked_timesteps`** (`×1`, `×2`, `×4`; upstream `rev 7b97cf49` ships `baked_visual_modulation: true` with `3,958,950,976` transformer params), folding `(scale + 1.0)` and `xattn_bias_table` offline into Upcello's **`93.72 MB` (`89.38 MiB`) FP32 lookup table** (`50 × [26, 7, 2560]` + `[26, 2, 2560]`) leaves **3.933B active BF16 DiT projection params + `83.75M` active VAE params (`4.02B` active params total)**:
   - **Studio W8A8 (`int8` per-channel, SmoothQuant, Universal Default):** **`4.20 GB`** (`3.91 GiB`)
   - **Reference BF16 (Pre-baked, Lossless, Optional):** **`8.13 GB`** (`7.57 GiB`)
2. **True One-Step Rectified Flow Update (No CFG, No Noise):**
   Each tile executes **1** VAE Encode -> **1** 50-block DiT forward pass -> `z_hr = z_lq - t * v_theta(z_lq, t)` -> **1** VAE Decode. `upscale_factor` (`1`, `2`, or `4`) never enters the DiT; it selects input crop (`1024`, `512`, or `256` px before Keys Bicubic resize to `1024²`, with `1024 -> 1024` as an exact 1:1 bypass) and timestep `t`.
3. **Zero-Text Cross-Attention Is a Single FP32 Vector Addition per Block:**
   With 4 identical zero text tokens, `V` is identical across all 4 positions so `softmax(QK^T)V` is invariant to `Q`. All 50 cross-attention layers collapse mathematically to `x = (x1.float() + xattn_bias_table[t_idx]).to(BF16)` (`[26, 2560]` FP32 per block).
4. **FLUX.1 VAE `shift_factor` (`0.1159`) Is IGNORED:**
   Although `vae/config.json` inherits `"shift_factor": 0.1159` from `FLUX.1-schnell`, `KandinskyImageSRPipeline` strictly uses **`scaling_factor = 0.3611` only** (`z_lq = mode * 0.3611`, `dec_in = corrected / 0.3611`). Prune dead `logvar` channels `16..31` of `encoder.conv_out` offline (`83.82M -> 83.75M` active VAE params).
5. **Asymmetric Patchify vs. Unpatchify Channel Order:**
   - `visual_embeddings` packs each `2×2` patch as **`(pT=1, pH=2, pW=2, C=16)`**.
   - `out_layer` unpacks its 64 output channels as **`(C=16, pT=1, pH=2, pW=2)`**!
6. **Asymmetric VAE `Downsample2D` Padding & Mid-Block `16,384`-Token Attention:**
   - `Downsample2D` uses explicit asymmetric zero-pad `(left=0, right=1, top=0, bottom=1)` followed by `Conv2d(3×3, stride=2, pad=0)`.
   - Both Encoder and Decoder `mid_block.attentions.0` run **`H = 1, D = 512, S = 128 × 128 = 16,384`** attention (`512 MiB` naive BF16 scores); **FlashAttention supporting `D = 512` is mandatory in the VAE**.
7. **VAE Is `27.3%` of Total Compute AND Dominates Peak Activation Memory:**
   Total work per `1024 × 1024` tile is **`56.279 TFLOPs`**: DiT = `40.924T` (`72.7%`), VAE Encoder = `4.883T` (`8.7%`), VAE Decoder = `10.472T` (`18.6%`). DiT activation peak is only `120 MiB` BF16, whereas unfused VAE Decoder `1024²` feature maps peak at `1,280 MiB` (reduced to **`496.0 MiB`** inside a `512 MiB` iOS placement heap via bit-exact `16 × 64`-row strip-tiling; see `docs/RUNTIME_ENGINE.md`).
8. **100% Compute-Bound + BF16 Native Dynamic Range:**
   With `M = S = 4096`, DiT GEMMs (`975-1,808 FLOPs/B`), FlashAttention (`2,048-8,192 FLOPs/B`), and VAE Conv2D (`576-2,226 FLOPs/B`) are heavily compute-bound. Both FLUX.1 VAE (`force_upcast: true`, BF16 weights) and the 50-block BF16 DiT risk overflow in uncalibrated FP16.

---

## 2. Diffusion Transformer (`KandinskyImageSRBakedTransformer3DModel`)

### 2.1 Hyperparameters (`transformer/config.json`)

| Parameter | Exact Value | Derived / Significance |
|---|---|---|
| `num_visual_blocks` (`L`) | `50` | 50 identical visual blocks (`0..49`), all verified identical in safetensors |
| `model_dim` (`D`) | `2560` | Residual hidden dimension |
| `ff_dim` (`D_ff`) | `10240` | `4 × D`; standard 2-layer bias-free **exact erf GELU** MLP (*not* SwiGLU) |
| `axes_dims` | `[32, 48, 48]` | `(T, H, W)` 3D RoPE dims -> **`head_dim = 128`**, **`num_heads = 20`** |
| `patch_size` | `(1, 2, 2)` | `1 × 2 × 2 = 4` latent pixels/token; `in_visual_dim = out_visual_dim = 16` -> `64` |
| `visual_cond` | `false` | No channel concatenation or mask |
| `attention_type` | `"regular"` | Dense bidirectional self-attention (`S = 64 × 64 = 4,096` tokens) |
| `baked_latent_size` | `128` | Strict `128 × 128` latent (`1024 × 1024` pixel tile) |
| `baked_timesteps` | 26 floats | `[0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18, 0.1885, 0.207, 0.21, 0.2255, 0.244, 0.27, 0.278, 0.3, 0.312, 0.346, 0.38]` (upstream `baked_visual_modulation: true`, serving `×1` enhancement alongside `×2` and `×4`) |

### 2.2 Per-Block Tensor Inventory & Pre-Baked Tables

- **Offline Pre-Baked FP32 Tables (`93.72 MB` / `89.38 MiB` total across 26 timesteps, `0.000000` error):**
  - `block_cond_table[50][26, 7, 2560]` FP32 (`93.18 MB` / `88.87 MiB`): `[sa_shift, sa_scale + 1.0, sa_gate, xattn_bias, ff_shift, ff_scale + 1.0, ff_gate]`
  - `out_cond_table[26, 2, 2560]` FP32 (`0.53 MB` / `0.51 MiB`): `[out_shift, out_scale + 1.0]`
- **Active Visual Weights per Block (`i = 0..49`, `78.65M` params/block):**
  - `to_query`, `to_key`, `to_value`: `[2560, 2560]` + bias `[2560]` (offline-fused into `[7680, 2560]` + `[7680]` bias)
  - `query_norm.weight`, `key_norm.weight`: `[128]` BF16 (per-head FP32 RMSNorm with `eps = finfo(fp32).eps = 1.1920929e-7`)
  - `self_attention.out_layer`: `[2560, 2560]` + bias `[2560]`
  - `feed_forward.in_layer`: `[10240, 2560]` (**no bias**), exact erf GELU `0.5 * h * (1 + erf(h / sqrt(2)))`
  - `feed_forward.out_layer`: `[2560, 10240]` (**no bias**)
- **Boundary Projections:** `visual_embeddings.in_layer` (`[2560, 64]` + bias) and `out_layer.out_layer` (`[64, 2560]` + bias) kept in BF16 (`0.66 MB` total).

### 2.3 Exact Forward Equations

1. **Patchify:** Pack `hidden_states [1, 128, 128, 16]` BF16 in `(pT=1, pH=2, pW=2, C=16)` order (`p[(dy*2+dx)*16 + c]`) -> `[4096, 64]` -> linear `W_in, b_in` -> `x [4096, 2560]`.
2. **Static 3D RoPE (`axes_dims = [32, 48, 48]`, `max_period = 10000`, FP32 interleaved pairs):**
   - `T = 0` -> channels `0..31` are **identity (unrotated)**!
   - Channels `32..79` rotate by `py * 10000^(-k/24)` (`k = 0..23`); channels `80..127` rotate by `px * 10000^(-k/24)`. Factored table = **`24 KiB` FP32** (`4 × [64, 24]`, `12 KiB` per spatial axis).
   - Interleaved pair formula: `x'[2i] = x[2i]*cos - x[2i+1]*sin`, `x'[2i+1] = x[2i]*sin + x[2i+1]*cos`.
3. **50 Visual Blocks (`i = 0..49`):**
   ```text
   h = (LayerNorm_FP32_no_affine(x, eps=1e-5) * (sa_scale + 1) + sa_shift).to(BF16)
   Q, K, V = split(linear(h, W_qkv, b_qkv)).reshape(4096, 20, 128)
   Q = apply_rope_fp32(rmsnorm_fp32(Q, w_qnorm, eps=1.1920929e-7).to(BF16)).to(BF16)
   K = apply_rope_fp32(rmsnorm_fp32(K, w_knorm, eps=1.1920929e-7).to(BF16)).to(BF16)
   attn_out = linear(SDPA(Q, K, V, scale=1/sqrt(128)).reshape(4096, 2560), W_o, b_o)
   x1 = (x.float() + sa_gate * attn_out.float()).to(BF16)
   x = (x1.float() + xattn_bias[t_idx]).to(BF16)

   h = (LayerNorm_FP32_no_affine(x, eps=1e-5) * (ff_scale + 1) + ff_shift).to(BF16)
   ff_in = linear_nobias(h, W_ff_in).to(BF16)
   ff_out = linear_nobias(gelu_exact(ff_in.float()).to(BF16), W_ff_out)
   x = (x.float() + ff_gate * ff_out.float()).to(BF16)
   ```
4. **Unpatchify & 1-Step Flow Update:**
   ```text
   h = (LayerNorm_FP32_no_affine(x, eps=1e-5) * (out_scale + 1) + out_shift).to(BF16)
   y = linear(h, W_out, b_out)                       # [4096, 64]
   # ASYMMETRIC UNPATCHIFY: (C=16, pT=1, pH=2, pW=2)
   pred[c, py*2 + dy, px*2 + dx] = float(y[py*64 + px, c*4 + dy*2 + dx])
   dec_in = ((z_lq - t * pred) / 0.3611).to(BF16)    # NO shift_factor!
   ```

---

## 3. FLUX.1-schnell VAE (`AutoencoderKL`, `83.75M` Active BF16 Params = `167.5 MB`)

- **Config:** `in/out = 3`, `latent_channels = 16`, `block_out_channels = [128, 256, 512, 512]`, `layers_per_block = 2` (Enc: `2` ResNets/block; Dec: `3` ResNets/block), `GroupNorm(32, eps=1e-6, affine=True)`, `SiLU`, no `quant_conv` / `post_quant_conv`, `scaling_factor = 0.3611` (**ignore `shift_factor = 0.1159`**).
- **Encoder (`34.20M` params after pruning `conv_out[16..31]`):** `pixels * 2 - 1` (`1024²×3`) -> `conv_in(3->128)` -> `down_blocks.0 (1024², 128) + asym Downsample2D` -> `down_blocks.1 (512², 128->256) + asym Downsample2D` -> `down_blocks.2 (256², 256->512) + asym Downsample2D` -> `down_blocks.3 (128², 512)` -> `mid_block (ResNet -> Attn[H=1,D=512,S=16384] -> ResNet)` -> `GN+SiLU+conv_out(512->16)` -> `z_lq = mean.float() * 0.3611`.
- **Decoder (`49.55M` params):** `(corrected / 0.3611).to(BF16)` (`128²×16`) -> `conv_in(16->512)` -> `mid_block (ResNet -> Attn[H=1,D=512,S=16384] -> ResNet)` -> `up_blocks.0 (128², 512, 3 ResNets + Upsample2D)` -> `up_blocks.1 (256², 512, 3 ResNets + Upsample2D)` -> `up_blocks.2 (512², 512->256, 3 ResNets + Upsample2D)` -> `up_blocks.3 (1024², 256->128, 3 ResNets)` -> `GN+SiLU+conv_out(128->3)` -> `(clamp(-1,1) + 1) * 0.5`.

---

## 4. Creativity Dial, Timesteps & Tiling Specification

### 4.1 Exact Creativity Lookup Table (`pipeline.py`, 26 Baked Timesteps)

| Creativity | Semantic Label | `×1` Timestep `t` | `×1` Index | `×2` Timestep `t` | `×2` Index | `×4` Timestep `t` | `×4` Index |
|:---:|---|---:|---:|---:|---:|---:|---:|
| `0` | Faithful | `0.0050` | `0` | `0.0700` | `7` | `0.1700` | `13` |
| `1` | Crisp | `0.0150` | `2` | `0.0860` | `8` | `0.1885` | `15` |
| `2` | Clean | `0.0250` | `4` | `0.1180` | `10` | `0.2070` | `16` |
| `3` | Natural | `0.0350` | `5` | `0.1340` | `11` | `0.2255` | `18` |
| **`4`** | **Balanced (Default)** | **`0.0500`** | **`6`** | **`0.1500`** | **`12`** | **`0.2440`** | **`19`** |
| `5` | Detailed | `0.0700` | `7` | `0.1800` | `14` | `0.2780` | `21` |
| `6` | Rich | `0.0860` | `8` | `0.2100` | `17` | `0.3120` | `23` |
| `7` | Textured | `0.1000` | `9` | `0.2700` | `20` | `0.3460` | `24` |
| `8` | Reimagined | `0.1180` | `10` | `0.3000` | `22` | `0.3800` | `25` |

*(Extra legacy `×1` baked timesteps `0.0100` and `0.0200` reside at indices `1` and `3`; runtime matches timesteps dynamically against the `.upcello` manifest's `baked_timesteps` array.)*

### 4.2 Tiling & Boundary-Aware Periodic Hann Blending

- **Fixed Output Tile:** `T_hr = 1024` px · **Input Crop:** `T_lq = 1024` (`×1`), `512` (`×2`), or `256` (`×4`) · **Overlap:** `25%` (`stride_hr = 768`, `stride_lq = 768` / `384` / `192`).
- **Max Output Cap:** `MAX_OUTPUT_SIDE = 8192` (`11 × 11 = 121` tiles).
- **Small-Image Pad:** Replicate-pad bottom/right only if `H < T_lq` or `W < T_lq`; crop back to `H*scale × W*scale`.
- **Tile Positions:** `range(0, L - T_lq, stride_lq)`, snapping final tile flush to `L - T_lq` if `pos[-1] + T_lq < L`.
- **Pre-Upscale:** Keys Bicubic (`a = -0.75`, `align_corners = false`, exact 1:1 bypass at `×1`) to `1024 × 1024`, clamped to `[0.0, 1.0]`.
- **Periodic Hann Window:** `wy[y] = 0.5 - 0.5 * cos(2*pi*y / 1024)`, `wx[x] = 0.5 - 0.5 * cos(2*pi*x / 1024)`, forcing outer halves (`0..511` on first row/col, `512..1023` on last row/col) to `1.0`.
- **Row-Streaming FP32 Ring Accumulator:** `1024 × W_out × 4 floats` = **`128 MiB` max even at 8K** (saving `896 MiB` vs. a full-frame FP32 accumulator).

---

## 5. Compute Breakdown & Quantization Sensitivity Map

### 5.1 Per-Tile FLOPs (`1024 × 1024`, `1 MAC = 2 FLOPs`)

| Stage | FLOPs / Tile | Share | Arithmetic Intensity | Regime |
|---|---:|---:|---:|---|
| DiT 50× FFN GEMMs (`4096×2560<->10240`) | `21.475 TFLOPs` | `38.2%` | `1,365-1,808 FLOPs/B` | Compute-bound |
| DiT 50× Attention QKV + Out GEMMs | `10.737 TFLOPs` | `19.1%` | `975-1,707 FLOPs/B` | Compute-bound |
| DiT 50× FlashAttention (`S=4096, H=20, D=128`) | `8.590 TFLOPs` | `15.3%` | `2,048 FLOPs/B` | Compute-bound |
| DiT Norms / AdaLN / RoPE / GELU | `0.120 TFLOPs` | `0.2%` | `2-10 FLOPs/B` | Fuse! |
| VAE Encoder (`4.30T` Conv + `0.58T` Mid-Attn) | `4.883 TFLOPs` | `8.7%` | `576-8,192 FLOPs/B` | Compute-bound |
| VAE Decoder (`9.89T` Conv + `0.58T` Mid-Attn) | `10.472 TFLOPs` | `18.6%` | `576-8,192 FLOPs/B` | Compute-bound |
| **Grand Total per Tile** | **`56.279 TFLOPs`** | **`100.0%`** | | **100% Compute-Bound** |

### 5.2 Precision & Quantization Tiers (`UPCM` v1)

- **Tier 0 (MUST STAY FP32 - `93.74 MB` Reference / `101.93 MB` Studio):** Pre-baked `block_cond_table[50][26, 7, 2560]` (`93.18 MB`), `out_cond_table[26, 2, 2560]` (`0.53 MB`), `24 KiB` RoPE cos/sin & rotation, LayerNorm & QK-RMSNorm reductions, SDPA softmax accumulation, residual additions, flow update, Hann ring accumulator, plus `4.61 MB` `ch_scale` and `3.58 MB` `smooth_scale` in `Studio`.
- **Tier 1 (MUST STAY BF16 - `169.21 MB`):** `visual_embeddings.in_layer`, `out_layer.out_layer`, all attention biases, `query_norm`/`key_norm` scales, and the entire FLUX.1 VAE Encoder & Decoder (`167.5 MB`).
- **Tier 2 (All 50 DiT Linear Projections - `3.93B` params):** SmoothQuant unscaled `W8A8` (`int8 × int8 -> int32` with FP32 per-token × per-channel dequantization) for the universal default **`Studio` (`4.20 GB`)** tier (`43.90 - 43.98 dB` PSNR, `0.57` ΔE₀₀ across macOS and iOS); lossless `BF16` for the optional **`Reference` (`8.13 GB`)** tier (`48.15 dB` PSNR).
