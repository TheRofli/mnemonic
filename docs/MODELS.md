# Models Guide (`mnemonic v7.2`)

`mnemonic` works with any MoE or dense GGUF model via `+ LOCAL GGUF` or `mnemo.cmd`, and ships with **5 curated, end-to-end verified models** tuned for `4–9 GiB` RAM budgets on regular Windows PCs (plus optional Vulkan GPU Assist).

> **Runtime Mode vs. Model Quantization:**  
> `Lossless`, `Balanced`, and `Turbo` are **runtime modes on the exact same `Q4` file** — no re-downloading or re-quantizing required. Optional `Q3_K` builds (`E6` / `C3`) are listed separately below as smaller-footprint file choices.

---

## Pick by Available RAM

| Your Free RAM | Recommended Model | Mode (`Balanced` on filled context) | Measured DDR4-3200 (Short / 32K / 128K) | With GPU Assist `MAX` (≤2–2.5 GB VRAM) |
|---|---|---|---:|---:|
| **`10.9–15.1 GiB`** *(Flagship 57B)* | **Qwen4-35B-A3B** (`E6 Q3_K`, `26 GB`, own MTP) | SSD (`mnemo-kv v5.1`) | **`12.5 / 14.0 / 12.2 tok/s`** | **`32.3 / 27.8 / 26.1 tok/s`** *(Full RAM)* |
| **`5.9–6.0 GiB`** *(Standard 16 GB PC)* | **mneme-1 Preview (15B-A2.5B)** (`E5 Q4_K`, `8.0 GB`) | SSD (`mnemo-kv v5.1`) | **`20.5 / 18.3 / 14.7 tok/s`** | `38.3 / 31.7 / 28.7 tok/s` *(Full RAM)* |
| **`5.9–6.0 GiB`** *(Standard 16 GB PC)* | **MiniCPM5-15B-A2.5B** (`E5 Q4_K`, `8.0 GB`) | SSD (`mnemo-kv v5.1`) | **`21.7 / 19.0 / 15.3 tok/s`** | `39.4 / 30.4 / 29.2 tok/s` *(Full RAM)* |
| **`6.5–9.3 GiB`** *(256K Coding MoE)* | **Flint v1.1 (40B-A2.5B)** (`Q4_K`, `23 GB`) | SSD (`AMAX_SKIP + Naive1L`) | **`8.6–9.4 tok/s`** (`8.8` @ 32K) | — |
| **`3.4–12.8 GiB`** *(Fast Agentic 3B)* | **Nanbeige4.3-3B (4B Looped)** (`Q4_K_M + DFlash2`, `3.1 GB`) | Pure CPU / GPU `C4 v5.2` | **`20.6–22.6 tok/s`** *(Pure CPU 4K)* | **`141–203 / 71–98 / 66–85 tok/s`** *(3.6–4.0 GB VRAM)* |

---

## Detailed Model Notes

### 1. `Qwen4-35B-A3B` (`57B` incl. 20B Engram)
- **Architecture:** `40` layers (`30` DeltaNet + `10` Native QSA attention) + built-in MTP block (`blk.40`), `256` experts, `top-8` active (`~3.04 GiB/tok` active in Q4, `~2.40 GiB/tok` in E6 Q3_K).
- **Optimal Profile:** `build-mnemo-clang` (`KMP_BLOCKTIME=1 -t 4` EcoQoS) + built-in self-MTP (`--spec-type draft-mtp`, no separate draft file).
- **Auto E5 (`V2a`):** `-617.5 MiB` dense savings with **`PPL -0.89%`** (keeps `hc_*` at `Q8_0`). Optional `E6 Q3_K` (`26 GiB`) further cuts active bytes and fits all 41 dense layers inside `MAX`'s `2.5 GiB` ceiling.
- **Long Context (`mnemo-kv v5.1` Native QSA + self-MTP, filled context, `Balanced`, `E6 Q3_K`):** SSD (`10.9–15.1 GiB`): **`12.5 / 14.0 / 12.2 tok/s`** (Short / 32K / 128K); Full RAM (`17.8–23.3 GiB`): **`14.0 / 14.5 / 14.3 tok/s`**.
- **GPU Assist (`v7.0.0`, RTX 4070 SUPER):** `MAX` keeps all 41 dense layers on the GPU (`-ngl 99 -nkvo`, `2.51 GB ≤ 2.56 GB`) at 32K and 128K with zero-copy CPU indexer: **`32.3 tok/s`** (Short, `2.28 GB`), **`27.8 tok/s`** (32K, `2.51 GB`), and **`26.1 tok/s`** (128K, `2.51 GB`, `14.6 min` fill).
- **Source:** [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)

### 2. `mneme-1 Preview (15B-A2.5B)` (TheRofli)
- **Architecture:** `28` layers (`minicpm5_moe`), `160` narrow (`512`-row) experts, `top-16` active, `512K` context window (`8.55 GiB` `Q4_K_M`, `8.02 GiB` after Auto E5 `Q4_K` down-projection compression `-536 MiB`).
- **Optimal Profile:** Same `EcoQoS` `-t 3` profile and `mnemo-kv v5.1` + Vulkan GPU sparse attention path as MiniCPM5.
- **Measured DDR4-3200 (`v7.0.0`, filled context, `Balanced`):**
  - SSD (`5.9–6.0 GiB` RAM): **`20.5 / 18.3 / 14.7 tok/s`** (Short / 32K / 128K).
  - Full RAM (`8.4–10.2 GiB` RAM): **`23.6 / 22.3 / 18.5 tok/s`** (Short / 32K / 128K).
  - GPU Assist (`RTX 4070 SUPER`): `GENERATE` **`30.6 tok/s`** at 32K (`1.32 GB` VRAM); `MAX` **`38.3 / 31.7 / 28.7 tok/s`** at Short / 32K (`1.68 GB`, `q8_0/q4_0`) / 128K (`1.36 GB`, GPU sparse KV).
- **Source:** [TheRofli/mneme-1-15B-A2.5B-preview-GGUF](https://huggingface.co/TheRofli/mneme-1-15B-A2.5B-preview-GGUF)

### 3. `MiniCPM5-15B-A2.5B` (OpenBMB)
- **Architecture:** `28` layers, `160` narrow (`512`-row) experts, `top-16` active (`90.1%` routed, `~1.45 GiB/tok` active).
- **Optimal Profile:** `build-mnemo-noomp`, `-nr -t 3 --prio -1 --poll 0` (`EcoQoS`, leaves 5 of 8 physical cores free, `0` UI drops).
- **Auto E5 (`C2`):** Requantizes only the 13 `Q6_K` `ffn_down_exps` tensors to `Q4_K` (`-536 MiB`, `ΔPPL +0.40%`, `KLD 0.026`). Keep `output.weight` at `Q6_K`!
- **Turbo Safety Rule:** Cache-Aware Turbo enforces `cold_min_k >= 8` (never dips below 8 experts on cold start).
- **Long Context (`mnemo-kv v5.1 K8V4`, filled context, `Balanced`):** SSD (`5.9–6.0 GiB`): **`21.7 / 19.0 / 15.3 tok/s`** (Short / 32K / 128K); Full RAM (`8.4–10.1 GiB`): **`25.4 / 21.0 / 21.7 tok/s`**.
- **GPU Assist (`v7.0.0`, RTX 4070 SUPER):** native Vulkan GPU sparse attention (`LLAMA_MNEMO_KV_GPU=1`) runs `GENERATE` at **`29.1 tok/s` (32K, `1.26 GB`)** and **`29.2 tok/s` (128K, `1.30 GB`)**; `MAX` runs **`39.4 / 30.4 / 29.2 tok/s`** at Short / 32K / 128K (`1.30–2.02 GB` VRAM).
- **Source:** [openbmb/MiniCPM5-15B-A2.5B-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF)

### 4. `Flint v1.1 (40B-A2.5B)` (Recursive SI, Apache 2.0)
- **Architecture:** `49` layers (`35` SWA(513) + `14` NoPE full-attention with learned `attn_sinks`), `256` narrow (`512`-row) experts, `top-6` active (`~2.25 GiB/tok` active), native `256K` context.
- **Optimal Profile:** `build-mnemo-noomp`, `-nr -t 4 --prio -1 --poll 0`, `LLAMA_MOE_AMAX_SKIP=1` (`+7.8%` decode / `+9.7%` prefill FREE, `Mean KLD = 0.000000`, `100.000%` Top-1), `Naive1L (k=4, m=2)` (`+11.4%` SSD, 100% SHA-256 bit-exact).
- **Why dense `Q8_0` stays untouched (`SupportsE5 = false`):** Flint's NoPE + `attn_sinks` massive activations make dense `Q8_0` requantization sensitive; keeping the official `Flint-v1.1-Q4_K_M.gguf` unmodified preserves full accuracy.
- **Measured DDR4-3200:** `12.8–13.4 tok/s` (Full-RAM), `8.6–9.4 tok/s` (`8.5 GiB` SSD), `7.4–8.6 tok/s` (`6.5 GiB` SSD), **`8.79 tok/s` @ `32K`** (`1.32 ms/t` KV, `100%` S-NIAH/MK-NIAH/VT-4hop), **`9.63 tok/s` @ `256K` allocation (`9.32 GiB` WS, `0.32 GiB` KV vs `7.17 GiB` FP16!)**.
- **Source:** [ggml-org/Flint-v1.1-GGUF](https://huggingface.co/ggml-org/Flint-v1.1-GGUF)

### 5. `Nanbeige4.3-3B (4B Looped)` + `DFlash2` (Nanbeige, Apache 2.0)
- **Architecture:** `22` physical dense layers executed in **`2` recurrent loops (`num_loops = 2`, 44 logical attention layers)**, `48Q / 8KV`, `head_dim = 128`, `512K` native context, paired with a 5-layer block-diffusion **`DFlash2`** drafter (`490 MiB`).
- **Optimal Profile (`v7.2.0`):** Single official `Q4_K_M` (`2.60 GiB`, beats `Q3_K` on both CPU and GPU thanks to `kq256 Q6_K`), `^token_embd\.weight=CPU` (`-399 MiB` VRAM, 0% speed loss), `ngram-mod,draft-dflash2` chaining, `LLAMA_DFLASH_MAX_KV=4096` (`-632 MiB` VRAM at 128K), and **`C4 v5.2` Vulkan GPU Sparse Attention** (`p48_8`) at `>=16K`.
- **Measured (`v7.2.0`, RTX 4070 SUPER / Ryzen 7 5800XT DDR4-3200):**
  - **GPU `4K` (`3.6 GiB` VRAM):** **`140.8 / 147.2 / 156.5 tok/s`** (`Lossless / Balanced / Turbo`), **`202.9 tok/s`** on code edits (`8/8` Python unit tests PASS in `Lossless`).
  - **GPU `32K` (`24K` filled, `C4 v5.2`, `3.75–3.97 GiB` VRAM):** **`71.3 / 84.3 / 88.8–98.0 tok/s`** (`14/16 = 87.5%` 32K RULER in Lossless).
  - **GPU `128K` (`96K` filled, `C4 v5.2`, `4.04 GiB` VRAM):** **`65.9 / 73.8 / 85.0 tok/s`** (`Compact-96` for 6 GB GPUs: **`81.6 tok/s`** in `3.71 GiB` VRAM; `6/7 = 85.7%` 82K RULER incl. `VT-4hop`).
  - **4 GB GPU (`2.58 GiB` VRAM, no `DFlash2`, `C4 v5.2 slots=128`):** **`52.9` (`4K`) / `51.2 tok/s` (`24K`)**.
  - **Pure CPU (`0 VRAM`, `-t 5 -lm dio`, `kq256 Q6_K` + `DFlash2 n=5`):** **`20.6 / 21.1 / 22.6 tok/s`** (`4K`, `3.37 GiB` WS, `0 / 4,995` UI drops), **`20.6 tok/s`** @ `12K` Turbo.
- **Source:** [Nanbeige/Nanbeige4.3-3B-GGUF](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF) · [aj9o9/Nanbeige4.3-3B-Dflash2-GGUF](https://huggingface.co/aj9o9/Nanbeige4.3-3B-Dflash2-GGUF)

---

## Advanced / Ultra-Large MoE (`80B+` & Small-GPU Hybrid)

- **`Qwen3-Next-80B-A3B-Instruct-Q4_K_M` (`45.09 GiB` GGUF, `96.7%` routed, `48L × 512` experts):**
  - Pure-CPU in `6.5 GiB` busy 16 GB PC limiter: **`5.6–5.9 tok/s`** (`5.8–6.1 GiB` WS, `TTFT 8.0–9.9 s`, `16×` less Standby) vs Stock `mmap` `3.0–3.1 tok/s` (`TTFT 25–37 s`).
  - Small-GPU Hybrid (`1.80 GiB` VRAM, 0 experts in VRAM + `9.2 GiB` RAM + NVMe): **`9.1–10.9 tok/s`**, 100% bit-exact (`4×–6×` faster TTFT vs GPU+CPU `mmap`).
