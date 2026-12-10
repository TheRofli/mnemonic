# Models Guide (`mnemonic v6.3-v6.8`)

`mnemonic` works with any MoE GGUF model via `+ LOCAL GGUF` or `mnemo.cmd`, and ships with **4 curated, end-to-end verified MoE models** tuned for `4–9 GiB` RAM budgets on regular Windows PCs.

> **Runtime Mode vs. Model Quantization:**  
> `Lossless`, `Balanced`, and `Turbo` are **runtime modes on the exact same `Q4` file** — no re-downloading or re-quantizing required. Optional `Q3_K` builds (`E6` / `C3`) are listed separately below as smaller-footprint file choices.

---

## Pick by Available RAM

| Your Free RAM | Recommended Model | Mode (Same Q4 File) | Measured DDR4-3200 | Est. DDR5-5600+ *(Projected)* |
|---|---|---|---:|---:|
| **`4.0–4.5 GiB`** *(Busy 16 GB PC)* | **MiniCPM5-15B-A2.5B** (`E5 C2`) | `Balanced` / `Turbo` | **`14.4–15.9 tok/s`** | `~25–28 tok/s` |
| **`5.5–6.2 GiB`** *(Standard 16 GB PC)* | **MiniCPM5-15B-A2.5B** (`E5 C2`) | `Turbo` (`4K` → **`128K`!**) | **`14.7–18.2 tok/s`** (`16.0` @ 128K!) | `~26–36 tok/s` |
| **`6.9–9.0 GiB`** *(Clean 16 GB PC)* | **LFM2.5-24B-A2B** (`E5 C2 + DSpark-Q4`) | `Lossless` (`PPL -0.49%`) | **`11.5–14.7 tok/s`** | `~20–27 tok/s` |
| **`6.5–9.3 GiB`** *(256K Coding MoE)* | **Flint v1.1 (40B-A2.5B)** (`AMAX_SKIP + Naive1L`) | `Lossless` / `Turbo` (`32K–256K`) | **`8.6–9.4 tok/s`** (`8.8` @ 32K) | `~15–17 tok/s` |
| **`7.8–9.2 GiB`** *(Flagship 57B)* | **Qwen4-35B-A3B** (`V2a + 65k MTP`) | `Turbo-3%` (`+2.85%` PPL) | **`10.0 tok/s`** (`8.9` @ 32K) | `~18–19 tok/s` |
| **`7.8 GiB`** *(Max Speed 57B, `Q3_K`)* | **Qwen4-35B-A3B** (`E6 Q3_K` quant) | `Dynamic Tail p=0.88` | **`10.5–11.0 tok/s`** | `~19–21 tok/s` |

---

## Detailed Model Notes

### 1. `MiniCPM5-15B-A2.5B` (OpenBMB)
- **Architecture:** `28` layers, `160` narrow (`512`-row) experts, `top-16` active (`90.1%` routed, `~1.45 GiB/tok` active).
- **Optimal Profile:** `build-mnemo-noomp`, `-nr -t 3 --prio -1 --poll 0` (`EcoQoS`, leaves 5 of 8 physical cores free, `0` UI drops).
- **Auto E5 (`C2`):** Requantizes only the 13 `Q6_K` `ffn_down_exps` tensors to `Q4_K` (`-536 MiB`, `ΔPPL +0.40%`, `KLD 0.026`). Keep `output.weight` at `Q6_K`!
- **Turbo Safety Rule:** Cache-Aware Turbo enforces `cold_min_k >= 8` (never dips below 8 experts on cold start).
- **Long Context (`mneme-kv v4.0 K8V4`):** `14.7 tok/s` @ `32K`, **`15.1 tok/s` @ `64K`** (`100%` S-NIAH/MK-NIAH/VT-4hop), and **`16.0 tok/s` @ `128K` inside `6.23 GiB` RAM** (`2.78 ms/t` KV, `0` UI drops!).
- **GPU Assist (`v6.8.8`, RTX 4070 SUPER):** its whole dense part fits; `GENERATE` 39.5 tok/s at 8K (CPU 23.7); at long contexts the KV cache of the last layers stays in VRAM and `mneme-kv` serves the rest from RAM / NVMe: 34.1 tok/s at 32K in `GENERATE` (1.3 GB), 32.1 at 128K in `MAX` (1.6 GB), CPU 23.3-23.6.
- **Source:** [openbmb/MiniCPM5-15B-A2.5B-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF)

### 2. `Flint v1.1 (40B-A2.5B)` (Recursive SI, Apache 2.0)
- **Architecture:** `49` layers (`35` SWA(513) + `14` NoPE full-attention with learned `attn_sinks`), `256` narrow (`512`-row) experts, `top-6` active (`~2.25 GiB/tok` active), native `256K` context.
- **Optimal Profile:** `build-mnemo-noomp`, `-nr -t 4 --prio -1 --poll 0`, `LLAMA_MOE_AMAX_SKIP=1` (`+7.8%` decode / `+9.7%` prefill FREE, `Mean KLD = 0.000000`, `100.000%` Top-1), `Naive1L (k=4, m=2)` (`+11.4%` SSD, 100% SHA-256 bit-exact).
- **Why dense `Q8_0` stays untouched (`SupportsE5 = false`):** Flint's NoPE + `attn_sinks` massive activations make dense `Q8_0` requantization sensitive; keeping the official `Flint-v1.1-Q4_K_M.gguf` unmodified preserves full accuracy.
- **Measured DDR4-3200:** `12.8–13.4 tok/s` (Full-RAM), `8.6–9.4 tok/s` (`8.5 GiB` SSD), `7.4–8.6 tok/s` (`6.5 GiB` SSD), **`8.79 tok/s` @ `32K`** (`1.32 ms/t` KV, `100%` S-NIAH/MK-NIAH/VT-4hop), **`9.63 tok/s` @ `256K` allocation (`9.32 GiB` WS, `0.32 GiB` KV vs `7.17 GiB` FP16!)**.
- **Source:** [ggml-org/Flint-v1.1-GGUF](https://huggingface.co/ggml-org/Flint-v1.1-GGUF)

### 3. `Qwen4-35B-A3B` (`57B` incl. 20B Engram)
- **Architecture:** `40` layers (`30` DeltaNet + `10` Native QSA attention), `256` experts, `top-8` active (`~3.04 GiB/tok` active).
- **Optimal Profile:** `build-mnemo-clang` (`KMP_BLOCKTIME=1 -t 4` EcoQoS) + `FR-Spec 65k` MTP (`820 MiB` draft, `72 MiB` head, `n_max=1`, `prefetch=off`).
- **Auto E5 (`V2a`):** `-617.5 MiB` dense savings with **`PPL -0.89%`** (keeps `hc_*` at `Q8_0`).
- **v6.3 SSD Turbo-3% (`Q4`):** Uses `TAIL_TOPP=0.84, MIN_K=4, COLD_TOPP=0.68, COLD_MIN_K=4` (`ΔPPL = +2.85%`, `KLD 0.1183`) for **`10.0 tok/s` in `7.84 GiB` RAM** (Full-RAM keeps gentler `0.90/5` to maximize MTP acceptance).
- **Long Context (`mneme-kv v4.0 Native QSA K8V4 + MTP`):** `9.0 tok/s` @ `4K`, **`9.1 tok/s` @ `16K`**, **`8.92 tok/s` @ `32K`** (`+48.7%` vs Stock `6.0`, `1.71 ms/t` KV, `100%` S-NIAH/MK-NIAH, `0` UI drops).
- **GPU Assist (`v6.8.8`, RTX 4070 SUPER):** the dense part (`2.4 GiB`) is over the 2 GB ceiling, so Qwen4's `MAX` may take 2.5 GB, and `GENERATE` / `MAX` hold the output head and the dense part of the last 11 / 32-36 layers. Speculative decoding uses the MTP block in the model file itself (no separate draft): `MAX` 27.7 tok/s at 8K and 24.9 at 128K (2.2 GB), CPU with MTP 13.4 / 14.7.
- **Source:** [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)

### 4. `LFM2.5-24B-A2B` (Liquid AI)
- **Architecture:** `40` layers (`30` ShortConv + `10` GQA attention), `64` experts, `top-4` active (`~1.45 GiB/tok` active after E5 C2). Because `k_train = 4`, `mnemonic` automatically locks `Balanced` / `Turbo` so it runs **100% lossless**.
- **Auto E5 (`C2`):** Requantizes the 18 `Q6_K` `ffn_down_exps` tensors to `Q4_K` (`-891 MiB`, **`PPL -0.49%`**, `KLD 0.0553`, `Top-1 89.95%`) + compresses `DSpark` F16 → `Q4_K_M` (`183 MiB`).
- **Measured DDR4-3200 (`-t 4` Zero-Lag):** `18.2 tok/s` Full-RAM (`+11.7%` vs orig `16.3`, `13.15 GiB` WS; up to `21.6` @ `-t 7`), **`11.5 tok/s` (`6.97 GiB` SSD, `+21.1%` vs orig `9.5`)**, `14.7 tok/s` (`8.9 GiB` SSD), `0.22 ms/t` `mneme-kv v4.0` KV @ `32K` (`95.0%` hit).
- **Source:** [LiquidAI/LFM2.5-24B-A2B-GGUF](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF)

---

## Advanced / Ultra-Large MoE (`80B+` & Small-GPU Hybrid)

- **`Qwen3-Next-80B-A3B-Instruct-Q4_K_M` (`45.09 GiB` GGUF, `96.7%` routed, `48L × 512` experts):**
  - Pure-CPU in `6.5 GiB` busy 16 GB PC limiter: **`5.6–5.9 tok/s`** (`5.8–6.1 GiB` WS, `TTFT 8.0–9.9 s`, `16×` less Standby) vs Stock `mmap` `3.0–3.1 tok/s` (`TTFT 25–37 s`).
  - Small-GPU Hybrid (`1.80 GiB` VRAM, 0 experts in VRAM + `9.2 GiB` RAM + NVMe): **`9.1–10.9 tok/s`**, 100% bit-exact (`4×–6×` faster TTFT vs GPU+CPU `mmap`).
