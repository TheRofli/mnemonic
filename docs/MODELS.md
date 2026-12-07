# Models Guide (`mnemonic v6.1`)

`mnemonic` works with any MoE GGUF model via `+ LOCAL GGUF` or `mnemo.cmd`, and ships with **3 curated, end-to-end verified MoE models** tuned for `4–8 GiB` RAM budgets on regular Windows PCs.

> **Runtime Mode vs. Model Quantization:**  
> `Lossless`, `Balanced`, and `Turbo` are **runtime modes on the exact same `Q4` file** — no re-downloading or re-quantizing required. Optional `Q3_K` builds (`E6` / `C3`) are listed separately below as smaller-footprint file choices.

---

## Pick by Available RAM

| Your Free RAM | Recommended Model | Mode (Same Q4 File) | Measured DDR4-3200 | Est. DDR5-5600+ *(Projected)* |
|---|---|---|---:|---:|
| **`4.0–4.5 GiB`** *(Busy 16 GB PC)* | **MiniCPM5-15B-A2.5B** (`E5 C2`) | `Balanced` / `Turbo` | **`14.4–15.9 tok/s`** | `~25–28 tok/s` |
| **`5.5–6.0 GiB`** *(Standard 16 GB PC)* | **MiniCPM5-15B-A2.5B** (`E5 C2`) | `Balanced` / `Turbo` | **`17.0–20.1 tok/s`** | `~30–36 tok/s` |
| **`7.0–9.0 GiB`** *(Clean 16 GB PC)* | **LFM2.5-24B-A2B** (`+ DSpark-Q4`) | `Lossless` (100% bit-exact) | **`11.9–14.7 tok/s`** | `~21–26 tok/s` |
| **`7.8–8.5 GiB`** *(Flagship 57B)* | **Qwen4-35B-A3B** (`V2a + 65k MTP`) | `Turbo-A` (`+0.96%` PPL) / `Turbo-B` | **`9.5–10.0 tok/s`** | `~17–19 tok/s` |
| **`7.8 GiB`** *(Max Speed 57B, `Q3_K`)* | **Qwen4-35B-A3B** (`E6 Q3_K` quant) | `Dynamic Tail p=0.88` | **`10.5–11.0 tok/s`** | `~19–21 tok/s` |

---

## Detailed Model Notes

### 1. `MiniCPM5-15B-A2.5B` (OpenBMB)
- **Architecture:** `28` layers, `160` narrow (`512`-row) experts, `top-16` active (`90.1%` routed, `~1.45 GiB/tok` active).
- **Optimal Profile:** `build-mnemo-noomp`, `-nr -t 4 --prio -1 --poll 50` (leaves 50% CPU free, `0` UI drops).
- **Auto E5 (`C2`):** Requantizes only the 13 `Q6_K` `ffn_down_exps` tensors to `Q4_K` (`-536 MiB`, `ΔPPL +0.40%`, `KLD 0.026`). Keep `output.weight` at `Q6_K`!
- **Turbo Safety Rule:** Cache-Aware Turbo enforces `cold_min_k >= 8` (never dips below 8 experts on cold start).
- **Long Context (`mneme-kv v2.1 K8V4`):** `16.9 tok/s` @ `4K` Full-RAM (`14.1` in `5.62 GiB` SSD), `12.2–16.1 tok/s` @ `16K`, `9.5–11.9 tok/s` @ `32K` (`7.5 tok/s` in `5.63 GiB` RAM), **`100%` RULER**.
- **Source:** [openbmb/MiniCPM5-15B-A2.5B-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF)

### 2. `Qwen4-35B-A3B` (`57B` incl. 20B Engram)
- **Architecture:** `40` layers (`30` DeltaNet + `10` Native QSA attention), `256` experts, `top-8` active (`~3.04 GiB/tok` active).
- **Optimal Profile:** `build-mnemo-clang` (`KMP_BLOCKTIME=1 -t 5`) + `FR-Spec 65k` MTP (`820 MiB` draft, `72 MiB` head, `n_max=1`, `prefetch=off`).
- **Auto E5 (`V2a`):** `-617.5 MiB` dense savings with **`PPL -0.89%`** (keeps `hc_*` at `Q8_0`).
- **Why DDR4-3200 caps near `11–13 tok/s`:** Even in Full-RAM (`24.5 GiB`), reading `~3.04 GiB/tok` across `~40 GB/s` DDR4-3200 physically caps at `12.5–13.3 tok/s`. `v6.1` achieves **`9.5–10.0 tok/s` on Q4** (and **`10.5–11.0 tok/s` on optional `E6 Q3_K`**) inside **`7.8 GiB` RAM** — up to `92%` of the DDR4 Full-RAM ceiling!
- **Long Context (`mneme-kv v2.1 Native QSA K8V4 + MTP`):** `9.0 tok/s` @ `4K`, **`7.1–8.0 tok/s` @ `16K`** (`100%` 4-family RULER, `0` drops), **`7.7 tok/s` @ `32K`**.
- **Source:** [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)

### 3. `LFM2.5-24B-A2B` (Liquid AI)
- **Architecture:** `40` layers, `32` experts, `top-4` active (`~1.65 GiB/tok` active). Because `k_train = 4`, `mnemonic` automatically locks `Balanced` / `Turbo` so it runs **100% SHA-256 lossless**.
- **Optimal Profile:** `build-mnemo-clang` (`KMP_BLOCKTIME=1 -t 5`) + locally compressed `DSpark-Q4_K_M` (`190 MiB`) + `batch_decode Naive1L` (`90.2%` hit+pf).
- **Measured DDR4-3200:** `21.6 tok/s` (Full-RAM), `14.7 tok/s` (`8.9 GiB` WS), `11.9 tok/s` (`6.9 GiB` WS), `8.7 tok/s` (`4.9 GiB` WS).
- **Source:** [LiquidAI/LFM2.5-24B-A2B-GGUF](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF)

---

## Advanced / Ultra-Large MoE (`80B+` & Small-GPU Hybrid)

- **`Qwen3-Next-80B-A3B-Instruct-Q4_K_M` (`45.09 GiB` GGUF, `96.7%` routed, `48L × 512` experts):**
  - Pure-CPU in `6.5 GiB` busy 16 GB PC limiter: **`5.6–5.9 tok/s`** (`5.8–6.1 GiB` WS, `TTFT 8.0–9.9 s`, `16×` less Standby) vs Stock `mmap` `3.0–3.1 tok/s` (`TTFT 25–37 s`).
  - Small-GPU Hybrid (`1.80 GiB` VRAM, 0 experts in VRAM + `9.2 GiB` RAM + NVMe): **`9.1–10.9 tok/s`**, 100% bit-exact (`4×–6×` faster TTFT vs GPU+CPU `mmap`).
