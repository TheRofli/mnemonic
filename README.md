<p align="center">
  <img src="assets/hero-banner.svg" alt="mnemonic v6.1 — Run 15B–80B+ MoE Models Straight from NVMe SSD on Pure CPU" width="100%" />
</p>

<h3 align="center">Run big MoE AI models on a regular 16 GB Windows PC.</h3>
<p align="center">Pure CPU + NVMe SSD · No GPU needed · Zero UI freezes while your browser and IDE stay open.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> · <a href="#benchmarks">Benchmarks</a> · <a href="#tools">Tools</a> · <a href="#docs">Docs</a>
</p>

<p align="center">
  <a href="https://github.com/TheRofli/mnemonic/releases/latest"><img src="https://img.shields.io/badge/DOWNLOAD-v6.1.0-2EE6C5?style=for-the-badge&labelColor=111015" alt="Download mnemonic v6.1.0" /></a>
  <img src="https://img.shields.io/badge/BIT--EXACT-100%2B%20SHA--256-18D860?style=for-the-badge&labelColor=111015" alt="100+ SHA-256 Bit-Exact" />
  <img src="https://img.shields.io/badge/16K--32K%20RULER-100%25%20(18%2F18)-FFB800?style=for-the-badge&labelColor=111015" alt="100% RULER 18/18" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-MIT-18D860?style=for-the-badge&labelColor=111015" alt="MIT License" /></a>
</p>

---

**Free, open source, and 100% local.** Standard `llama.cpp` and `mmap` wrappers freeze Windows (`110K–215K` page faults/s, `8–9 GiB` Standby bloat) when a `15B–80B` model spills to SSD. **`mnemonic v6.1`** bypasses the Windows page cache with **Win32 IOCP Direct I/O**, **Cache-Aware Q4 Runtime Turbo**, and integrated **[`mneme-kv v2.1`](https://github.com/TheRofli/mneme-kv)** (`4K–256K` sparse KV on NVMe).

<p align="center">
  <img src="assets/pipeline.svg" alt="Standard Q4 GGUF -> Win32 Direct I/O IOCP -> Cache-Aware RAM Pool -> Pure-CPU + mneme-kv v2.1" width="100%" />
</p>

---

## Models

Click any model below to see its **measured DDR4-3200** speeds alongside a separate **DDR5-5600+ estimate** *(projected — live DDR5 tests pending)*.  
`Lossless`, `Balanced`, and `Turbo` all run on the **exact same `Q4` file** — no re-quantization required.

<details>
<summary><img src="assets/models/minicpm.svg" width="22" alt="" align="middle"> &nbsp;<b>MiniCPM5-15B-A2.5B</b> · <i>Best for 16 GB PCs · 4–8 GiB RAM · up to 25.7 tok/s · 100% 32K RULER</i></summary>

<br>

**Measured — DDR4-3200** *(AMD Ryzen 7 5800XT, Pure CPU `-t 4`, `0` UI drops `>16.6 ms`, Q4 `E5 C2`)*

| RAM Allocation | `64–128` ctx<br>*(Lossless / Balanced / Turbo Q4)* | `4K` ctx<br>*(Stock KV → `v2.1 K8V4`)* | `16K` ctx<br>*(`mneme-kv v2.1 K8V4`)* | `32K` ctx<br>*(`mneme-kv v2.1 K8V4`)* |
|---|---:|---:|---:|---:|
| **`4.0 GiB` SSD** *(busy 16 GB PC)* | `11.6` / `14.4` / **`15.9 tok/s`** | `8.9 → 10.1 tok/s` | — | — |
| **`5.5 GiB` SSD** *(standard 16 GB PC)* | `11.6` / `17.0` / **`18.2 tok/s`** *(20.1 top-12)* | `9.9` → **`14.1 tok/s`** | **`8.7 tok/s`** *(`1.53×` Stock FR)* | **`7.5 tok/s`** *(`2.42×` Stock FR)* |
| **`8.0 GiB` Full-RAM** | `20.1` / `22.2` / **`25.7 tok/s`** | `11.9` → **`16.9 tok/s`** (`+42%`) | **`12.2–16.1 tok/s`** (`100%` RULER) | **`9.5–11.9 tok/s`** (`100%` RULER) |

**Estimated — DDR5-5600+** *(Projected from DDR4 bandwidth ratio — live DDR5 hardware tests not yet run)*

| RAM Allocation | Est. `64–128` ctx<br>*(Lossless / Balanced / Turbo Q4)* | Est. `4K` ctx<br>*(`v2.1 K8V4`)* | Est. `16K` ctx<br>*(`v2.1 K8V4`)* | Est. `32K` ctx<br>*(`v2.1 K8V4`)* |
|---|---:|---:|---:|---:|
| **`4.0 GiB` SSD** | `~21` / `~25` / **`~28 tok/s`** | `~16–18 tok/s` | — | — |
| **`5.5 GiB` SSD** | `~21` / `~30` / **`~32–36 tok/s`** | **`~24–26 tok/s`** | `~15–16 tok/s` | `~12–14 tok/s` |
| **`8.0 GiB` Full-RAM** | `~35` / `~39` / **`~45–46 tok/s`** | **`~29–31 tok/s`** | `~21–28 tok/s` | `~16–20 tok/s` |

<sub>Download directly inside the app or from [openbmb/MiniCPM5-15B-A2.5B-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF) · Auto E5 (`C2`) saves `536 MiB` (`ΔPPL +0.40%`).</sub>

</details>

<details>
<summary><img src="assets/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B (57B)</b> · <i>Flagship MoE + 20B Engram + MTP · 7.8 GiB RAM · up to 10.0 tok/s Q4</i></summary>

<br>

**Measured — DDR4-3200** *(AMD Ryzen 7 5800XT, Pure CPU `-t 5`, `FR-Spec 65k` MTP, `0` UI drops `>16.6 ms`)*

| RAM Allocation & File | `64–128` ctx<br>*(Lossless / Balanced / Turbo Q4)* | `4K` ctx<br>*(Lossless / Turbo)* | `16K` ctx<br>*(Native QSA + `v2.1`)* | `32K` ctx<br>*(Native QSA + `v2.1`)* |
|---|---:|---:|---:|---:|
| **`7.8 GiB` SSD · Q4 (`V2a`)** | `8.0` / `9.0` / **`9.5–10.0 tok/s`** *(`Turbo-A`: `+0.96%` PPL)* | `8.1` / **`9.0 tok/s`** | **`7.1–8.0 tok/s`** (`100%` RULER) | **`7.7 tok/s`** *(`+28%` vs Stock)* |
| **`7.8 GiB` SSD · `Q3_K` (`E6` optional quant)** | `9.8–10.4` / **`10.5–11.0 tok/s`** *(92% of DDR4 ceiling)* | — | — | — |
| **`24.5 GiB` Full-RAM · Q4 (`V2a`)** | `12.5` / **`13.1–13.3 tok/s`** *(DDR4 bandwidth ceiling)* | — | — | — |

**Estimated — DDR5-5600+** *(Projected from DDR4 bandwidth ratio — live DDR5 hardware tests not yet run)*

| RAM Allocation & File | Est. `64–128` ctx<br>*(Lossless / Balanced / Turbo)* | Est. `4K` ctx | Est. `16K` ctx<br>*(QSA + `v2.1`)* | Est. `32K` ctx<br>*(QSA + `v2.1`)* |
|---|---:|---:|---:|---:|
| **`7.8 GiB` SSD · Q4 (`V2a`)** | `~14` / `~16` / **`~17–19 tok/s`** | `~14–16 tok/s` | `~12–14 tok/s` | `~13–14 tok/s` |
| **`7.8 GiB` SSD · `Q3_K` (`E6` optional quant)** | `~17–18` / **`~19–21 tok/s`** | — | — | — |
| **`24.5 GiB` Full-RAM · Q4 (`V2a`)** | `~22` / **`~23–25 tok/s`** | — | — | — |

<sub>Download inside the app or from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · Auto E5 (`V2a`) saves `617 MiB` with `PPL -0.89%`.</sub>

</details>

<details>
<summary><img src="assets/models/liquid.svg" width="22" alt="" align="middle"> &nbsp;<b>LFM2.5-24B-A2B</b> · <i>100% Bit-Exact Lossless + DSpark-Q4 · 5–9 GiB RAM · up to 21.6 tok/s</i></summary>

<br>

**Measured — DDR4-3200** *(AMD Ryzen 7 5800XT, Pure CPU `-t 5`, `DSpark-Q4` `190 MiB`, `0` UI drops, `100%` SHA-256 lossless)*

| RAM Allocation | Mode | Decode Speed | Cache Hit+PF | Notes |
|---|---|---:|---:|---|
| **`4.9 GiB` SSD** (`4000M` pool) | `Lossless` (locked, `k=4`) | **`8.7 tok/s`** | `85%+` | Strict 16 GB multitasking tier |
| **`6.9 GiB` SSD** (`6000M` pool) | `Lossless` (locked, `k=4`) | **`11.9 tok/s`** | `88%+` | `3.2×` faster TTFT than Stock `mmap` |
| **`8.9 GiB` SSD** (`8000M` pool) | `Lossless` (locked, `k=4`) | **`14.7 tok/s`** | **`90.2%`** | `batch_decode Naive1L` |
| **`14.0 GiB` Full-RAM** | `Lossless` (locked, `k=4`) | **`21.6 tok/s`** | `100%` | `21.0 tok/s` at `-t 5` |

**Estimated — DDR5-5600+** *(Projected from DDR4 bandwidth ratio — live DDR5 hardware tests not yet run)*

| RAM Allocation | Mode | Est. Decode Speed | Notes |
|---|---|---:|---|
| **`6.9 GiB` SSD** | `Lossless` | **`~19–22 tok/s`** | Bandwidth-scaled estimate |
| **`8.9 GiB` SSD** | `Lossless` | **`~24–27 tok/s`** | Pending DDR5-5600/6000 run |
| **`14.0 GiB` Full-RAM** | `Lossless` | **`~37–40 tok/s`** | Pending DDR5-5600/6000 run |

<sub>Download inside the app or from [LiquidAI/LFM2.5-24B-A2B-GGUF](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF) · Auto-quantizes DSpark `F16` (`618 MiB`) → `Q4_K_M` (`190 MiB`).</sub>

</details>

Need `80B` (`Qwen3-Next-80B-A3B`) or small-GPU hybrid specs? See **[Models Guide](docs/MODELS.md)**.

---

## Install

### Desktop App (Windows x64)

**[Download `mnemonic v6.1.0` for Windows →](https://github.com/TheRofli/mnemonic/releases/latest)**

Install with 1 click (no admin UAC required, custom install path, clean uninstaller) — **zero Python, zero terminal, zero Electron RAM bloat**:
- **First-Run Hardware Scan:** Detects CPU, cores, free RAM, DDR4/DDR5 clock, and NVMe free space.
- **3 Runtime Modes on the Same Q4 Model:** Switch live between **`LOSSLESS`**, **`BALANCED`**, and **`TURBO`** (`Cache-Aware Q4` + `mneme-kv v2.1 K8V4`).
- **RAM ↔ Speed Slider + Built-in Chat + 1-Click `BENCH` + Local OpenAI API (`:11435`)** + auto `>= 16K` `mneme-kv v2.1`.

<sub>Files: `mnemonic-setup-v6.1.0.exe` (GUI Installer) · `mnemonic-win64-v6.1.0.zip` (Portable) · `SHA256SUMS.txt`</sub>

### Terminal CLI (`mnemo.cmd`)

<details>
<summary><b>CLI commands (zero external Python dependencies)</b></summary>

```powershell
.\mnemo.cmd inspect path\to\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf --ram 5.5G
.\mnemo.cmd run     path\to\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf --ram 5.5G --mode turbo
.\mnemo.cmd serve   path\to\qwen4_e5-00001-of-00002.gguf       --ram 8G   --mode turbo --port 11435
.\mnemo.cmd bench   path\to\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf  --ram 5.5G --out bench.json
```

</details>

[Build C++ engine from source](engine/README.md) · [Package desktop installer](CONTRIBUTING.md#2-windows-desktop-app-net-9--webview2)

---

## Benchmarks

<p align="center">
  <img src="assets/benchmark-comparison.svg" alt="mnemonic v6.1 vs Stock llama.cpp and Swap-MoE Benchmarks" width="100%" />
</p>

- **Up to `3.78×` faster than `Swap-MoE`** and **`5.7×` faster prefill** under identical `LLVM 23.1.7 clang-cl` builds on 16 GB PC RAM limiters (`ZeroCommitRAMLimiter`), with **`8.6×` less Standby RAM**, **`144×` fewer hard page faults/s**, and **`0` Windows UI drops** (vs `338 ms` stock `mmap` freeze on `MiniCPM5`).
- **`75×` lower KLD than `Swap-MoE --expert-fixation`** (`PPL 5.78` / `+1.14%` vs `PPL 95.74` / `+1,566%`), and **`+0.96%` ΔPPL** on `Qwen4` Cache-Aware `Turbo-A` (`9.4–9.5 tok/s` on Q4!).
- **`18/18` (`100.0%`) real `16K–32K` RULER** (`S-NIAH`, `MK-NIAH`, `VT-4hop`, `CWE-top5`) across `MiniCPM5` & `Qwen4` via integrated **`mneme-kv v2.1`**.

**[Read the complete benchmark archive & raw JSON logs →](docs/BENCHMARKS.md)**

---

## Tools

Connect any local AI client or coding agent to **`http://127.0.0.1:11435/v1`** (OpenAI-compatible `/v1/chat/completions` & `/v1/models`):  
**VS Code (Continue / Cline / Roo Code) · OpenCode · Open WebUI · Cursor · Python `openai` SDK** — 100% offline, zero telemetry.

---

## Docs

[Full Benchmarks](docs/BENCHMARKS.md) · [Models Guide](docs/MODELS.md) · [How It Works](docs/HOW_IT_WORKS.md) · [C++ Engine Source](engine/README.md) · [`TheRofli/mneme-kv` (Companion KV Engine)](https://github.com/TheRofli/mneme-kv) · [Contribute](CONTRIBUTING.md)

[MIT License](LICENSE) · [Third-Party Notices (`llama.cpp` / `ggml`)](THIRD_PARTY_NOTICES.md)
