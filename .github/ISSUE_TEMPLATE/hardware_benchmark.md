---
name: Hardware Benchmark Report
about: Submit a verified hardware benchmark from the mnemonic BENCH tab or mnemo.cmd bench
title: "[Bench]: <CPU> / <DDR4|DDR5> / <Model>"
labels: benchmark
---

Thank you for sharing your real-world hardware measurements! Please paste the Markdown output from the `mnemonic` app's **`BENCH`** tab (**Copy Report**) or `.\mnemo.cmd bench`.

### Hardware Profile
- **`mnemonic` Version:** *(e.g. `v9.5.2`)*
- **CPU:** *(e.g. AMD Ryzen 5 7600 / Intel Core i5-13600K)*
- **RAM:** *(e.g. 16 GB Dual-Channel DDR5-6000 CL30)*
- **NVMe SSD:** *(e.g. WD Black SN850X 2TB, PCIe 4.0 x4)*
- **OS:** *(e.g. Windows 11 24H2)*

### Benchmark Configuration
- **Model & Quant:** *(e.g. `Qwen4-35B-A3B` `UD-Q4_K_XL` / mneme-1 `Q4_K`)*
- **RAM Budget / Peak WS:** *(e.g. `5.44 GiB`)*
- **Plan & Threads:** *(e.g. OVERLOAD, `-t 4`, Zero-Lag ON)*
- **Context & `mnemo-kv` Tier:** *(e.g. `4K` Stock / `32K` `20% RAM / 80% NVMe`)*

### Results (`BENCH` Tab / `mnemo.cmd bench` Output)

```markdown
Paste your BENCH tab Markdown report or JSON summary here
```

### Desktop Responsiveness Notes
- **Windows UI Jitter (`p99` / `max` / drops `> 16.6 ms`):**
- **Background apps running during test:** *(e.g. Chrome + VS Code)*
