---
name: Bug Report
about: Report a crash, incorrect output, UI glitch, or Windows Direct I/O issue in mnemonic
title: "[Bug]: "
labels: bug
---

### Summary
A clear, concise description of the bug.

### Environment
- **`mnemonic` Version:** *(e.g. `v9.4.5`, shown in Settings)*
- **Windows Version:** *(e.g. Windows 11 24H2 x64)*
- **CPU:** *(e.g. AMD Ryzen 5 5600, 6C/12T)*
- **RAM:** *(e.g. 16 GB Dual-Channel DDR4-3200)*
- **NVMe SSD & Drive Letter:** *(e.g. Samsung 970 EVO Plus 1TB on `D:`)*

### Model & Settings
- **Model File & Quant:** *(e.g. `MiniCPM5-15B-A2.5B-Q4_K_exps.gguf`)*
- **RAM Slider / `--moe-ssd-mb`:** *(e.g. `5.5 GiB` / `4600 MiB`)*
- **Plan:** *(Safe / OVERLOAD, and the RAM, SSD or VRAM slider if you moved it)*
- **Context Length & KV Cache Tier:** *(e.g. `16K`, `20% RAM / 80% NVMe`)*
- **Zero-Lag CPU Lock:** *(ON / OFF, thread count)*

### Steps to Reproduce
1. ...
2. ...
3. ...

### Expected vs. Actual Behavior
- **Expected:**
- **Actual:**

### Logs / Diagnostics
Paste relevant `llama-server` / `mnemo` stderr output, UI jitter readout, or screenshots (please scrub any personal paths or sensitive prompt content).

```text
Paste logs here
```
