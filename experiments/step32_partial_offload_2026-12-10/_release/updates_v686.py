"""Adds the v6.8.6 section to UPDATES.md (UTF-8, encoding and line endings kept)."""
from pathlib import Path
p = Path(r"D:\Research\moe-ssd-cpu\UPDATES.md")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
text = (raw[3:] if bom else raw).decode("utf-8")
nl = "\r\n" if "\r\n" in text else "\n"
section = """## v6.8.6 \u2014 Qwen4 GENERATE and MAX at long contexts

*2026-12-11*

- **Qwen4 GENERATE and MAX now work at long contexts.** From 16K on they leave the KV cache and attention in RAM, where
  `mneme-kv` keeps serving them, and put the output head and the dense part of the last layers on the GPU: 15 of 41
  layers in GENERATE (1.4 GB) and 27 in MAX (1.8 GB), at any context up to 128K. Measured at a 128K context with
  llama-server started exactly as the app now starts it (Balanced, 20% RAM / 80% NVMe tier, 2.4K-token prompts, 160
  new tokens, RTX 4070 SUPER + Ryzen 7 5800XT):

| Qwen4-35B-A3B, 128K context | VRAM | Generation | Prompt |
| --- | ---: | ---: | ---: |
| GPU Assist off | \u2014 | 11.6 | 72 |
| GENERATE, last 15 of 41 layers | 1.4 GB | **14.7** | 444 |
| MAX, last 27 of 41 layers | 1.8 GB | **18.0** | 466 |

- **Engine fix behind it** (new `engine/kv_in_ram.patch`). With the KV cache in RAM two things slowed Qwen4's GPU layers
  down, so that this layout was slower than the CPU alone (7.0 tok/s):
  - Qwen4's sparse attention keeps an indexer cache next to the KV cache. Every GPU layer made the engine copy the whole
    cache (63 MiB per layer at 128K) to the GPU twice per token. Its operations now run on the CPU, next to the cache;
    only a small query crosses over.
  - The states of its linear-attention layers followed the KV cache into RAM, so each such layer on the GPU handed off
    to the CPU and back on every token. They now stay in VRAM with their layer (a few MiB in total).
- **Correction to v6.8.5.** Its notes said that Qwen4 with the KV cache in VRAM generated only 3.1 tok/s at 32K. That
  run was wrong: other programs held most of the RAM at the time. On an otherwise idle PC the same layout gives 14.7 tok/s
  at 32K, against 11.4 on the CPU. Up to 8K, where Qwen4's CPU path runs without `mneme-kv`, the KV cache stays in VRAM,
  which is faster there: MAX 17.0 tok/s and 650 tok/s prompt (14.3 and 440 with the KV cache in RAM).
- Past 128K the app leaves room for buffers that still grow with the context, so the presets take fewer layers. No
  GPU Assist preset ever takes more than 2 GB of VRAM. MiniCPM5 is unchanged.

"""
marker = "## v6.8.5"
assert marker in text and "## v6.8.6" not in text
text = text.replace(marker, section.replace("\n", nl) + marker, 1)
p.write_bytes((b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8"))
print("UPDATES.md: v6.8.6 section added, bom", bom, "crlf", nl == "\r\n")
