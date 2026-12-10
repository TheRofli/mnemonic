"""mneme-kv docs for mnemonic v6.8.8: the KV cache in three tiers (VRAM for the last layers, mneme-kv for the rest)."""
from pathlib import Path
K = Path(r"D:\Research\mneme-kv")

def load(p):
    raw = p.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    t = (raw[3:] if bom else raw).decode("utf-8")
    crlf = "\r\n" in t
    return t.replace("\r\n", "\n"), bom, crlf

def save(p, t, bom, crlf):
    if crlf: t = t.replace("\n", "\r\n")
    p.write_bytes((b"\xef\xbb\xbf" if bom else b"") + t.encode("utf-8"))

TABLE = ("| Model, 128K context | CPU only | GPU Assist `GENERATE` | GPU Assist `MAX` |\n"
         "| --- | ---: | ---: | ---: |\n"
         "| MiniCPM5-15B-A2.5B | 23.3 tok/s | **29.8 tok/s** *(1.0 GB VRAM)* | **32.1 tok/s** *(1.6 GB VRAM, KV of 7 of 28 layers in VRAM)* |\n"
         "| Qwen4-35B-A3B *(own MTP)* | 14.7 tok/s | **16.4 tok/s** *(1.3 GB VRAM)* | **24.9 tok/s** *(2.2 GB VRAM)* |\n")

# README "With a GPU"
p = K / "README.md"; t, bom, crlf = load(p)
a = t.index("## With a GPU\n"); b = t.index("## Models\n", a)
t = t[:a] + (
    "## With a GPU\n\n"
    "`mneme-kv` runs on the CPU, also next to a GPU. In the optional GPU Assist of\n"
    "[`mnemonic`](https://github.com/TheRofli/mnemonic) (2 GB of VRAM at most, 2.5 GB for Qwen4's `MAX`), the model's\n"
    "dense weights go to the GPU, and the KV cache is split into three tiers. The last layers keep theirs in VRAM\n"
    "(`llama.cpp` cache, `q8_0`, attention on the GPU) as far as the preset allows. `mneme-kv` serves the other layers from\n"
    "RAM and NVMe (`-nkvo`, `LLAMA_KV_GPU_LAYERS=N`, `LLAMA_MNEME_KV_SPLIT=1`); its state save / load covers both. VRAM\n"
    "grows with the context only for those last layers. MiniCPM5 at 32K: 34.1 tok/s with the KV cache of 14 of 28 layers\n"
    "in VRAM, against 29.5 with all of it in RAM. Generation at a 128K context (`Balanced`, 20% RAM / 80% NVMe, 2.4K-token\n"
    "prompts, RTX 4070 SUPER + Ryzen 7 5800XT):\n\n" + TABLE + "\n") + t[b:]
save(p, t, bom, crlf); print("README")

# UPDATES
p = K / "UPDATES.md"; t, bom, crlf = load(p)
a = t.index("## Next to GPU Assist in mnemonic v6.8.5")
t = t[:a] + (
    "## The KV cache in three tiers in mnemonic v6.8.8\n\n"
    "*2026-12-11 · `llama.cpp` integration; no change to the library*\n\n"
    "- `mneme-kv` no longer needs every layer's KV cache. With `LLAMA_MNEME_KV_SPLIT=1` it serves the layers whose KV cache\n"
    "  is in RAM, and the other layers keep a `llama.cpp` cache on their device. With `-nkvo`,\n"
    "  `LLAMA_KV_GPU_LAYERS=N` keeps the KV cache of the last N layers in VRAM. Before, `mneme-kv` turned itself off as\n"
    "  soon as one layer's KV cache was offloaded. Slot save / restore writes the `mneme-kv` state and the standard layers'\n"
    "  cells.\n"
    "- In `mnemonic`'s GPU Assist the preset's leftover VRAM now holds the KV cache of the last layers. MiniCPM5,\n"
    "  tok/s by the number of 28 layers with their KV in VRAM:\n\n"
    "| Layers with their KV in VRAM | 0 | 9 | 18 | 27 |\n"
    "| --- | ---: | ---: | ---: | ---: |\n"
    "| 32K context | 29.7 *(1.05 GB)* | 32.6 *(1.24 GB)* | 35.0 *(1.30 GB)* | 36.9 *(1.59 GB)* |\n\n"
    "  At 128K: 29.4 → 32.1 tok/s with 9 layers (1.8 GB). Measured in `mnemonic v6.8.8`, 128K context:\n\n" + TABLE + "\n") + t[a:]
save(p, t, bom, crlf); print("UPDATES")

# docs/BENCHMARKS
p = K / "docs" / "BENCHMARKS.md"; t, bom, crlf = load(p)
a = t.index("## With GPU Assist in `mnemonic v6.8.6` (128K)"); b = t.index("\n---\n", a)
t = t[:a] + (
    "## With GPU Assist in `mnemonic v6.8.8` (128K)\n\n"
    "`mneme-kv` on the CPU, the model's dense weights on an `RTX 4070 SUPER` (Vulkan, 2 GB at most, 2.5 GB for Qwen4's\n"
    "`MAX`), the KV cache of the last layers in VRAM where the preset has room, `Balanced`, 20% RAM / 80% NVMe, four\n"
    "2.1K-2.8K-token prompts, 160 new tokens, mean of runs 2-4. Every preset and context:\n"
    "[`mnemonic` Benchmarks, section 10](https://github.com/TheRofli/mnemonic/blob/main/docs/BENCHMARKS.md#10-gpu-assist-v688-qwen4s-own-mtp-25-gb-max-for-qwen4-three-tier-kv).\n\n"
    + TABLE +
    "\nv6.8.6, all of the KV cache in RAM: MiniCPM5 29.2 / 29.2, Qwen4 14.5 / 18.2 tok/s (CPU 12.4, no MTP).\n") + t[b:]
save(p, t, bom, crlf); print("BENCHMARKS")
