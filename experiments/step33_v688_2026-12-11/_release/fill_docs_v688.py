"""v6.8.8 docs: README GPU Assist section, HOW_IT_WORKS section 3, BENCHMARKS section 10, MODELS notes, UPDATES entry, engine
README, raw JSON under docs/benchmarks. Keeps each file's line endings and BOM."""
import shutil
from pathlib import Path
R = Path(r"D:\Research\moe-ssd-cpu")
S = R / "experiments" / "step33_v688_2026-12-11"
REL = S / "_release"

def load(p):
    raw = p.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    t = (raw[3:] if bom else raw).decode("utf-8")
    crlf = "\r\n" in t
    return t.replace("\r\n", "\n"), bom, crlf

def save(p, t, bom, crlf):
    if crlf: t = t.replace("\n", "\r\n")
    p.write_bytes((b"\xef\xbb\xbf" if bom else b"") + t.encode("utf-8"))

def section(t, start, end):
    a = t.index(start)
    b = t.index(end, a + len(start))
    return a, b

# README: the GPU Assist section up to ## Models
p = R / "README.md"; t, bom, crlf = load(p)
a, b = section(t, "## GPU Assist\n", "## Models\n")
t = t[:a] + (REL / "readme_gpu_v688.md").read_text(encoding="utf-8") + t[b:]
save(p, t, bom, crlf); print("README")

# HOW_IT_WORKS: section 3 up to section 4; links to the old anchor
p = R / "docs" / "HOW_IT_WORKS.md"; t, bom, crlf = load(p)
a = t.index("## 3. GPU Assist (Optional, Never More Than 2 GB of VRAM)")
b = t.index("## 4.", a)
t = t[:a] + (REL / "how_gpu_v688.md").read_text(encoding="utf-8") + "\n" + t[b:]
t = t.replace("#3-gpu-assist-optional-never-more-than-2-gb-of-vram", "#3-gpu-assist-optional-a-slice-of-vram")
t = t.replace("GPU Assist (Optional, Never More Than 2 GB of VRAM)", "GPU Assist (Optional, a Slice of VRAM)")
save(p, t, bom, crlf); print("HOW_IT_WORKS")

# BENCHMARKS: section 10 at the end
p = R / "docs" / "BENCHMARKS.md"; t, bom, crlf = load(p)
assert "## 10. GPU Assist v6.8.8" not in t
t = t.rstrip("\n") + "\n" + (REL / "bench_s10_v688.md").read_text(encoding="utf-8")
save(p, t, bom, crlf); print("BENCHMARKS")

# MODELS: the two GPU Assist notes
p = R / "docs" / "MODELS.md"; t, bom, crlf = load(p)
old_m = ("- **GPU Assist (`v6.8.6`, RTX 4070 SUPER):** its whole dense part fits; `GENERATE` 38.7 tok/s at 8K (CPU 23.7); at 128K "
         "the KV cache stays with `mneme-kv` in RAM: 29.2 vs 23.3 tok/s in 1.0 GB of VRAM.")
new_m = ("- **GPU Assist (`v6.8.8`, RTX 4070 SUPER):** its whole dense part fits; `GENERATE` 39.5 tok/s at 8K (CPU 23.7); at "
         "long contexts the KV cache of the last layers stays in VRAM and `mneme-kv` serves the rest from RAM / NVMe: 34.1 "
         "tok/s at 32K in `GENERATE` (1.3 GB), 32.1 at 128K in `MAX` (1.6 GB), CPU 23.3-23.6.")
old_q = ("- **GPU Assist (`v6.8.6`, RTX 4070 SUPER):** the dense part (`2.4 GiB`) is over the 2 GB ceiling, so `GENERATE` / `MAX` "
         "hold the output head and the dense part of the last layers: `MAX` 19.3 tok/s at 8K (CPU 11.8) and 18.2 at 128K (CPU "
         "12.4), 1.8 GB of VRAM.")
new_q = ("- **GPU Assist (`v6.8.8`, RTX 4070 SUPER):** the dense part (`2.4 GiB`) is over the 2 GB ceiling, so Qwen4's `MAX` may "
         "take 2.5 GB, and `GENERATE` / `MAX` hold the output head and the dense part of the last 11 / 32-36 layers. "
         "Speculative decoding uses the MTP block in the model file itself (no separate draft): `MAX` 27.7 tok/s at 8K and "
         "24.9 at 128K (2.2 GB), CPU with MTP 13.4 / 14.7.")
assert t.count(old_m) == 1 and t.count(old_q) == 1, (t.count(old_m), t.count(old_q))
t = t.replace(old_m, new_m).replace(old_q, new_q)
save(p, t, bom, crlf); print("MODELS")

# UPDATES: the v6.8.8 entry on top; old links to the renamed anchor
p = R / "UPDATES.md"; t, bom, crlf = load(p)
a = t.index("## v6.8.7")
t = t[:a] + (REL / "updates_v688.md").read_text(encoding="utf-8").rstrip("\n") + "\n\n" + t[a:]
t = t.replace("#3-gpu-assist-optional-never-more-than-2-gb-of-vram", "#3-gpu-assist-optional-a-slice-of-vram")
save(p, t, bom, crlf); print("UPDATES")

# engine README
p = R / "engine" / "README.md"; t, bom, crlf = load(p)
anchor = "\nApply order: "
assert t.count(anchor) == 1 and "kv_split_mtp.patch" not in t
line = ("- `kv_split_mtp.patch` - GPU Assist v6.8.8: three-tier KV (`LLAMA_KV_GPU_LAYERS=N` with `-nkvo` keeps the KV cache of "
        "the last N layers in VRAM, `LLAMA_MNEME_KV_SPLIT=1` lets `mneme-kv` serve the other layers while some KV caches are on "
        "the GPU; its state save / load covers both); with the KV cache in RAM the flash-attention path runs attention next to "
        "it (it copied the whole cache view to the GPU), and Qwen4's index pooling stays next to its cache too (`LITE` at "
        "128K: 413 -> 335 MiB, `GENERATE`: 1412 -> 1310 MiB); `LLAMA_MTP_OP_OFFLOAD=0` keeps an MTP context against the target "
        "model from reserving its own expert staging buffers, and Qwen4's MTP graph drops the rows without output before its "
        "MoE (same drafts). Qwen4's built-in MTP: 286 -> 9.5 MiB of compute buffer at 128K; `MAX` 19.4 -> 24.4 tok/s at 8K.\n")
t = t.replace(anchor, "\n" + line + anchor, 1) if False else t
# insert the line after the kv_in_ram.patch bullet
k = t.index("- `kv_in_ram.patch`")
e = t.index("\n", k) + 1
t = t[:e] + line + t[e:]
t = t.replace("`decode_sync.patch`, `kv_in_ram.patch`.", "`decode_sync.patch`, `kv_in_ram.patch`, `kv_split_mtp.patch`.")
assert "`kv_in_ram.patch`, `kv_split_mtp.patch`." in t
save(p, t, bom, crlf); print("engine README")

# raw JSON
B = R / "docs" / "benchmarks"
for src, dst in (("srv_v688_matrix.jsonl", "v688_gpu_assist_matrix.jsonl"), ("srv_v688_mtp_crop.jsonl", "v688_mtp.jsonl"),
                 ("srv_v688_nomtp.jsonl", "v688_mtp_off.jsonl"), ("srv_kvgpu.jsonl", "v688_kv_tiers.jsonl"), ("kld_v688.jsonl", "v688_kld.jsonl")):
    shutil.copy(S / src, B / dst)
# the M8 GENERATE A/B (f16 vs q8_0, both engines) goes with the matrix
with open(B / "v688_gpu_assist_matrix.jsonl", "a", encoding="utf-8") as f:
    f.write((S / "srv_m8_ab.jsonl").read_text(encoding="utf-8"))
print("raw JSON")
