"""LFM2.5 out of the model docs (the history in UPDATES / BENCHMARKS stays as it was)."""
import re
from pathlib import Path
R = Path(r"D:\Research\moe-ssd-cpu")

def edit(p, fn):
    raw = p.read_bytes()
    t = raw.decode("utf-8")
    crlf = "\r\n" in t
    t = t.replace("\r\n", "\n")
    t2 = fn(t)
    assert t2 != t, p
    if crlf: t2 = t2.replace("\n", "\r\n")
    p.write_bytes(t2.encode("utf-8"))
    print("edited", p)

edit(R / "CONTRIBUTING.md", lambda t: t.replace("such as `LFM2.5-24B-A2B` and `Qwen4-35B-A3B`", "such as `Qwen4-35B-A3B`"))
edit(R / "engine/README.md", lambda t: t.replace("(`Qwen4-35B-A3B`, `LFM2.5-24B-A2B`)", "(`Qwen4-35B-A3B`)"))

def models(t):
    lines = t.split("\n")
    lines = [l for l in lines if "**LFM2.5-24B-A2B**" not in l]          # the row of the RAM table
    t = "\n".join(lines)
    i = t.index("### 4. `LFM2.5-24B-A2B` (Liquid AI)")
    j = t.index("---", i)
    t = t[:i] + t[j:]
    t = t.replace("ships with **4 curated, end-to-end verified MoE models**", "ships with **3 curated, end-to-end verified MoE models**")
    t = t.replace("# Models Guide (`mnemonic v6.3-v6.8`)", "# Models Guide (`mnemonic v6.3-v6.9`)")
    assert "LFM2.5" not in t, [l for l in t.split("\n") if "LFM2.5" in l]
    return t
edit(R / "docs/MODELS.md", models)
