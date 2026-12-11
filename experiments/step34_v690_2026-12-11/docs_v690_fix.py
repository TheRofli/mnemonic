"""Be exact about which earlier numbers used short prompts: the v6.8.x GPU Assist table (2.4K-token prompts in 8K-128K
context windows); the older per-model tables came from several versions and setups."""
from pathlib import Path
R = Path(r"D:\Research\moe-ssd-cpu")
for rel, a, b in [
    ("UPDATES.md", "(before, long-context columns used short prompts)",
     "(the GPU Assist table of v6.8.x used 2.4K-token prompts in 32K and 128K context windows)"),
    ("docs/BENCHMARKS.md", "- Filled contexts are much slower than short prompts with a long context window, which the earlier README columns\n  measured.",
     "- Filled contexts are much slower than short prompts in a long context window, which the v6.8.x GPU Assist table\n  measured (section 10)."),
]:
    p = R / rel
    raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
    t = (raw[3:] if bom else raw).decode("utf-8"); crlf = "\r\n" in t
    t = t.replace("\r\n", "\n")
    assert t.count(a) == 1, (rel, a)
    t = t.replace(a, b)
    if crlf: t = t.replace("\n", "\r\n")
    p.write_bytes((b"\xef\xbb\xbf" if bom else b"") + t.encode("utf-8"))
    print("ok", rel)
