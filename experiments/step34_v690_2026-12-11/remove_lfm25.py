"""v6.9: LFM2.5-24B leaves the curated list (catalog, preview, probe, downloader, tests, model docs). The engine and the
planner keep lfm2moe support, so a user's own LFM2.5 file still runs."""
import re
from pathlib import Path
R = Path(r"D:\Research\moe-ssd-cpu")

def edit(rel, fn):
    p = R / rel
    raw = p.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    t = (raw[3:] if bom else raw).decode("utf-8")
    crlf = "\r\n" in t
    t = t.replace("\r\n", "\n")
    t2 = fn(t)
    assert t2 != t, rel
    if crlf: t2 = t2.replace("\n", "\r\n")
    p.write_bytes((b"\xef\xbb\xbf" if bom else b"") + t2.encode("utf-8"))
    print("edited", rel)

def cut(t, start, end, keep_end=True):
    i = t.index(start); j = t.index(end, i)
    assert t.count(start) == 1, start[:60]
    return t[:i] + (t[j:] if keep_end else t[j + len(end):])

def catalog(t):
    t = cut(t, "        new CatalogModelSpec(\n            Id: \"lfm25\",", "        new CatalogModelSpec(\n            Id: \"flint11\",")
    t = cut(t, "            \"lfm25\" => (\n", "            \"flint11\" => (\n")
    t = cut(t, "            else if (spec.Id == \"lfm25\")\n", "            else if (spec.Id == \"flint11\")\n")
    return t
edit("app/Core/ModelCatalog.cs", catalog)

def downloader(t):
    for line in ['            "lfm25" => new[] { "LFM2.5-24B-A2B-Q4_K_E5.gguf", "LFM2.5-24B-A2B-Q4_K_M.gguf" },\n',
                 '            "lfm25" => "LFM2.5-24B-A2B-Q3_K_exps.gguf",\n']:
        assert t.count(line) == 1, line
        t = t.replace(line, "")
    return cut(t, "        else if (spec.Id == \"lfm25\")\n", "        else if (spec.Id == \"qwen4\")\n")
edit("app/Core/ModelDownloader.cs", downloader)

def planning_tests(t):
    line = [l for l in t.split("\n") if 'm.Id == "lfm25"' in l]
    assert len(line) == 1
    return t.replace(line[0] + "\n",
                     '        Assert.DoesNotContain(list, m => m.Id == "lfm25");   // left the curated list in v6.9\n')
edit("app/Tests/ModelPlanningTests.cs", planning_tests)

def v56(t):
    old = 'foreach (string modelId in new[] { "minicpm5", "lfm25", "flint11", "qwen4" })'
    assert t.count(old) == 1
    return t.replace(old, 'foreach (string modelId in new[] { "minicpm5", "flint11", "qwen4" })')
edit("app/Tests/V56FeaturesTests.cs", v56)

def pkg(t):
    old = "pick one of the 4 curated MoE models (MiniCPM5-15B, LFM2.5-24B, Flint v1.1 40B, or Qwen4 57B)"
    assert t.count(old) == 1
    return t.replace(old, "pick one of the 3 curated MoE models (MiniCPM5-15B, Flint v1.1 40B or Qwen4 57B)")
edit("app/Scripts/package_portable.ps1", pkg)

def tmpl(t):
    return t.replace(" / `LFM2.5-24B-A2B`", "")
edit(".github/ISSUE_TEMPLATE/hardware_benchmark.md", tmpl)
