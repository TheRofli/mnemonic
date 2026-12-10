"""Fills the v6.8.6 docs of mnemonic and mneme-kv from srv_matrix.jsonl / srv_matrix_ceiling.jsonl / plans_matrix.json.
Each file keeps its encoding and line endings; markers <!-- ... --> are replaced once."""
import json, shutil
from pathlib import Path
D = Path(__file__).parent
MN = Path(r"D:\Research\moe-ssd-cpu")
KV = Path(r"D:\Research\mneme-kv")
plans = {p["name"]: p for p in json.load(open(D / "plans_matrix.json", encoding="utf-8-sig"))["plans"]}
rows = {json.loads(l)["arm"]: json.loads(l) for l in open(D / "srv_matrix.jsonl", encoding="utf-8")}
ceil = [json.loads(l) for l in open(D / "srv_matrix_ceiling.jsonl", encoding="utf-8")][-1]
MODELS = [("M", "MiniCPM5-15B-A2.5B", 28), ("Q", "Qwen4-35B-A3B", 41)]
CTX = [8, 32, 128]

def tps(r): return r["gen_tps_mean_r2_r4"]
def pp(r): v = [x["prompt_tps"] for x in r["runs"][1:]]; return sum(v) / len(v)
def gb(mib): return f"{mib / 1024:.1f} GB"
def arm(tag, c, p):
    name = f"{tag}{c}_{p}"
    if name not in rows and p == "gen" and plans[name]["args"] == plans[f"{tag}{c}_max"]["args"]:
        return f"{tag}{c}_max"
    return name
def r(tag, c, p): return rows[arm(tag, c, p)]
def layout(name, n):
    d = plans[name]["desc"]
    if d == "cpu": return "CPU only"
    parts = d.split()
    layers, kv = int(parts[parts.index("layers") + 1]), parts[parts.index("kvOnGpu") + 1].lower() == "true"
    w = "all dense weights" if layers == 0 else f"head + last {layers} of {n} layers"
    return f"{w}, KV cache in {'VRAM' if kv else 'RAM'}"

def readme_table():
    out = ["| Model | Context | CPU only | GENERATE | MAX |", "| --- | ---: | ---: | ---: | ---: |"]
    for tag, model, _ in MODELS:
        for c in CTX:
            cells = [f"{tps(r(tag, c, 'cpu')):.1f}"] + [f"**{tps(r(tag, c, p)):.1f}** *({gb(r(tag, c, p)['vram_mib'])})*" for p in ("gen", "max")]
            out.append(f"| {model} | {c}K | " + " | ".join(cells) + " |")
    return "\n".join(out)

def kv_table():
    out = ["| Model, 128K context | CPU only | GPU Assist `GENERATE` | GPU Assist `MAX` |", "| --- | ---: | ---: | ---: |"]
    for tag, model, _ in MODELS:
        cells = [f"{tps(r(tag, 128, 'cpu')):.1f} tok/s"] + [f"**{tps(r(tag, 128, p)):.1f} tok/s** *({gb(r(tag, 128, p)['vram_mib'])} VRAM)*" for p in ("gen", "max")]
        out.append(f"| {model} | " + " | ".join(cells) + " |")
    return "\n".join(out)

def bench_table():
    out = ["| Model | Context | Preset | Layout | VRAM est. / measured | Generation tok/s | Prompt tok/s |",
           "| --- | ---: | --- | --- | ---: | ---: | ---: |"]
    for tag, model, n in MODELS:
        for c in CTX:
            for p, label in (("cpu", "off"), ("gen", "GENERATE"), ("max", "MAX")):
                name, x = f"{tag}{c}_{p}", r(tag, c, p)
                same = " *(same plan as MAX)*" if arm(tag, c, p) != name else ""
                vram = "-" if p == "cpu" else f"{plans[name]['est_vram']} / {x['vram_mib']} MiB"
                out.append(f"| {model} | {c}K | {label}{same} | {layout(name, n)} | {vram} | {tps(x):.1f} | {pp(x):.0f} |")
    return "\n".join(out)

def ceiling_line():
    q = r("Q", 128, "max")
    return (f"- What the 2 GB ceiling costs: Qwen4 at 128K with the dense weights of all 41 layers on the GPU and the KV cache "
            f"in RAM ({ceil['vram_mib']} MiB, over the ceiling) generates {tps(ceil):.1f} tok/s, against {tps(q):.1f} in `MAX` "
            f"({q['vram_mib']} MiB, the last {plans['Q128_max']['desc'].split()[4]} layers).")

def edit(path, fn):
    raw = path.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = (raw[3:] if bom else raw).decode("utf-8")
    crlf = "\r\n" in text
    t = text.replace("\r\n", "\n")
    t2 = fn(t)
    assert t2 != t, f"no change in {path}"
    if crlf: t2 = t2.replace("\n", "\r\n")
    path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + t2.encode("utf-8"))
    print("edited", path)

def once(t, old, new):
    assert t.count(old) == 1, f"marker {old[:40]!r} found {t.count(old)}x"
    return t.replace(old, new)

# ---- mnemonic
if "<!-- GPU_TABLE -->" in (MN / "README.md").read_text(encoding="utf-8"):
    edit(MN / "README.md", lambda t: once(t, "<!-- GPU_TABLE -->", readme_table()))
sec9 = (D / "docs_section9.md").read_text(encoding="utf-8").replace("\r\n", "\n")
sec9 = once(once(sec9, "<!-- BENCH_TABLE -->", bench_table()), "<!-- CEILING -->", ceiling_line())
def bench(t):
    t = once(t, "# `mnemonic v6.0\u2013v6.4` + `mneme-kv v2.0\u2013v4.1` \u2014 Complete Benchmark & Verification Archive",
             "# `mnemonic v6.0\u2013v6.8` + `mneme-kv v2.0\u2013v4.3` \u2014 Complete Benchmark & Verification Archive")
    t = once(t, "**Pure CPU (`CUDA_VISIBLE_DEVICES=\"\"`, 0% GPU)**", "**Pure CPU (`CUDA_VISIBLE_DEVICES=\"\"`, 0% GPU)** in sections 1-8; section 9 adds GPU Assist (Vulkan)")
    return t.rstrip("\n") + "\n" + sec9
edit(MN / "docs" / "BENCHMARKS.md", bench)
shutil.copyfile(D / "srv_matrix.jsonl", MN / "docs" / "benchmarks" / "v686_gpu_assist_matrix.jsonl")
shutil.copyfile(D / "srv_matrix_ceiling.jsonl", MN / "docs" / "benchmarks" / "v686_gpu_assist_ceiling.jsonl")
m8, m128, q8, q128 = r("M", 8, "gen"), r("M", 128, "max"), r("Q", 8, "max"), r("Q", 128, "max")
def models(t):
    t = once(t, "# Models Guide (`mnemonic v6.3`)", "# Models Guide (`mnemonic v6.3-v6.8`)")
    t = once(t, "- **Source:** [openbmb/MiniCPM5-15B-A2.5B-GGUF]",
             f"- **GPU Assist (`v6.8.6`, RTX 4070 SUPER):** its whole dense part fits; `GENERATE` {tps(m8):.1f} tok/s at 8K "
             f"(CPU {tps(r('M', 8, 'cpu')):.1f}); at 128K the KV cache stays with `mneme-kv` in RAM: {tps(m128):.1f} vs "
             f"{tps(r('M', 128, 'cpu')):.1f} tok/s in {gb(m128['vram_mib'])} of VRAM.\n"
             "- **Source:** [openbmb/MiniCPM5-15B-A2.5B-GGUF]")
    t = once(t, "- **Source:** [unsloth/Qwen4-35B-A3B-GGUF]",
             f"- **GPU Assist (`v6.8.6`, RTX 4070 SUPER):** the dense part (`2.4 GiB`) is over the 2 GB ceiling, so `GENERATE` / "
             f"`MAX` hold the output head and the dense part of the last layers: `MAX` {tps(q8):.1f} tok/s at 8K "
             f"(CPU {tps(r('Q', 8, 'cpu')):.1f}) and {tps(q128):.1f} at 128K (CPU {tps(r('Q', 128, 'cpu')):.1f}), "
             f"{gb(q128['vram_mib'])} of VRAM.\n"
             "- **Source:** [unsloth/Qwen4-35B-A3B-GGUF]")
    return t
edit(MN / "docs" / "MODELS.md", models)
edit(MN / "UPDATES.md", lambda t: once(t,
    "- Past 128K the app leaves room for buffers that still grow with the context",
    "- Measured across 8K, 32K and 128K for both models and every preset: [Benchmarks, section 9]"
    "(docs/BENCHMARKS.md#9-gpu-assist-mnemonic-v67-v686).\n"
    "- Past 128K the app leaves room for buffers that still grow with the context"))

# ---- mneme-kv
edit(KV / "README.md", lambda t: once(t, "<!-- KV_TABLE -->", kv_table()))
upd = ("## Next to GPU Assist in mnemonic v6.8.5\u2013v6.8.6\n\n*2026-12-11 · no change to the library*\n\n"
       "- At long contexts `mnemonic`'s GPU Assist now puts the model's dense weights on the GPU and leaves the KV cache and\n"
       "  attention with `mneme-kv` in RAM and on NVMe (`llama.cpp -nkvo`), so VRAM no longer grows with the context.\n"
       "- Qwen4's QSA indexer cache now stays with its operations on the CPU; before, every GPU layer copied the whole index\n"
       "  (63 MiB per layer at 128K) to the GPU twice per token. Measured in `mnemonic v6.8.6`, 128K context:\n\n"
       + kv_table() + "\n\n")
edit(KV / "UPDATES.md", lambda t: once(t, "## v4.3 \u2014 prompt tiles", upd + "## v4.3 \u2014 prompt tiles"))
kvb = ("## With GPU Assist in `mnemonic v6.8.6` (128K)\n\n"
       "`mneme-kv` on the CPU, the model's dense weights on an `RTX 4070 SUPER` (Vulkan, at most 2 GB), `Balanced`, 20% RAM / "
       "80% NVMe, four 2.1K-2.8K-token prompts, 160 new tokens, mean of runs 2-4. Every preset and context: "
       "[`mnemonic` Benchmarks, section 9](https://github.com/TheRofli/mnemonic/blob/main/docs/BENCHMARKS.md#9-gpu-assist-mnemonic-v67-v686).\n\n"
       + kv_table() + "\n\n---\n\n")
def kvbench(t):
    t = once(t, "Cross-Architecture Validation (`v1.0`\u2013`v4.1`)", "Cross-Architecture Validation (`v1.0`\u2013`v4.3`)")
    return once(t, "## v4.1 \u2014 Per-Head Anchor", kvb + "## v4.1 \u2014 Per-Head Anchor")
edit(KV / "docs" / "BENCHMARKS.md", kvbench)
print("\n" + readme_table() + "\n\n" + kv_table() + "\n\n" + ceiling_line())
