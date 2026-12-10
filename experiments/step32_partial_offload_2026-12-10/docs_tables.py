"""Markdown tables for the v6.8.6 docs, straight from srv_matrix.jsonl + plans_matrix.json (no hand copying)."""
import json
from pathlib import Path
D = Path(__file__).parent
plans = {p["name"]: p for p in json.load(open(D / "plans_matrix.json", encoding="utf-8-sig"))["plans"]}
rows = {}
for line in open(D / "srv_matrix.jsonl", encoding="utf-8"):
    r = json.loads(line)
    rows[r["arm"]] = r
def pp(r):
    v = [x["prompt_tps"] for x in r["runs"][1:]]
    return sum(v) / len(v)
def gb(mib):
    return f"{mib / 1024:.1f} GB"
MODELS = [("M", "MiniCPM5-15B-A2.5B"), ("Q", "Qwen4-35B-A3B")]
CTX = [8, 32, 128]

def layout(name):
    d = plans[name]["desc"]
    if d == "cpu": return "CPU only"
    parts = d.split()
    layers, kv = int(parts[parts.index("layers") + 1]), parts[parts.index("kvOnGpu") + 1].lower() == "true"
    n = 28 if name.startswith("M") else 41
    w = "all dense weights" if layers == 0 else f"head + last {layers} of {n} layers"
    return f"{w}, KV cache in {'VRAM' if kv else 'RAM'}"

def arm(tag, c, p):
    name = f"{tag}{c}_{p}"
    if name not in rows and p == "gen" and f"{tag}{c}_max" in rows and plans[name]["args"] == plans[f"{tag}{c}_max"]["args"]:
        return f"{tag}{c}_max"   # same plan as MAX (MiniCPM5 at 128K): measured once
    return name

print("README table\n")
print("| Model | Context | CPU only | GENERATE | MAX |")
print("| --- | ---: | ---: | ---: | ---: |")
for tag, model in MODELS:
    for c in CTX:
        cells = []
        for p in ("cpu", "gen", "max"):
            r = rows.get(arm(tag, c, p))
            if r is None: cells.append("-"); continue
            t = f"{r['gen_tps_mean_r2_r4']:.1f}"
            cells.append(t if p == "cpu" else f"**{t}** *({gb(r['vram_mib'])})*")
        print(f"| {model} | {c}K | " + " | ".join(cells) + " |")

print("\nmneme-kv table (128K)\n")
print("| Model, 128K context | CPU only | GPU Assist `GENERATE` | GPU Assist `MAX` |")
print("| --- | ---: | ---: | ---: |")
for tag, model in MODELS:
    cells = []
    for p in ("cpu", "gen", "max"):
        r = rows.get(arm(tag, 128, p))
        if r is None: cells.append("-"); continue
        t = f"{r['gen_tps_mean_r2_r4']:.1f} tok/s"
        cells.append(t if p == "cpu" else f"**{t}** *({gb(r['vram_mib'])} VRAM)*")
    print(f"| {model} | " + " | ".join(cells) + " |")

print("\nBENCHMARKS table\n")
print("| Model | Context | Preset | Layout | VRAM est. / measured | Generation tok/s | Prompt tok/s |")
print("| --- | ---: | --- | --- | ---: | ---: | ---: |")
for tag, model in MODELS:
    for c in CTX:
        for p, label in (("cpu", "off"), ("gen", "GENERATE"), ("max", "MAX")):
            a = arm(tag, c, p)
            r = rows.get(a)
            if r is None: continue
            name = f"{tag}{c}_{p}"
            est = plans[name]["est_vram"]
            vram = "-" if p == "cpu" else f"{est} / {r['vram_mib']} MiB"
            same = " *(same plan as MAX)*" if a != name else ""
            print(f"| {model} | {c}K | {label}{same} | {layout(name)} | {vram} | {r['gen_tps_mean_r2_r4']:.1f} | {pp(r):.0f} |")
