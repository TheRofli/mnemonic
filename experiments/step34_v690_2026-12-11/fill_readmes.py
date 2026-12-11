"""Fill the README templates from models_v690.jsonl ({{arm|field}}), and write the full table for docs/BENCHMARKS.md.
arm = M_ssd@32 (one run) or M_ssd (every depth of that row). Fields: gen (tok/s), pp (prompt tok/s), ws (peak working
set, GiB, max over the row), vram (GiB, max over the row), fill_min (minutes to read the prompt).
usage: python fill_readmes.py [--check]   (--check: only list missing values)"""
import json, re, sys
from pathlib import Path

HERE = Path(__file__).parent
RUNS = {}
for line in open(HERE / "models_v690.jsonl", encoding="utf-8"):
    r = json.loads(line)
    # 12:40-12:56: the Claude desktop app hung (Application Hang 1002 at 12:56:21) and restarted, with its VM service
    # busy; those runs came out 5-20% slower than the same arms repeated at 13:10 on an idle PC. Not used.
    if r["t_start"] < "12:57:00":
        continue
    if r.get("rc") == 0:
        RUNS[r["arm"]] = r          # a later run of the same arm replaces an earlier one

missing = []
def value(arm, field):
    runs = [RUNS[a] for a in RUNS if a == arm or a.startswith(arm + "@")] if "@" not in arm else ([RUNS[arm]] if arm in RUNS else [])
    if not runs:
        missing.append(f"{arm}|{field}"); return "—"
    r = runs[0]
    if field == "gen": return f"{r['gen_tps']:.1f}"
    if field == "pp":
        v = r["prompt_tps"]; return f"{v:,.0f}" if v >= 100 else f"{v:.0f}"
    if field == "ws": return f"{max(x['peak_ws_gib'] for x in runs):.1f}"
    if field == "vram": return f"{max(x['vram_mib'] or 0 for x in runs) / 1024:.1f}"
    if field in ("ws_range", "vram_range"):
        vals = [x["peak_ws_gib"] if field == "ws_range" else (x["vram_mib"] or 0) / 1024 for x in runs]
        lo, hi = f"{min(vals):.1f}", f"{max(vals):.1f}"
        return hi if lo == hi else f"{lo}–{hi}"
    if field == "fill_min": return f"{r['prompt_s'] / 60:.1f}" if r.get("prompt_s") else "—"
    raise KeyError(field)

def fill(tmpl):
    return re.sub(r"\{\{([^|}]+)\|([^}]+)\}\}", lambda m: value(m.group(1).strip(), m.group(2).strip()), tmpl)

out = {
    "README_mnemonic.tmpl.md": Path(r"D:\Research\moe-ssd-cpu\README.md"),
    "README_mnemokv.tmpl.md": Path(r"D:\Research\mneme-kv\README.md"),
}
texts = {k: fill((HERE / k).read_text(encoding="utf-8")) for k in out}

# every run, for docs/BENCHMARKS.md
rows = ["| Run | Plan | Gen tok/s | Prompt tok/s | Prompt tokens | Peak RAM GiB | VRAM MiB | NVMe MiB/token | Turns (gen tok/s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
order = [f"{m}_{k}@{d}" for m in "MQ" for k in ("ssd", "ram", "lite", "prompt", "gen", "max") for d in ("short", "32", "128")]
for a in order:
    if a not in RUNS: continue
    r = RUNS[a]
    turns = " / ".join(f"{t['gen_tps']:.1f}" for t in r["turns"])
    pn = r.get("prompt_n") or (r["turns"][1]["prompt_n"] if len(r["turns"]) > 1 else "")
    rows.append(f"| `{a}` | {r['desc']} | {r['gen_tps']:.2f} | {r['prompt_tps']:.1f} | {pn} | {r['peak_ws_gib']:.2f} | "
                f"{r['vram_mib']} | {r.get('disk_mib_per_tok', '') if not a.endswith('@short') else ''} | {turns} |")
table = "\n".join(rows)

if "--check" in sys.argv:
    print("missing:", sorted(set(missing)) or "none")
    print(table)
    sys.exit(0)
for k, p in out.items():
    p.write_text(texts[k], encoding="utf-8", newline="\n")
    print("wrote", p)
(HERE / "bench_table_v690.md").write_text(table + "\n", encoding="utf-8")
print("missing:", sorted(set(missing)) or "none")
