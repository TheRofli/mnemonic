import json
from pathlib import Path

d = Path(r"D:\Research\moe-ssd-cpu\experiments\step35_longctx_2026-12-11")
base = {}
order = []
for line in (d / "models_v700.jsonl").read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    r = json.loads(line)
    base[r["arm"]] = r
    order.append(r["arm"])

ref = {}
for line in (d / "models_v700_refresh.jsonl").read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    r = json.loads(line)
    ref[r["arm"]] = r

final = [ref.get(a, base[a]) for a in order]
assert len(final) == 42

out_exp = d / "models_v700_final.jsonl"
out_doc = Path(r"D:\Research\moe-ssd-cpu\docs\benchmarks\v700_filled_context.jsonl")
text = "\n".join(json.dumps(r, ensure_ascii=False) for r in final) + "\n"
out_exp.write_text(text, encoding="utf-8")
out_doc.write_text(text, encoding="utf-8")

print(f"Merged {len(final)} arms ({len(ref)} refreshed + {len(final)-len(ref)} from quiet pass)")
md_lines = []
for r in final:
    turns = " / ".join(f"{t['gen_tps']:.1f}" for t in r.get("turns", []))
    pn = r.get("prompt_n") or (r["turns"][1]["prompt_n"] if len(r.get("turns", [])) > 1 else r["turns"][0]["prompt_n"])
    ps = r.get("prompt_s")
    ps_s = f"{ps/60:.1f}m" if ps and ps > 60 else (f"{ps:.1f}s" if ps else "-")
    dm = f"{r['disk_mib_per_tok']:.2f}" if r.get("disk_mib_per_tok") is not None else ""
    src = "REF" if r["arm"] in ref else "P1 "
    print(f"{src} | {r['arm']:14s} | {r['gen_tps']:6.2f} | {r['prompt_tps']:7.1f} | {pn:6d} | {ps_s:6s} | {r['peak_ws_gib']:5.2f} | {r['vram_mib']:4d} | {dm:5s} | {turns}")
    md_lines.append(f"| `{r['arm']}` | {r['desc']} | {r['gen_tps']:.2f} | {r['prompt_tps']:.1f} | {pn} | {r['peak_ws_gib']:.2f} | {r['vram_mib']} | {dm} | {turns} |")

(d / "v700_table_rows.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
