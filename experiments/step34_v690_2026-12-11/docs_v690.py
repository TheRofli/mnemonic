"""v6.9.0 docs: the UPDATES entry (from updates_v690.tmpl.md, numbers from models_v690.jsonl), section 11 of
docs/BENCHMARKS.md with every run, and the raw runs in docs/benchmarks/v690_filled_context.jsonl."""
import json, re, shutil
from pathlib import Path
import importlib.util

HERE = Path(__file__).parent
R = Path(r"D:\Research\moe-ssd-cpu")
src = (HERE / "fill_readmes.py").read_text(encoding="utf-8")
ns = {"__file__": str(HERE / "fill_readmes.py")}
exec(compile(src.split("out = {")[0], "fill_readmes", "exec"), ns)     # RUNS, value(), fill() only
fill = ns["fill"]

def load(p):
    raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
    t = (raw[3:] if bom else raw).decode("utf-8"); crlf = "\r\n" in t
    return t.replace("\r\n", "\n"), bom, crlf

def save(p, t, bom, crlf):
    if crlf: t = t.replace("\n", "\r\n")
    p.write_bytes((b"\xef\xbb\xbf" if bom else b"") + t.encode("utf-8"))

# UPDATES.md
p = R / "UPDATES.md"
t, bom, crlf = load(p)
entry = fill((HERE / "updates_v690.tmpl.md").read_text(encoding="utf-8"))
anchor = "## v6.8.9"
assert t.count(anchor) == 1 and "## v6.9.0" not in t
t = t.replace(anchor, entry + anchor, 1)
save(p, t, bom, crlf)
print("UPDATES.md: v6.9.0 entry")

# raw runs
dst = R / "docs" / "benchmarks" / "v690_filled_context.jsonl"
shutil.copyfile(HERE / "models_v690.jsonl", dst)
print("raw:", dst)

# BENCHMARKS.md section 11
table = (HERE / "bench_table_v690.md").read_text(encoding="utf-8").strip()
section = fill(f"""
## 11. v6.9.0: the README numbers on a filled context

**Raw runs:** [`benchmarks/v690_filled_context.jsonl`](benchmarks/v690_filled_context.jsonl)

Ryzen 7 5800XT, DDR4-3200, RTX 4070 SUPER (GPU Assist), weights on the Samsung 970 EVO Plus (expert reads are
`FILE_FLAG_NO_BUFFERING`: direct, no file cache), the `mnemo-kv` slab in `%TEMP%` on the TEAM TM8FPK001T. Idle PC, one
run at a time. Each run is `llama-server` with the v6.9 app's own plan (`Balanced`, threads, batches, GPU placement,
`mnemo-kv` 20% RAM, Qwen4's built-in MTP, `--cache-ram 4096`); removed: `--cache-disk*` and MiniCPM5's n-gram drafts.

- **Short:** the 4K plan, four different 2,048-token Wikipedia prompts, 160 new tokens each; generation = mean of runs 2-4.
- **32K / 128K:** the 32K / 128K plan. One prompt fills the context (ctx - 1024 tokens), then three chat turns append a
  question each (the server reuses the prefix: 15-19 new prompt tokens per turn); generation = mean of turns 2-4 at the
  full depth, prompt speed = the fill.
- MiniCPM5 `Q4_K` (E5), RAM target 6 GiB (SSD) or 20 GiB (Full RAM); Qwen4 `Q3_K` (E6), 9 or 40 GiB.
- Peak RAM = peak working set of `llama-server`; VRAM = dedicated GPU memory of the process at the end of the run;
  NVMe MiB/token = PhysicalDrive1 (weights) bytes read during the turns.
- Runs started 12:40-12:56 are not used: the desktop app hung and restarted then (Application Hang at 12:56:21), and the
  same arms repeated at 13:10 came out 5-20% faster.

{table}

What the runs show:

- Filled contexts are much slower than short prompts with a long context window, which the earlier README columns
  measured. MiniCPM5 on the CPU: {{{{M_ram@short|gen}}}} -> {{{{M_ram@32|gen}}}} -> {{{{M_ram@128|gen}}}} tok/s. The
  `mnemo-kv` log at 128K: 16 ms attention + 19 ms waiting for NVMe pages per token (RAM hit 74%), about 40% of the
  token. Full RAM keeps the KV cache at 20% RAM too.
- Qwen4 has 10 attention layers: 32K costs nothing on the CPU ({{{{Q_ram@short|gen}}}} -> {{{{Q_ram@32|gen}}}}), 128K
  about 20%. With GPU Assist it is the other way round: `MAX` {{{{Q_max@short|gen}}}} -> {{{{Q_max@32|gen}}}} ->
  {{{{Q_max@128|gen}}}} tok/s, `GENERATE` {{{{Q_gen@short|gen}}}} -> {{{{Q_gen@32|gen}}}}, below the CPU alone. The
  `mnemo-kv` time per token is the same as on the CPU, so the loss is elsewhere in the GPU path (not yet located).
- Qwen4's working set grows by about 4 GiB from a short prompt to 128K in every mode: SSD {{{{Q_ssd@short|ws_range}}}}
  -> {{{{Q_ssd@128|ws_range}}}} GiB with a 9 GiB target.
- VRAM above the preset's ceiling: MiniCPM5 `MAX` at 128K 2,075 MiB (ceiling 2,048); Qwen4 `LITE` at 32K 523 MiB
  (ceiling 384).
""")
p = R / "docs" / "BENCHMARKS.md"
t, bom, crlf = load(p)
assert "## 11. v6.9.0" not in t
t = t.rstrip("\n") + "\n" + section
t = t.replace("# `mnemonic v6.0-v6.8` + `mnemo-kv v2.0-v4.3`", "# `mnemonic v6.0-v6.9` + `mnemo-kv v2.0-v5.0`")
save(p, t, bom, crlf)
print("BENCHMARKS.md: section 11; missing:", sorted(set(ns["missing"])) or "none")
