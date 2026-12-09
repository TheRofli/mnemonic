"""mneme-kv v4.3 stream at small ubatch (MiniCPM5, Balanced, prefill 2048): fills the planner's factor table."""
from pathlib import Path
import gpu_verify_bench as v
v.JL = Path(__file__).parent / "gpu_mkv_tiles3.jsonl"
NEW = {"LLAMA_N_OUTPUTS_MAX": "80"}
for ub in ["128", "256"]:
    v.run("T3", "MiniCPM5", f"K_stream_ub{ub}", ["-ngl", "0"], {**v.MKV_BAL, **NEW}, v.PRE(ub))
print("DONE", flush=True)
