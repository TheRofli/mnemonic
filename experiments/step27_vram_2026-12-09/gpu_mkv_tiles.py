"""step27 next step: mneme-kv v4.3 prompt tiles (blocked intra-batch attention + register-accumulated P*V) in the engine.
Same arms as V2 of gpu_verify_bench.py (clang+Vulkan build, MiniCPM5, mneme-kv Balanced, prefill 2048, -t 8, -r 2).
Old numbers (V2, mneme-kv v4.2): CPU ub512 95.0; stream ub512 196.8, ub1024 180.2, ub2048 146.6 tok/s."""
import json, os, sys
from pathlib import Path
import gpu_verify_bench as v
v.JL = Path(__file__).parent / "gpu_mkv_tiles.jsonl"
NEW = {"LLAMA_N_OUTPUTS_MAX": "80"}
P = [("T1", "MiniCPM5", "K_cpu_ub512", ["-dev", "none", "-ngl", "0"], {**v.MKV_BAL, **NEW}, v.PRE("512"))]
for ub in ["512", "1024", "2048"]:
    P.append(("T1", "MiniCPM5", f"K_stream_ub{ub}", ["-ngl", "0"], {**v.MKV_BAL, **NEW}, v.PRE(ub)))
P.append(("T1", "MiniCPM5", "S_stock_stream_ub1024", ["-fa", "on", "-ngl", "0"], NEW, v.PRE("1024")))
for x in P: v.run(*x)
print("DONE", flush=True)
