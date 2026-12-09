"""mneme-kv v4.3 prompt tiles + transposed-K scoring, in the engine (MiniCPM5, mneme-kv Balanced, prefill 2048, -t 8, -r 2).
v4.2 reference (V2): CPU ub512 95.0; stream ub512 196.8, ub1024 180.2, ub2048 146.6 tok/s."""
from pathlib import Path
import gpu_verify_bench as v
v.JL = Path(__file__).parent / "gpu_mkv_tiles2.jsonl"
NEW = {"LLAMA_N_OUTPUTS_MAX": "80"}
CLANG = v.BENCH
NOOMP = CLANG.replace("build-mnemo-clang-vulkan", "build-mnemo-vulkan")
for ub in ["512", "1024", "2048"]:
    v.run("T2", "MiniCPM5", f"K_cpu_ub{ub}", ["-dev", "none", "-ngl", "0"], {**v.MKV_BAL, **NEW}, v.PRE(ub))
for ub in ["512", "1024", "2048"]:
    v.run("T2", "MiniCPM5", f"K_stream_ub{ub}", ["-ngl", "0"], {**v.MKV_BAL, **NEW}, v.PRE(ub))
v.BENCH = NOOMP
v.run("T2", "MiniCPM5", "K_stream_ub1024_noomp_nr", ["-ngl", "0", "--repack", "0"], {**v.MKV_BAL, **NEW}, v.PRE("1024"))
v.run("T2", "MiniCPM5", "K_cpu_ub512_noomp_nr", ["-dev", "none", "-ngl", "0", "--repack", "0"], {**v.MKV_BAL, **NEW}, v.PRE("512"))
print("DONE", flush=True)
