"""Every engine binary the package ships (or a folder of them): build time, the v6.8.3 / v6.8.6 / v6.8.8 fix strings present, no profiler strings."""
import os, sys, time
from pathlib import Path
B = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp")
BINS = [B / "build-mnemo-noomp/bin/llama-server.exe", B / "build-mnemo-noomp/bin/llama-cli.exe", B / "build-mnemo-noomp/bin/llama-quantize.exe",
        B / "build-mnemo-clang/bin/llama-server.exe", B / "build-mnemo-clang/bin/llama-cli.exe",
        B / "build-mnemo-vulkan/bin/llama-server.exe", B / "build-mnemo-clang-vulkan/bin/llama-server.exe"]
if len(sys.argv) > 1:
    BINS = sorted(Path(sys.argv[1]).glob("*.exe"))
MUST = [b"GGML_SCHED_BATCH_READS", b"LLAMA_OP_OFFLOAD_MIN_TOKENS", b"LLAMA_RS_OFFLOAD", b"LLAMA_MNEME_KV_SPLIT", b"LLAMA_KV_GPU_LAYERS", b"LLAMA_MTP_OP_OFFLOAD"]
NEVER = [b"SCHED_PROF", b"CPU_PROF", b"VK_TIMELINE", b"GGML_VK_EVENT_SPIN", b"GGML_VK_NO_ALMOST_READY", b"MNEME_KV_SELECT_EXACT", b"step31", b"step33"]
bad = 0
for p in BINS:
    if not p.exists(): print("MISSING", p); bad += 1; continue
    data = p.read_bytes()
    must = [m.decode() for m in MUST if m not in data]
    never = [m.decode() for m in NEVER if m in data]
    tool = "llama-server" in p.name or "llama-cli" in p.name
    ok = not never and (not must or not tool)
    bad += not ok
    print(f"{'OK ' if ok else 'BAD'} {p}  {time.strftime('%Y-%m-%d %H:%M', time.localtime(p.stat().st_mtime))}  missing={must} forbidden={never}")
print("ALL OK" if bad == 0 else f"{bad} PROBLEMS")

