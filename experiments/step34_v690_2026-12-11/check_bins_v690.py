"""Every engine binary the package ships must carry the renamed variables and none of the old ones."""
from pathlib import Path
B = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp")
BINS = ["build-mnemo-noomp/bin/llama-server.exe", "build-mnemo-noomp/bin/llama-cli.exe", "build-mnemo-clang/bin/llama-server.exe",
        "build-mnemo-clang/bin/llama-cli.exe", "build-mnemo-vulkan/bin/llama-server.exe", "build-mnemo-clang-vulkan/bin/llama-server.exe"]
MUST = [b"LLAMA_MNEMO_KV_SPLIT", b"LLAMA_MNEMO_KV_RAM_FRAC", b"LLAMA_KV_GPU_LAYERS", b"LLAMA_MTP_OP_OFFLOAD",
        b"MNEME_PROF_V1", b"MNKV"]
MUSTNOT = [b"LLAMA_MNEME_KV", b"mneme-kv", b"mneme_kv"]
bad = 0
for rel in BINS:
    p = B / rel
    blob = b""
    for f in [p] + sorted(p.parent.glob("*.dll")):   # code may live in llama.dll / ggml-cpu.dll
        blob += f.read_bytes()
    miss = [m.decode() for m in MUST if m not in blob]
    left = [m.decode() for m in MUSTNOT if m in blob]
    ok = not miss and not left
    bad += not ok
    print(f"{'OK ' if ok else 'BAD'} {rel:48s} {p.stat().st_mtime_ns // 10**9}  missing={miss} old={left}")
print("ALL OK" if not bad else f"{bad} BAD")
