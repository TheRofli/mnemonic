"""The packaged engines are the measured ones (same bytes as the build dirs) and carry only the new names."""
import hashlib
from pathlib import Path
D = Path(r"D:\Research\moe-ssd-cpu\dist\mnemonic-win64\engine")
B = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp")
PAIRS = {"llama-server-noomp.exe": "build-mnemo-noomp/bin/llama-server.exe", "llama-cli-noomp.exe": "build-mnemo-noomp/bin/llama-cli.exe",
         "llama-server-clang.exe": "build-mnemo-clang/bin/llama-server.exe", "llama-cli-clang.exe": "build-mnemo-clang/bin/llama-cli.exe",
         "llama-server-noomp-vulkan.exe": "build-mnemo-vulkan/bin/llama-server.exe",
         "llama-server-clang-vulkan.exe": "build-mnemo-clang-vulkan/bin/llama-server.exe"}
h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
bad = 0
for d, b in PAIRS.items():
    blob = (D / d).read_bytes()
    same = h(D / d) == h(B / b)
    old = b"LLAMA_MNEME_KV" in blob or b"mneme-kv" in blob
    new = b"LLAMA_MNEMO_KV_SPLIT" in blob
    ok = same and not old and new
    bad += not ok
    print(f"{'OK ' if ok else 'BAD'} {d:32s} same_as_build={same} old_names={old} new_names={new}")
print("ALL OK" if not bad else f"{bad} BAD")
