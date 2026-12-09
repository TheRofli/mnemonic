"""Decode with routed experts of some layers resident in VRAM (-ngl 99 --n-cpu-moe N): does more VRAM speed up generation?
pp512 + tg64, -t 4 (the app's decode threads on an 8-core), stock routing (no tail-skip), clang-vulkan build."""
from pathlib import Path
import gpu_verify_bench as v
v.JL = Path(__file__).parent / "gpu_hybrid.jsonl"
NEW = {"LLAMA_N_OUTPUTS_MAX": "80"}
T = ["-p", "512", "-n", "64", "-t", "4", "-r", "2"]
ARMS = [
    ("MiniCPM5", "cpu", ["-fa", "on", "-dev", "none", "-ngl", "0"]),
    ("MiniCPM5", "dense_ncmoe28", ["-fa", "on", "-ngl", "99", "-ncmoe", "28"]),
    ("MiniCPM5", "hybrid_ncmoe14", ["-fa", "on", "-ngl", "99", "-ncmoe", "14"]),
    ("MiniCPM5", "full_ncmoe0", ["-fa", "on", "-ngl", "99", "-ncmoe", "0"]),
    ("Qwen4", "cpu", ["-fa", "on", "-dev", "none", "-ngl", "0"]),
    ("Qwen4", "dense_ncmoe41", ["-fa", "on", "-ngl", "99", "-ncmoe", "41"]),
    ("Qwen4", "hybrid_ncmoe31", ["-fa", "on", "-ngl", "99", "-ncmoe", "31"]),
    ("Qwen4", "hybrid_ncmoe21", ["-fa", "on", "-ngl", "99", "-ncmoe", "21"]),
]
for m, arm, args in ARMS:
    v.run("H1", m, arm, args, NEW, T)
print("DONE", flush=True)
