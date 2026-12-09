"""H2: tail-skip (Balanced env) with experts resident in VRAM (crash / speed check) and where VRAM spills to shared memory."""
from pathlib import Path
import subprocess
import gpu_verify_bench as v
v.JL = Path(__file__).parent / "gpu_hybrid.jsonl"
NEW = {"LLAMA_N_OUTPUTS_MAX": "80"}
BAL_MINI = {"LLAMA_MOE_NORM_K2": "16", "LLAMA_MOE_TAIL_TOPP": "0.85", "LLAMA_MOE_TAIL_MIN_K": "8"}
BAL_QWEN = {"LLAMA_MOE_NORM_K2": "8", "LLAMA_MOE_TAIL_TOPP": "0.88", "LLAMA_MOE_TAIL_MIN_K": "4"}
T = ["-p", "512", "-n", "64", "-t", "4", "-r", "2"]
def smi():
    print("smi used/total:", subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip(), flush=True)
ARMS = [
    ("MiniCPM5", "bal_cpu", ["-fa", "on", "-dev", "none", "-ngl", "0"], BAL_MINI),
    ("MiniCPM5", "bal_dense_ncmoe28", ["-fa", "on", "-ngl", "99", "-ncmoe", "28"], BAL_MINI),
    ("MiniCPM5", "bal_hybrid_ncmoe14", ["-fa", "on", "-ngl", "99", "-ncmoe", "14"], BAL_MINI),
    ("MiniCPM5", "hybrid_ncmoe10", ["-fa", "on", "-ngl", "99", "-ncmoe", "10"], {}),
    ("MiniCPM5", "hybrid_ncmoe6", ["-fa", "on", "-ngl", "99", "-ncmoe", "6"], {}),
    ("Qwen4", "bal_cpu", ["-fa", "on", "-dev", "none", "-ngl", "0"], BAL_QWEN),
    ("Qwen4", "bal_dense_ncmoe41", ["-fa", "on", "-ngl", "99", "-ncmoe", "41"], BAL_QWEN),
    ("Qwen4", "bal_hybrid_ncmoe31", ["-fa", "on", "-ngl", "99", "-ncmoe", "31"], BAL_QWEN),
    ("Qwen4", "hybrid_ncmoe26", ["-fa", "on", "-ngl", "99", "-ncmoe", "26"], {}),
]
for m, arm, args, env in ARMS:
    smi(); v.run("H2", m, arm, args, {**NEW, **env}, T)
print("DONE", flush=True)
