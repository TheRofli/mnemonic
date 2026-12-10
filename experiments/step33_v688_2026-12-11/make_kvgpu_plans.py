"""plans_kvgpu.json: MiniCPM5 KV-in-RAM plans (-nkvo, every layer on the GPU) with the KV cache of the last N layers in VRAM
(LLAMA_KV_GPU_LAYERS=N, q8_0, flash attention) and mneme-kv serving the others (LLAMA_MNEME_KV_SPLIT=1)."""
import json
from pathlib import Path
D = Path(__file__).parent
src = {p["name"]: p for p in json.load(open(D.parent / "step32_partial_offload_2026-12-10" / "plans_matrix.json", encoding="utf-8-sig"))["plans"]}

def make(base, n):
    p = json.loads(json.dumps(src[base]))
    p["args"] += ["-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on"]
    p["env"]["LLAMA_KV_GPU_LAYERS"] = str(n)
    p["env"]["LLAMA_MNEME_KV_SPLIT"] = "1"
    p["name"] = f"{base.split('_')[0]}_kvgpu{n}"
    return p

plans = [make("M32_gen", n) for n in (0, 9, 18, 27)] + [make("M128_gen", n) for n in (3, 9, 12)]
json.dump({"plans": plans}, open(D / "plans_kvgpu.json", "w", encoding="utf-8"), indent=1)
print([p["name"] for p in plans])
