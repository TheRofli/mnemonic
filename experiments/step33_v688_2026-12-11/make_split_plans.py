"""plans_split.json: MiniCPM5 GPU Assist with the KV cache split three ways (v6.8.8 engine, LLAMA_MNEME_KV_SPLIT=1):
all dense weights in VRAM (-ot blk.=Vulkan0), the KV cache of the last N layers in VRAM (-ngl N, standard llama.cpp cache,
-ctk/-ctv), the other layers' KV with mneme-kv in RAM / on NVMe. Built from the v6.8.7 app plans M32_gen / M128_gen (KV in
RAM, -nkvo). Name: M<ctx>_split<N>_<kv>."""
import json
from pathlib import Path
D = Path(__file__).parent
src = {p["name"]: p for p in json.load(open(D.parent / "step32_partial_offload_2026-12-10" / "plans_matrix.json", encoding="utf-8-sig"))["plans"]}

def make(base, n, kv):
    p = json.loads(json.dumps(src[base]))
    a = p["args"]
    a.remove("-nkvo")
    a[a.index("-ngl") + 1] = str(n)
    a[a.index("-ot") + 1] = r"exps=CPU,blk\.=Vulkan0,^output\.weight=Vulkan0"
    if kv != "f16":
        a += ["-ctk", kv, "-ctv", kv]
    a += ["-fa", "on"]
    p["env"]["LLAMA_MNEME_KV_SPLIT"] = "1"
    p["name"] = f"{base.split('_')[0]}_split{n}_{kv.replace('_', '')}"
    return p

plans = [make("M32_gen", 9, "f16"), make("M32_gen", 18, "q8_0"), make("M32_gen", 0, "q8_0"),
         make("M128_gen", 3, "q8_0"), make("M128_gen", 9, "q8_0"), make("M128_gen", 5, "f16"), make("M128_gen", 0, "q8_0")]
# baselines, same engine: the v6.8.7 app plans (KV in RAM with -nkvo; 32K max = q8_0 KV in VRAM, mneme-kv off)
for b in ("M32_gen", "M32_max", "M128_gen"):
    q = json.loads(json.dumps(src[b])); q["name"] = b + "_v687plan"; plans.append(q)
json.dump({"plans": plans}, open(D / "plans_split.json", "w", encoding="utf-8"), indent=1)
for p in plans:
    print(p["name"], " ".join(x for x in p["args"] if x.startswith(("-ngl", "-ot", "-ct", "-fa")) or x[:1].isdigit() or "Vulkan" in x)[:200])
