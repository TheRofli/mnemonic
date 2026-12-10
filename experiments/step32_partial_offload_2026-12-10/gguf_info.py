"""Print the GgufInspector-style totals of a (split) GGUF: block_count, dims, routed / dense / output bytes."""
import re, sys, types
sys.path.insert(0, r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\gguf-py")
sys.modules.setdefault("yaml", types.ModuleType("yaml"))  # gguf/metadata.py imports it; the reader does not need it
from gguf import GGUFReader

paths = sys.argv[1:]
kv, tensors = {}, []
for p in paths:
    r = GGUFReader(p)
    for f in r.fields.values():
        if f.types and len(f.data) == 1:
            try:
                v = f.parts[f.data[0]]
                kv[f.name] = bytes(v).decode() if f.types[0].name == "STRING" else v.tolist()[0]
            except Exception:
                pass
    for t in r.tensors:
        tensors.append((t.name, int(t.n_bytes)))
arch = kv.get("general.architecture")
keys = [k for k in kv if k.startswith(arch + ".")]
for k in sorted(keys):
    if any(s in k for s in ("block_count", "embedding_length", "head_count", "key_length", "expert_count", "expert_used", "nextn", "full_attention", "interval")):
        print(k, kv[k])
n_layer = kv.get(f"{arch}.block_count", 0)
rb = re.compile(r"^blk\.(\d+)\.")
tot = routed = dense = lazy = nextn = out = tok = 0
moe = set()
for name, nb in tensors:
    tot += nb
    if name == "token_embd.weight": tok += nb
    if name == "output.weight": out += nb
    if "per_layer_token_embd" in name: lazy += nb; continue
    m = rb.match(name)
    if m and int(m.group(1)) >= n_layer: nextn += nb; continue
    if "_exps." in name:
        routed += nb
        if m: moe.add(int(m.group(1)))
    else:
        dense += nb
print(f"n_layer={n_layer} total={tot} routed={routed} dense={dense} lazy={lazy} nextn={nextn} output={out} tok_embd={tok} moe_layers={len(moe)}")
