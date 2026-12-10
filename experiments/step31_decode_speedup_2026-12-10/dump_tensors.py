"""Dump tensor name, type, shape and byte size from GGUF headers (all split parts) to a CSV, plus key metadata."""
import csv, json, sys, types
sys.modules.setdefault("yaml", types.ModuleType("yaml"))   # gguf-py imports yaml only for model-card metadata
sys.path.insert(0, r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\gguf-py")
from gguf import GGUFReader  # noqa: E402

MODELS = {
    "minicpm5_q4": [r"D:\mnemonic-models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf"],
    "qwen4_e5_q4": [r"D:\mnemonic-models\qwen4\qwen4_e5-00001-of-00002.gguf", r"D:\mnemonic-models\qwen4\qwen4_e5-00002-of-00002.gguf"],
    "qwen4_e6_q3k": [r"D:\mnemonic-models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf", r"D:\mnemonic-models\qwen4\qwen4_e6_q3k-00002-of-00002.gguf"],
    "qwen4_mtp": [r"D:\mnemonic-models\qwen4\mtp-Qwen4-35B-A3B-Q4_0.gguf"],
}
out = csv.writer(open(sys.argv[1], "w", newline=""))
out.writerow(["model", "file_part", "name", "type", "shape", "n_elements", "n_bytes"])
meta = {}
for m, parts in MODELS.items():
    meta[m] = {}
    for i, p in enumerate(parts):
        r = GGUFReader(p)
        if i == 0:
            for k, f in r.fields.items():
                if any(s in k for s in ("expert", "block_count", "embedding_length", "head_count", "vocab", "context_length",
                                         "feed_forward_length", "key_length", "full_attention", "nextn", "general.architecture")):
                    try:
                        v = f.contents()
                    except Exception:
                        continue
                    if isinstance(v, list) and len(v) > 8:
                        v = f"list[{len(v)}]"
                    meta[m][k] = v
        for t in r.tensors:
            out.writerow([m, i, t.name, t.tensor_type.name, "x".join(str(int(x)) for x in t.shape), int(t.n_elements), int(t.n_bytes)])
json.dump(meta, open(sys.argv[2], "w"), indent=1, default=str)
print("done")
