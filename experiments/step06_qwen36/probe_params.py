import inspect, json, urllib.request
from transformers import AutoConfig
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as m

cfg = AutoConfig.from_pretrained("Qwen/Qwen3.6-35B-A3B-FP8", trust_remote_code=False)
print("tie_word_embeddings:", cfg.text_config.tie_word_embeddings)
print("Cache classes in module:", [k for k in dir(m) if "Cache" in k])
# Check exact parameter names of Qwen3_5MoeTextModel on meta device!
import torch
with torch.device("meta"):
    tm = m.Qwen3_5MoeTextModel(cfg.text_config)
pnames = [n for n, _ in tm.named_parameters()]
print("Total text model params count:", len(pnames))
print("L0 param names:", [n for n in pnames if n.startswith("layers.0.")])
print("L3 (full_attn) param names:", [n for n in pnames if n.startswith("layers.3.")])
print("Non-layer param names:", [n for n in pnames if not n.startswith("layers.")])
# Check how cache is initialized in Qwen3_5MoeTextModel.forward
src = inspect.getsource(m.Qwen3_5MoeTextModel.forward)
for line in src.splitlines()[:45]:
    if "cache" in line.lower() or "hidden" in line.lower() or "return" in line.lower():
        print("  FWD:", line)
