import inspect
from transformers.integrations import finegrained_fp8 as fp8
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as m

src = inspect.getsource(fp8)
for kw in ["weight_scale_inv", "dequant", "block_size"]:
    idx = src.find(kw)
    if idx != -1:
        print(f"\n=== fp8 around '{kw}' ===")
        print(src[max(0, idx - 200):idx + 900])

print("\n=== Qwen3_5MoeForConditionalGeneration forward ===")
print(inspect.getsource(m.Qwen3_5MoeForConditionalGeneration.forward)[:2000])
print("\n=== Qwen3_5MoeTextModel forward tail ===")
tsrc = inspect.getsource(m.Qwen3_5MoeTextModel.forward)
print(tsrc[1200:3200])
