import inspect
import transformers
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as m
print("=== Qwen3_5MoeExperts ===")
print(inspect.getsource(m.Qwen3_5MoeExperts))

try:
    from transformers.integrations import finegrained_fp8 as fp8
    print("\n=== finegrained_fp8 ===")
    print(inspect.getsource(fp8)[:3000])
except Exception as e:
    print("fp8 import err:", e)
