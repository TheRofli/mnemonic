import importlib, importlib.util, inspect, os, shutil, torch, transformers

print(
    "GPU:", torch.cuda.get_device_name(0),
    round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2), "GB",
    "| CC:", torch.cuda.get_device_capability(0),
    "| RAM_GB:", round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1),
    "| Disk_free_GB:", round(shutil.disk_usage("/content").free / 1e9, 1),
)
print("torch:", torch.__version__, "| transformers:", transformers.__version__)
for pkg in ["bitsandbytes", "accelerate", "fla", "causal_conv1d", "triton", "datasets", "huggingface_hub"]:
    print(f"  pkg {pkg}: {importlib.util.find_spec(pkg) is not None}")

cls = getattr(transformers, "Qwen3_5MoeForConditionalGeneration", None)
print("Qwen3_5MoeForConditionalGeneration:", cls)
if cls is not None:
    mod = importlib.import_module(cls.__module__)
    for name in ["Qwen3_5MoeSparseMoeBlock", "Qwen3_5MoeTopKRouter", "Qwen3_5MoeDecoderLayer", "Qwen3_5MoeTextModel", "Qwen3_5MoeModel"]:
        obj = getattr(mod, name, None)
        if obj is not None:
            print(f"\n--- {name} ---")
            src = inspect.getsource(obj)
            print(src[:2200])
