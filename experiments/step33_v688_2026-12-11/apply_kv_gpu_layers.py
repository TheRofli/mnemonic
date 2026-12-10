"""Engine edit (T5, second form): the split with -ngl N moved the first layers' non-weight ops to the CPU and lost 20%
(MiniCPM5 32K: 23.3 vs 29.5 tok/s at N = 0). LLAMA_KV_GPU_LAYERS=N with -nkvo keeps every layer on the GPU and only places
the KV cache of the last N layers in VRAM; mneme-kv serves the others (LLAMA_MNEME_KV_SPLIT=1). Attention is pinned to the
CPU only where the layer's KV cache is in host memory."""
from pathlib import Path
L = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\src")

def patch(rel, edits):
    p = L / rel
    t = p.read_bytes().decode("utf-8")
    crlf = "\r\n" in t
    t = t.replace("\r\n", "\n")
    for old, new in edits:
        n = t.count(old)
        assert n == 1, f"{rel}: {n}x {old[:90]!r}"
        t = t.replace(old, new)
    if crlf: t = t.replace("\n", "\r\n")
    p.write_bytes(t.encode("utf-8"))
    print("patched", rel, len(edits))

patch("llama-kv-cache.cpp", [
    ("    int32_t mneme_n_kv_layers = 0;\n",
     "    int32_t mneme_n_kv_layers = 0;\n"
     "    // mnemonic: LLAMA_KV_GPU_LAYERS=N with -nkvo keeps the KV cache of the last N layers on their device all the same: every\n"
     "    // layer still computes on its device, only the KV cache placement differs (the main cache of the model only)\n"
     "    const char * kv_gpu_env = getenv(\"LLAMA_KV_GPU_LAYERS\");\n"
     "    const int32_t kv_gpu_layers = kv_gpu_env != nullptr && !is_indexer && other == nullptr ? std::max(0, atoi(kv_gpu_env)) : 0;\n"
     "    auto layer_offload = [&](uint32_t il) {\n"
     "        if (offload) {\n"
     "            return true;\n"
     "        }\n"
     "        if (kv_gpu_layers <= 0 || il + (uint32_t) kv_gpu_layers < n_layer) {\n"
     "            return false;\n"
     "        }\n"
     "        auto * dev = model.dev_layer(il);\n"
     "        return dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU;\n"
     "    };\n"),
    ("            mneme_n_kv_layers++;\n            if (offload) {\n",
     "            mneme_n_kv_layers++;\n            if (layer_offload(il)) {\n"),
    ("        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();\n\n        if (offload) {\n",
     "        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();\n\n        if (layer_offload(il)) {\n"),
])

patch("llama-graph.cpp", [
    # helper before build_attn_mha's owner function: put it at file scope near the top (after the includes)
    ("        if (!cparams.offload_kqv) {\n"
     "            // mnemonic: as on the non-flash path, attention runs next to a KV cache kept in RAM; otherwise the scheduler\n",
     "        if (!cparams.offload_kqv && !llm_kv_on_device(k)) {\n"
     "            // mnemonic: as on the non-flash path, attention runs next to a KV cache kept in RAM; otherwise the scheduler\n"),
    ("        if (!cparams.offload_kqv) {\n"
     "            // all nodes between the KV store and the attention output are run on the CPU\n",
     "        if (!cparams.offload_kqv && !llm_kv_on_device(k)) {\n"
     "            // all nodes between the KV store and the attention output are run on the CPU\n"
     "            // (mnemonic: unless this layer's KV cache stays in VRAM, LLAMA_KV_GPU_LAYERS)\n"),
])

# the helper itself, after the last #include of llama-graph.cpp
p = L / "llama-graph.cpp"
t = p.read_bytes().decode("utf-8")
crlf = "\r\n" in t
t = t.replace("\r\n", "\n")
lines = t.split("\n")
last_inc = max(i for i, l in enumerate(lines[:80]) if l.startswith("#include"))
helper = ["",
          "// mnemonic: true when a KV cache view lives in a device (non-host) buffer, e.g. a layer whose KV cache stays in VRAM",
          "// under -nkvo (LLAMA_KV_GPU_LAYERS); a tensor without a buffer yet (no KV cache) counts as host",
          "static bool llm_kv_on_device(const ggml_tensor * t) {",
          "    if (t == nullptr) {",
          "        return false;",
          "    }",
          "    const ggml_tensor * root = t->view_src != nullptr ? t->view_src : t;",
          "    return root->buffer != nullptr && !ggml_backend_buffer_is_host(root->buffer);",
          "}"]
assert "llm_kv_on_device(const ggml_tensor" not in t
lines[last_inc + 1:last_inc + 1] = helper
t = "\n".join(lines)
if crlf: t = t.replace("\n", "\r\n")
p.write_bytes(t.encode("utf-8"))
print("helper after line", last_inc + 1)

