"""Engine edit for the three-tier KV cache (LLAMA_MNEME_KV_SPLIT=1): the KV cache of layers placed on the GPU (-ngl) stays
there with stock attention, mneme-kv serves the other layers from RAM / NVMe. Each replacement must match exactly once."""
from pathlib import Path
S = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\src")

def patch(rel, edits):
    p = S / rel
    raw = p.read_bytes().decode("utf-8")
    crlf = "\r\n" in raw
    t = raw.replace("\r\n", "\n")
    for old, new in edits:
        n = t.count(old)
        assert n == 1, f"{rel}: {n}x {old[:70]!r}"
        t = t.replace(old, new)
    if crlf: t = t.replace("\n", "\r\n")
    p.write_bytes(t.encode("utf-8"))
    print("patched", rel, len(edits), "edits")

# ---- llama-kv-cache.h
patch("llama-kv-cache.h", [
    ("    bool is_mneme_kv_layer(int32_t il) const { return has_mneme_kv() && map_layer_ids.find(il) != map_layer_ids.end(); }",
     "    bool is_mneme_kv_layer(int32_t il) const { return has_mneme_kv() && map_mneme_ids.find(il) != map_mneme_ids.end(); }"),
    ("    std::unique_ptr<llama_mneme_kv_bridge> mneme_kv;\n",
     "    std::unique_ptr<llama_mneme_kv_bridge> mneme_kv;\n\n"
     "    // model layer id -> mneme-kv layer id: every KV layer, or with LLAMA_MNEME_KV_SPLIT=1 only the layers not offloaded\n"
     "    // (the others keep a full-size KV cache on their device and stock attention)\n"
     "    std::unordered_map<int32_t, int32_t> map_mneme_ids;\n"),
])

# ---- llama-kv-cache.cpp
loop_k = "    for (const auto & layer : layers) {\n        const uint32_t il = layer.il;\n"
loop_v = "        for (const auto & layer : layers) {\n            const uint32_t il = layer.il;\n"
skip_k = loop_k + "        if (mneme_kv && map_mneme_ids.count(il)) {\n            continue; // served by mneme-kv\n        }\n"
skip_v = loop_v + "            if (mneme_kv && map_mneme_ids.count(il)) {\n                continue; // served by mneme-kv\n            }\n"
p = S / "llama-kv-cache.cpp"
t = p.read_bytes().decode("utf-8")
assert "\r\n" not in t
# the layer loops of state_write_data / state_read_data only
w0 = t.index("void llama_kv_cache::state_write_data(")
w1 = t.index("bool llama_kv_cache::state_read_meta(")
r0 = t.index("bool llama_kv_cache::state_read_data(")
r1 = t.index("\n}\n", t.index("// For each layer, read the values for each cell (transposed)", r0)) + 3
def fix_loops(body):
    nk, nv = body.count(loop_k), body.count(loop_v)
    assert nk == 1 and nv == 2, (nk, nv)
    return body.replace(loop_k, skip_k).replace(loop_v, skip_v)
t = t[:w0] + fix_loops(t[w0:w1]) + t[w1:r0] + fix_loops(t[r0:r1]) + t[r1:]
p.write_bytes(t.encode("utf-8"))
patch("llama-kv-cache.cpp", [
    # eligibility: offloaded layers are left out in split mode instead of turning mneme-kv off
    ("    bool use_mneme_kv = false;\n    int32_t mneme_n_layers = 0;\n",
     "    bool use_mneme_kv = false;\n    int32_t mneme_n_layers = 0;\n"
     "    // mnemonic: LLAMA_MNEME_KV_SPLIT=1 keeps the KV cache of offloaded layers on their device (stock attention, e.g. on the\n"
     "    // GPU) and lets mneme-kv serve the rest from RAM / NVMe: a VRAM tier in front of mneme-kv's RAM and NVMe tiers\n"
     "    const char * mneme_split_env = getenv(\"LLAMA_MNEME_KV_SPLIT\");\n"
     "    const bool mneme_split = mneme_split_env != nullptr && atoi(mneme_split_env) != 0;\n"
     "    int32_t mneme_n_kv_layers = 0;\n"),
    ("            if (filter && !filter(il)) continue;\n            if (offload) {\n                auto * dev = model.dev_layer(il);\n"
     "                if (dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {\n                    uniform = false;\n                    break;\n",
     "            if (filter && !filter(il)) continue;\n            mneme_n_kv_layers++;\n            if (offload) {\n                auto * dev = model.dev_layer(il);\n"
     "                if (dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {\n"
     "                    if (mneme_split) {\n                        continue; // this layer's KV cache stays on its device\n                    }\n"
     "                    uniform = false;\n                    break;\n"),
    ("            mneme_n_layers++;\n        }\n",
     "            map_mneme_ids[il] = mneme_n_layers;\n            mneme_n_layers++;\n        }\n"),
    ("            if (mneme_kv && mneme_kv->is_valid()) {\n                use_mneme_kv = true;\n            } else {\n                mneme_kv.reset();\n            }\n        }\n    }\n",
     "            if (mneme_kv && mneme_kv->is_valid()) {\n                use_mneme_kv = true;\n            } else {\n                mneme_kv.reset();\n            }\n        }\n    }\n"
     "    if (!use_mneme_kv) {\n        map_mneme_ids.clear();\n"
     "    } else if (mneme_n_layers < mneme_n_kv_layers) {\n"
     "        LLAMA_LOG_INFO(\"%s: mneme-kv serves %d of %d KV layers, the other %d keep their KV cache on their device\\n\", __func__,\n"
     "                mneme_n_layers, mneme_n_kv_layers, mneme_n_kv_layers - mneme_n_layers);\n    }\n"),
    # allocation: full size for the layers mneme-kv does not serve
    ("        const bool has_k = true;\n        const bool has_v = !is_mla;\n\n",
     "        const bool has_k = true;\n        const bool has_v = !is_mla;\n\n"
     "        const uint32_t layer_alloc = use_mneme_kv && map_mneme_ids.count(il) ? kv_alloc_size : kv_size;\n\n"),
    ("ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, kv_alloc_size, n_stream)", "ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, layer_alloc, n_stream)"),
    ("ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa, kv_alloc_size, n_stream)", "ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa, layer_alloc, n_stream)"),
    ("ggml_view_2d(ctx, k, n_embd_k_gqa, kv_alloc_size, k->nb[1], s*k->nb[2])", "ggml_view_2d(ctx, k, n_embd_k_gqa, layer_alloc, k->nb[1], s*k->nb[2])"),
    ("ggml_view_2d(ctx, v, n_embd_v_gqa, kv_alloc_size, v->nb[1], s*v->nb[2])", "ggml_view_2d(ctx, v, n_embd_v_gqa, layer_alloc, v->nb[1], s*v->nb[2])"),
    # state: the mneme-kv blob, then the standard K/V of the layers it does not serve
    ("        if (n) {\n            io.write(blob.data(), (size_t) n);\n        }\n        GGML_UNUSED(cells);\n        return;\n    }\n",
     "        if (n) {\n            io.write(blob.data(), (size_t) n);\n        }\n        GGML_UNUSED(cells);\n"
     "        if (map_mneme_ids.size() >= layers.size()) {\n            return;\n        }\n"
     "        // split mode: the K/V of the layers kept on their device follow in the standard layout\n    }\n"),
    ("    const uint32_t v_trans = this->v_trans ? 1 : 0;\n    const uint32_t n_layer = layers.size();\n",
     "    const uint32_t v_trans = this->v_trans ? 1 : 0;\n    const uint32_t n_layer = layers.size() - (mneme_kv ? map_mneme_ids.size() : 0);\n"),
    ("        GGML_UNUSED(cells); GGML_UNUSED(cell_count); GGML_UNUSED(sinfo);\n        return mneme_kv->state_load(blob.data(), blob.size());\n    }\n",
     "        if (!mneme_kv->state_load(blob.data(), blob.size())) {\n            return false;\n        }\n"
     "        if (map_mneme_ids.size() >= layers.size()) {\n            GGML_UNUSED(cells); GGML_UNUSED(cell_count); GGML_UNUSED(sinfo);\n            return true;\n        }\n"
     "        // split mode: the K/V of the layers kept on their device follow\n    }\n"),
    ("    if (n_layer != layers.size()) {\n        LLAMA_LOG_ERROR(\"%s: mismatched layer count (%u instead of %u)\\n\", __func__, n_layer, (uint32_t) layers.size());\n",
     "    const uint32_t n_layer_std = layers.size() - (mneme_kv ? map_mneme_ids.size() : 0);\n"
     "    if (n_layer != n_layer_std) {\n        LLAMA_LOG_ERROR(\"%s: mismatched layer count (%u instead of %u)\\n\", __func__, n_layer, n_layer_std);\n"),
    # attention ops: the mneme-kv layer id
    ("    if (!mneme_kv || !mneme_kv->is_valid()) return nullptr;\n    auto it = map_layer_ids.find(il);\n    if (it == map_layer_ids.end()) return nullptr;\n"
     "    return mneme_kv->build_attn_op(ctx,",
     "    if (!mneme_kv || !mneme_kv->is_valid()) return nullptr;\n    auto it = map_mneme_ids.find(il);\n    if (it == map_mneme_ids.end()) return nullptr;\n"
     "    return mneme_kv->build_attn_op(ctx,"),
    ("    if (!mneme_kv || !mneme_kv->is_valid()) return nullptr;\n    auto it = map_layer_ids.find(il);\n    if (it == map_layer_ids.end()) return nullptr;\n"
     "    return mneme_kv->build_attn_op_qsa(ctx,",
     "    if (!mneme_kv || !mneme_kv->is_valid()) return nullptr;\n    auto it = map_mneme_ids.find(il);\n    if (it == map_mneme_ids.end()) return nullptr;\n"
     "    return mneme_kv->build_attn_op_qsa(ctx,"),
])

# ---- llama-graph.cpp: in split mode the GPU layers attend with the mask, so a graph is reused only if the mask fits
patch("llama-graph.cpp", [
    ("    if (self_mneme_pos != nullptr) {\n        return self_k_idxs->ne[0] == params.ubatch.n_tokens;\n    }\n",
     "    // mneme-kv attends without the mask; it is allocated only when some layers keep a stock KV cache (split mode)\n"
     "    if (self_mneme_pos != nullptr && !(self_attn_mask.raw && self_attn_mask.raw->buffer)) {\n"
     "        return self_k_idxs->ne[0] == params.ubatch.n_tokens;\n    }\n"),
])
