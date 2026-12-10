"""Engine edit: with the KV cache in RAM (-nkvo) the attention of a non-mneme-kv layer (the built-in MTP context of Qwen4)
must run next to its cache. Two leaks sent it to the GPU, and the scheduler then reserved VRAM for a copy of the whole
cache view (128K: K 128 + V 128 MiB, 4 x 63 MiB of indexer rows):
  1. build_attn_mha pinned its output to the CPU only on the non-flash path;
  2. build_qsa_sel pooled the fresh indexer keys (cont/add/scale/norm/rope) on the GPU between two CPU ops.
Each replacement must match exactly once."""
from pathlib import Path
L = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\src")

def patch(rel, edits):
    p = L / rel
    raw = p.read_bytes()
    t = raw.decode("utf-8")
    crlf = "\r\n" in t
    t = t.replace("\r\n", "\n")
    for old, new in edits:
        n = t.count(old)
        assert n == 1, f"{rel}: {n}x {old[:90]!r}"
        t = t.replace(old, new)
    if crlf: t = t.replace("\n", "\r\n")
    p.write_bytes(t.encode("utf-8"))
    print("patched", rel, len(edits))

patch("llama-graph.cpp", [
    ("        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);\n    } else {\n        ggml_tensor * kq = ggml_mul_mat(ctx0, k, q);\n",
     "        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);\n\n"
     "        if (!cparams.offload_kqv) {\n"
     "            // mnemonic: as on the non-flash path, attention runs next to a KV cache kept in RAM; otherwise the scheduler\n"
     "            // copies the whole cache view to the GPU (Qwen4's MTP context at 128K reserved 256 MiB of VRAM for it)\n"
     "            // (the flash-attention node and the reshapes after it; an MLA up-projection stays with its weights)\n"
     "            for (ggml_tensor * t = cur; t != nullptr && t->op != GGML_OP_NONE; t = t->src[0]) {\n"
     "                if (t->op != GGML_OP_MUL_MAT) {\n"
     "                    ggml_backend_sched_set_tensor_backend(sched, t, backend_cpu);\n"
     "                }\n"
     "                if (t->op == GGML_OP_FLASH_ATTN_EXT) {\n"
     "                    break;\n"
     "                }\n"
     "            }\n"
     "        }\n"
     "    } else {\n        ggml_tensor * kq = ggml_mul_mat(ctx0, k, q);\n"),
])

patch("models/qwen4exp.cpp", [
    ("        pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);\n    }\n"
     "    pooled_new = ggml_scale(ctx0, pooled_new, 1.0f/(float) kpool);\n"
     "    pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);\n\n"
     "    pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, n_new);\n"
     "    pooled_new = build_rope(pooled_new, inp_kpool->new_pool_pos, il);\n",
     "        pooled_new = on_cpu(pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice));\n    }\n"
     "    // the pooling runs between two ops on the cache too (its rows above, the scatter below)\n"
     "    pooled_new = on_cpu(ggml_scale(ctx0, pooled_new, 1.0f/(float) kpool));\n"
     "    pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);\n"
     "    on_cpu(pooled_new->src[0]);\n    on_cpu(pooled_new);\n\n"
     "    pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, n_new);\n"
     "    pooled_new = on_cpu(build_rope(pooled_new, inp_kpool->new_pool_pos, il));\n"),
])
