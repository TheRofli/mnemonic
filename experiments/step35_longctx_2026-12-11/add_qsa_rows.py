"""Stage 1: Qwen4's MTP layer attended over its whole KV cache with a -inf mask (flash attention over every cell, on the
CPU when the cache is in RAM): 37 ms per draft at 32K, ~150 ms at 128K. With few tokens it now reads only the cells the
QSA indexer picked, through ggml_flash_attn_ext_rows (each token its own slice, dead slots masked). Same cells, same
math, another summation order; it is the drafter, so the output does not change (verification is exact).
LLAMA_QSA_ROWS=0 turns it off."""
from pathlib import Path
p = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\src\models\qwen4exp.cpp")
t = p.read_bytes().decode("utf-8"); crlf = "\r\n" in t; t = t.replace("\r\n", "\n")

a = """    ggml_tensor * sel = qsa ? build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, il, use_mnemo_qsa) : nullptr;"""
b = """    // mnemonic: the MTP layer is not a mnemo-kv layer; with few tokens and its cache in RAM it reads only the picked cells
    static const bool qsa_rows_on = [] { const char * e = getenv("LLAMA_QSA_ROWS"); return e == nullptr || atoi(e) != 0; }();
    bool use_rows_qsa = false;
    if (qsa && !use_mnemo_qsa && qsa_rows_on && n_tokens <= 8 && il >= (int) hparams.n_layer() && !cparams.training) {
        const ggml_tensor * kc   = inp->mctx->get_k(ctx0, il);
        const ggml_tensor * root = kc->view_src != nullptr ? kc->view_src : kc;
        use_rows_qsa = kc->ne[3] == 1 && root->buffer != nullptr && ggml_backend_buffer_is_host(root->buffer);
    }

    ggml_tensor * sel = qsa ? build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, il, use_mnemo_qsa || use_rows_qsa) : nullptr;"""
assert t.count(a) == 1
t = t.replace(a, b)

a2 = """    // the selection replaces the kq_mask: split it into the streams of the K view
    const int64_t n_stream = k->ne[3];"""
b2 = """    if (sel->type == GGML_TYPE_I32) {
        // mnemonic: sel holds the picked cells [n_sel, n_tokens], n_kv where a slot is missing. Flash attention reads those
        // rows of the cache (each token its own slice) instead of every cell under a -inf mask: O(n_sel), not O(n_kv).
        const int64_t n_kv_c = k->ne[2];
        GGML_ASSERT(k->ne[3] == 1);
        auto pin = [&](ggml_tensor * x) { ggml_backend_sched_set_tensor_backend(sched, x, backend_cpu); return x; };
        ggml_tensor * idx_f = pin(ggml_cast(ctx0, sel, GGML_TYPE_F32));
        ggml_tensor * live  = pin(ggml_clamp(ctx0, pin(ggml_scale_bias(ctx0, idx_f, -1.0f, (float) n_kv_c)), 0.0f, 1.0f));
        ggml_tensor * mrow  = pin(ggml_cast(ctx0, pin(ggml_scale_bias(ctx0, live, 65504.0f, -65504.0f)), GGML_TYPE_F16));
        mrow = ggml_reshape_4d(ctx0, mrow, sel->ne[0], 1, 1, sel->ne[1]);
        ggml_tensor * rows = pin(ggml_cast(ctx0, pin(ggml_clamp(ctx0, idx_f, 0.0f, (float) (n_kv_c - 1))), GGML_TYPE_I32));
        cb(rows, "qsa_rows", il);

        ggml_tensor * cur = build_attn_mha(q, k, v, nullptr, mrow, rows, nullptr, nullptr, sel->ne[0], kq_scale, il);
        cb(cur, "kqv_out", il);
        if (inp->self_v_rot[il]) {
            cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
        }
        return cur;
    }

    // the selection replaces the kq_mask: split it into the streams of the K view
    const int64_t n_stream = k->ne[3];"""
assert t.count(a2) == 1
t = t.replace(a2, b2)
if crlf: t = t.replace("\n", "\r\n")
p.write_bytes(t.encode("utf-8"))
print("ok")
