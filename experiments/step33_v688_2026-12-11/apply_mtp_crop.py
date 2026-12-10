"""Engine edit: Qwen4's MTP graph drops the non-output rows before its MoE and head, as the target graph does in its last
layer (crop_before_nextn). The drafter reads h_nextn only at the output rows (masked), so the result is identical, and a
prompt no longer runs the MTP block's experts for every token. Each replacement must match exactly once."""
from pathlib import Path
p = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\src\models\qwen4exp.cpp")
t = p.read_bytes().decode("utf-8")
crlf = "\r\n" in t
t = t.replace("\r\n", "\n")
edits = [
    ("    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);\n"
     "    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);\n",
     "    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);\n\n"
     "    // mnemonic: everything below is per token and the drafter reads h_nextn at the output rows only (masked): drop the\n"
     "    // other rows before the MoE, as the target graph does in its last layer, so a prompt does not run the MTP block's\n"
     "    // experts for every token (its KV rows are already written by the attention above)\n"
     "    const bool crop = crop_before_nextn(inp_out_ids);\n"
     "    if (crop) {\n"
     "        cur             = ggml_get_rows(ctx0, cur, inp_out_ids);\n"
     "        attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);\n\n"
     "        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);\n"
     "        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);\n"
     "        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);\n"
     "    }\n\n"
     "    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);\n"),
    ("    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);\n"
     "    ggml_tensor * flat_out = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;\n",
     "    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);\n"
     "    ggml_tensor * flat_out = inp_out_ids && !crop ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;\n"),
]
for old, new in edits:
    n = t.count(old)
    assert n == 1, f"{n}x {old[:90]!r}"
    t = t.replace(old, new)
if crlf: t = t.replace("\n", "\r\n")
p.write_bytes(t.encode("utf-8"))
print("patched qwen4exp.cpp", len(edits))
