#pragma once

// mnemo expert cache (MEC): the routed experts stay in pinned system memory that the GPU reads over PCIe (Vulkan0_Sysmem,
// see -ot exps=Vulkan0_Sysmem), and the hottest experts of every layer also live in device banks. A MoE layer computes each
// selected expert exactly once, either from its bank slot (hit) or from system memory (miss), in two mul_mat_id ops whose
// skipped rows are zero, so the result does not depend on the cache content. Lookups run on the device: no per-layer sync.
//
// LLAMA_MEC_MIB   device budget of the banks in MiB (0 or unset: off)
// LLAMA_MEC_PROF  expert profile (MNEME_PROF_V1) that picks the initial hot set; without it the first experts are used
// LLAMA_MEC_MAX_TOKENS  largest ubatch that reads the banks (default 8, the mul_mat_vec_id path); larger ones read system memory

#include "ggml.h"
#include "ggml-backend.h"

struct llama_model;
struct llama_mec;

// creates the cache of a model once (idempotent), returns nullptr if it is off or no layer qualifies
llama_mec * llama_mec_init(const llama_model & model);
const llama_mec * llama_mec_get(const llama_model & model);
void llama_mec_free(const llama_model & model);

// the slot and miss ids of the selected experts of layer il for this ubatch, false if the layer does not read the banks
// slots: [n_expert_used, n_tokens] bank slot or -1, miss: [n_expert_used, n_tokens] expert or -1
// upd: the op that records the use of the selected experts (add it to the graph), nullptr if the cache is static
bool llama_mec_lookup(const llama_mec * mec, ggml_context * ctx, int il, ggml_tensor * selected_experts, ggml_tensor ** slots, ggml_tensor ** miss, ggml_tensor ** upd);

// before each ubatch: advances the use clock and, every few decode steps, swaps the hottest missed experts into the banks
// (async copies on `backend`, ahead of the next graph). Returns false if backend is not the device of the cache.
bool llama_mec_tick(const llama_model & model, ggml_backend_t backend, int64_t n_tokens);

// the bank of expert tensor w, nullptr if w is not cached
ggml_tensor * llama_mec_bank(const llama_mec * mec, const ggml_tensor * w);

// the miss side of an expert matmul: the missed experts are first gathered from system memory into device memory with
// wide contiguous reads (a get_rows of the raw expert bytes, -1 rows skipped), then multiplied with positional ids.
// nullptr if the gather is off (LLAMA_MEC_GATHER=0) or w has no alias: the caller reads w directly.
// a prompt ubatch of at least LLAMA_MEC_PROMPT_COPY tokens: copy the layer's experts to the device, then multiply (nullptr: read w)
ggml_tensor * llama_mec_mul_mat_prompt(const llama_mec * mec, ggml_context * ctx, ggml_tensor * w, ggml_tensor * cur, ggml_tensor * ids);

ggml_tensor * llama_mec_mul_mat_miss(const llama_mec * mec, ggml_context * ctx, ggml_tensor * w, ggml_tensor * cur, ggml_tensor * miss);
