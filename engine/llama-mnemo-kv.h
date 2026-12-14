#pragma once

#include "ggml.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct llama_mnemo_kv_state;

bool llama_mnemo_kv_env_enabled();

class llama_mnemo_kv_bridge {
public:
    llama_mnemo_kv_bridge(
        int32_t num_layers,
        int32_t num_q_heads,
        int32_t num_kv_heads,
        int32_t head_dim,
        int32_t max_seq_len,
        float   rope_theta
    );
    ~llama_mnemo_kv_bridge();

    llama_mnemo_kv_bridge(const llama_mnemo_kv_bridge &) = delete;
    llama_mnemo_kv_bridge & operator=(const llama_mnemo_kv_bridge &) = delete;

    bool is_valid() const;

    void set_cur_pos(int32_t pos0, int32_t n_tokens) const;

    void reset();
    void truncate(int32_t new_seq_len);

    // persistent KV state (slot save/restore, prefix snapshots). Return true on success.
    bool state_save(std::vector<uint8_t> & out) const;
    bool state_load(const uint8_t * data, size_t size);

    ggml_tensor * build_attn_op(
        ggml_context * ctx,
        ggml_tensor  * q_cur,
        ggml_tensor  * k_cur,
        ggml_tensor  * v_cur,
        ggml_tensor  * pos_meta,
        float          kq_scale,
        int32_t        dense_layer_idx,
        ggml_tensor  * sinks = nullptr
    );

    ggml_tensor * build_attn_op_qsa(
        ggml_context * ctx,
        ggml_tensor  * q_cur,
        ggml_tensor  * k_cur,
        ggml_tensor  * v_cur,
        ggml_tensor  * pos_meta,
        ggml_tensor  * sel_idx,
        float          kq_scale,
        int32_t        dense_layer_idx
    );

private:
    std::unique_ptr<llama_mnemo_kv_state> state_;
};
