#pragma once

#include "ggml.h"

#ifndef MNEMO_KV_STATIC
#define MNEMO_KV_STATIC
#endif
#include "mnemo_kv/mnemo_kv.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct llama_mnemo_kv_state;

struct llama_mnemo_kv_layer_ud {
    llama_mnemo_kv_state * state = nullptr;
    int32_t dense_layer = 0;
    float   kq_scale = 0.0f;
};

#ifdef LLAMA_MNEMO_KV_VULKAN
class llama_mnemo_kv_vk {
public:
    static bool env_enabled();
    static bool is_state_eligible(const llama_mnemo_kv_state & st);
    static void register_global_handler(ggml_custom_op_t expected_fun);

    explicit llama_mnemo_kv_vk(llama_mnemo_kv_state * st);
    ~llama_mnemo_kv_vk();

    llama_mnemo_kv_vk(const llama_mnemo_kv_vk &) = delete;
    llama_mnemo_kv_vk & operator=(const llama_mnemo_kv_vk &) = delete;

    bool is_gpu_active() const;
    void sync_gpu_to_cpu();
    void sync_gpu_to_cpu_layer(int32_t layer);
    void on_cpu_step(int32_t layer);
    void on_reset();
    void on_truncate(int32_t new_seq_len);
    void on_state_load();

    bool supports_op(const ggml_tensor * op, size_t device_idx) const;
    bool compute_op(ggml_tensor * node, const void * vk_cop_void);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
#else
class llama_mnemo_kv_vk {
public:
    static bool env_enabled() { return false; }
    static bool is_state_eligible(const llama_mnemo_kv_state &) { return false; }
    static void register_global_handler(ggml_custom_op_t) {}

    explicit llama_mnemo_kv_vk(llama_mnemo_kv_state *) {}
    ~llama_mnemo_kv_vk() = default;

    bool is_gpu_active() const { return false; }
    void sync_gpu_to_cpu() {}
    void sync_gpu_to_cpu_layer(int32_t) {}
    void on_cpu_step(int32_t) {}
    void on_reset() {}
    void on_truncate(int32_t) {}
    void on_state_load() {}
};
#endif

struct llama_mnemo_kv_state {
    mnemo_kv_handle_t * handle = nullptr;
    int32_t num_layers = 0;
    int32_t num_q_heads = 0;
    int32_t num_kv_heads = 0;
    int32_t head_dim = 0;
    int32_t max_seq_len = 0;
    int32_t dense_threshold = 2048;
    float   ram_fraction = 0.20f;
    float   budget_frac = 0.125f;
    float   quest_alpha = 0.25f;
    int32_t cofetch = 1;
    int32_t cross_step_pf = 1;
    int32_t kv_quant_mode = MNEMO_KV_QUANT_FP16;
    float   adaptive_top_p = 0.0f;
    float   min_budget_frac = 0.04f;
    int32_t step_reuse = 1;
    int32_t max_budget_pages = 0;
    int32_t min_budget_pages = 0;
    int32_t max_ram_pages = 0;
    int32_t hier_quest = 1;
    float   reuse_cos = 0.0f;
    float   reuse_min_cos = 0.0f;
    float   coverage_target = 0.0f;
    int32_t expand_max_pages = 0;
    int32_t enable_hadamard = 0;
    float   page_frac = 0.0f;
    std::string slab_path;
    bool    owns_slab = false;
    uint64_t decode_steps = 0;
    double   last_total_attend_ms = 0.0;
    double   last_total_io_ms = 0.0;
    double   decode_attend_ms = 0.0;
    double   decode_io_ms = 0.0;
    int32_t  cur_pos0 = -1;
    int32_t  cur_n_tokens = 0;
    std::vector<llama_mnemo_kv_layer_ud> layer_uds;
    std::unique_ptr<llama_mnemo_kv_vk> vk_gpu;
};
