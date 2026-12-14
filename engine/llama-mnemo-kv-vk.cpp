#include "llama-mnemo-kv-vk.h"
#include "llama-impl.h"
#include "ggml-vulkan.h"
#include "mnemo_kv_vk/mnemo_kv_shaders.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

// Must match ggml/src/ggml-impl.h: struct ggml_custom_op_params
struct mnemo_ggml_custom_op_params {
    ggml_custom_op_t fun;
    int              n_tasks;
    void           * userdata;
};

static_assert(sizeof(mnemo_ggml_custom_op_params) <= GGML_MAX_OP_PARAMS, "custom op params size");

constexpr uint32_t kD           = 128u;
constexpr uint32_t kNQ          = 32u;
constexpr uint32_t kNKV         = 2u;
constexpr uint32_t kPT          = 32u;
constexpr uint32_t kKRowBytes   = 136u;
constexpr uint32_t kChunkWords  = 3328u;
constexpr uint32_t kChunkBytes  = kChunkWords * 4u; // 13312 B
constexpr uint32_t kMaxSel      = 256u;
constexpr uint32_t kMaxChunks   = (kMaxSel + 1u + 3u) / 4u; // 65
constexpr uint32_t kMaxPagesCap = 4096u;
constexpr uint32_t kMmSlots     = 513u; // 512 closed-page ring + slot 512 active tail
constexpr uint32_t kMmWordsSlot = 256u; // 128 words min (256 fp16) + 128 words max (256 fp16)
constexpr uint32_t kSinkPages   = 2u;
constexpr uint32_t kRecentPages = 4u;

struct LayerStateGpu {
    uint32_t do_quest;
    uint32_t n_selected;
    uint32_t n_promote;
    uint32_t reuse_countdown;
    int32_t  last_prior_complete;
    uint32_t vram_next;
    uint32_t last_q_valid;
    uint32_t pad0;
};
static_assert(sizeof(LayerStateGpu) == 32, "LayerStateGpu size mismatch");

struct PcPrep {
    uint32_t layer;
    uint32_t pos0;
    uint32_t max_pages;
    uint32_t host_stride_words;
    uint32_t q_off;
    uint32_t k_off;
    uint32_t v_off;
    uint32_t use_hadamard;
    uint32_t budget_pages;
    uint32_t dense_thresh;
    uint32_t step_reuse;
    float    reuse_cos;
    float    reuse_min_cos;
};

struct PcScore {
    uint32_t layer;
    uint32_t num_complete;
    uint32_t max_pages;
    float    inv_sqrt_d;
    float    alpha;
};

struct PcSoft1 {
    uint32_t layer;
    uint32_t num_complete;
};

struct PcSoft2 {
    uint32_t layer;
    uint32_t num_complete;
    uint32_t n_wgs;
};

struct PcSelect1 {
    uint32_t layer;
    uint32_t num_complete;
    uint32_t max_pages;
    uint32_t n_vram_slots;
    uint32_t max_sel;
    uint32_t sink_pages;
    uint32_t recent_pages;
    uint32_t budget_pages;
    uint32_t min_budget_pages;
    uint32_t expand_max_pages;
    uint32_t cofetch;
    uint32_t n_wgs;
    float    adapt_top_p;
    float    cov_target;
};

struct PcExpScore {
    uint32_t layer;
};

struct PcSelect2 {
    uint32_t layer;
    uint32_t num_complete;
    uint32_t max_pages;
    uint32_t n_vram_slots;
    uint32_t max_sel;
    uint32_t cofetch;
    float    cov_target;
};

struct PcPromote {
    uint32_t layer;
    uint32_t max_pages;
    uint32_t n_vram_slots;
    uint32_t host_stride_words;
};

struct PcAttn {
    uint32_t layer;
    uint32_t tail_tokens;
    uint32_t n_vram_slots;
    uint32_t max_sel;
    uint32_t max_chunks;
    float    kq_scale;
};

struct PcReduce {
    uint32_t layer;
    uint32_t out_off;
    uint32_t max_chunks;
    uint32_t use_hadamard;
};

struct VkBuf {
    VkBuffer       buf    = VK_NULL_HANDLE;
    VkDeviceMemory mem    = VK_NULL_HANDLE;
    void         * mapped = nullptr;
    VkDeviceSize   size   = 0;
};

struct VkPipe {
    VkDescriptorSetLayout dsl  = VK_NULL_HANDLE;
    VkPipelineLayout      pl   = VK_NULL_HANDLE;
    VkPipeline            pipe = VK_NULL_HANDLE;
};

struct PrepDsEntry {
    VkBuffer        q = VK_NULL_HANDLE;
    VkBuffer        k = VK_NULL_HANDLE;
    VkBuffer        v = VK_NULL_HANDLE;
    VkDescriptorSet ds = VK_NULL_HANDLE;
};

struct ReduceDsEntry {
    VkBuffer        out = VK_NULL_HANDLE;
    VkDescriptorSet ds  = VK_NULL_HANDLE;
};

static ggml_custom_op_t g_expected_mnemo_fun = nullptr;

static bool mnemo_vk_supports_cb(const ggml_tensor * op, size_t device_idx, void *) {
    if (!op || op->op != GGML_OP_CUSTOM || !g_expected_mnemo_fun) return false;
    mnemo_ggml_custom_op_params p{};
    std::memcpy(&p, op->op_params, sizeof(p));
    if (p.fun != g_expected_mnemo_fun || !p.userdata) return false;
    const auto * ud = static_cast<const llama_mnemo_kv_layer_ud *>(p.userdata);
    if (!ud->state || !ud->state->vk_gpu) return false;
    return ud->state->vk_gpu->supports_op(op, device_idx);
}

static bool mnemo_vk_compute_cb(ggml_tensor * node, const ggml_vk_custom_op_ctx * cop, void *) {
    if (!node || node->op != GGML_OP_CUSTOM || !cop || !g_expected_mnemo_fun) return false;
    mnemo_ggml_custom_op_params p{};
    std::memcpy(&p, node->op_params, sizeof(p));
    if (p.fun != g_expected_mnemo_fun || !p.userdata) return false;
    auto * ud = static_cast<llama_mnemo_kv_layer_ud *>(p.userdata);
    if (!ud->state || !ud->state->vk_gpu) return false;
    return ud->state->vk_gpu->compute_op(node, cop);
}

static int32_t find_mem_type(
    const VkPhysicalDeviceMemoryProperties & mp,
    uint32_t type_bits,
    VkMemoryPropertyFlags req
) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

static void cmd_compute_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
}

static void cmd_indirect_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
}

static void cmd_transfer_to_compute_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
}

} // namespace

struct llama_mnemo_kv_vk::Impl {
    llama_mnemo_kv_state * st = nullptr;
    uint32_t num_layers = 0;
    uint32_t max_pages  = 0;
    uint32_t n_vram_slots = 384u;
    size_t   chunk_disk_bytes = 0;
    uint32_t host_stride_words = 0;
    size_t   est_vram_bytes = 0;

    bool     initialized = false;
    bool     init_failed = false;
    size_t   dev_idx = 0;

    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice         dev  = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props{};

    // Host-coherent cached buffers (zero-copy shared with CPU MnemoKVEngine!)
    VkBuf host_store;
    VkBuf host_tail;
    VkBuf host_mm;
    VkBuf host_stage_q8; // [num_layers][2 (mid/rad)][2 kvh][max_pages][136 B]

    // Device-local VRAM buffers
    VkBuf vram_store;
    VkBuf vram_tail;
    VkBuf vram_tail_mm;
    VkBuf vram_qmid;
    VkBuf vram_qrad;
    VkBuf last_q;
    VkBuf q_had;
    VkBuf q_logits;
    VkBuf q_max_ord;
    VkBuf wg_sum;
    VkBuf gs_buf;
    VkBuf gmax_buf;
    VkBuf wg_t1v;
    VkBuf wg_t1i;
    VkBuf sel_scratch;
    VkBuf indirect_buf;
    VkBuf state_buf;
    VkBuf page_to_vram;
    VkBuf vram_owner;
    VkBuf sel_slots;
    VkBuf prom_list;
    VkBuf part;

    VkPipe pipe_prep;
    VkPipe pipe_score;
    VkPipe pipe_soft1;
    VkPipe pipe_soft2;
    VkPipe pipe_select1;
    VkPipe pipe_exp_score;
    VkPipe pipe_select2;
    VkPipe pipe_promote;
    VkPipe pipe_attn;
    VkPipe pipe_reduce;

    VkDescriptorPool static_pool = VK_NULL_HANDLE;
    VkDescriptorPool io_pool     = VK_NULL_HANDLE;
    VkDescriptorSet  ds_score    = VK_NULL_HANDLE;
    VkDescriptorSet  ds_soft1    = VK_NULL_HANDLE;
    VkDescriptorSet  ds_soft2    = VK_NULL_HANDLE;
    VkDescriptorSet  ds_select1  = VK_NULL_HANDLE;
    VkDescriptorSet  ds_exp_sc   = VK_NULL_HANDLE;
    VkDescriptorSet  ds_select2  = VK_NULL_HANDLE;
    VkDescriptorSet  ds_promote  = VK_NULL_HANDLE;
    VkDescriptorSet  ds_attn     = VK_NULL_HANDLE;

    std::vector<PrepDsEntry>   prep_cache;
    std::vector<ReduceDsEntry> reduce_cache;

    // CPU <-> GPU coherence tracking
    std::mutex           sync_mtx;
    bool                 gpu_active = false;
    std::vector<int32_t> gpu_start_page;
    std::vector<int32_t> gpu_last_pos;
    std::vector<int32_t> gpu_synced_complete;
    std::vector<uint8_t> gpu_need_sync;
    std::vector<uint8_t> gpu_need_cache_inv;
    std::vector<uint16_t> sync_min_tmp;
    std::vector<uint16_t> sync_max_tmp;

    uint64_t gpu_decode_steps = 0;

    // Optional per-shader GPU timestamp profiler (LLAMA_MNEMO_KV_VK_PROF=1, 0 overhead when off)
    bool        vk_prof = false;
    double      ts_ns_per_tick = 1.0;
    VkQueryPool qpool = VK_NULL_HANDLE;
    bool        qpool_has_prev = false;
    double      prof_ms[6]{};
    uint64_t    prof_steps = 0;

    explicit Impl(llama_mnemo_kv_state * s) : st(s) {
        num_layers = static_cast<uint32_t>(s->num_layers);
        max_pages  = static_cast<uint32_t>((s->max_seq_len + static_cast<int32_t>(kPT) - 1) / static_cast<int32_t>(kPT));
        const char * env_slots = std::getenv("LLAMA_MNEMO_KV_GPU_SLOTS");
        if (env_slots && env_slots[0]) {
            int v = std::atoi(env_slots);
            n_vram_slots = static_cast<uint32_t>(std::clamp(v, 256, 512));
        } else {
            n_vram_slots = std::min<uint32_t>(512u, std::max<uint32_t>(256u, max_pages));
        }
        const char * env_prof = std::getenv("LLAMA_MNEMO_KV_VK_PROF");
        vk_prof = (env_prof && std::atoi(env_prof) != 0);
        chunk_disk_bytes = mnemo_kv_chunk_disk_bytes(s->handle);
        host_stride_words = static_cast<uint32_t>(chunk_disk_bytes / 4u);

        // Estimate VRAM footprint for free-VRAM precheck
        const size_t store_b = static_cast<size_t>(num_layers) * n_vram_slots * kChunkBytes;
        const size_t quest_b = static_cast<size_t>(num_layers) * kNKV * max_pages * kKRowBytes * 2u;
        est_vram_bytes = store_b + quest_b + (4u << 20);

        gpu_start_page.assign(num_layers, -1);
        gpu_last_pos.assign(num_layers, -1);
        gpu_synced_complete.assign(num_layers, 0);
        gpu_need_sync.assign(num_layers, 1);
        gpu_need_cache_inv.assign(num_layers, 1);
    }

    ~Impl() {
        cleanup_vulkan();
    }

    bool create_buf(VkBuf & b, VkDeviceSize sz, VkMemoryPropertyFlags mem_flags, bool map_mem, VkBufferUsageFlags extra_usage = 0) {
        b.size = sz;
        VkBufferCreateInfo bci{};
        bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size        = sz;
        bci.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                          VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                          extra_usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bci, nullptr, &b.buf) != VK_SUCCESS) {
            return false;
        }
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, b.buf, &mr);
        int32_t mt = find_mem_type(mem_props, mr.memoryTypeBits, mem_flags);
        if (mt < 0) {
            vkDestroyBuffer(dev, b.buf, nullptr);
            b.buf = VK_NULL_HANDLE;
            return false;
        }
        VkMemoryAllocateInfo mai{};
        mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize  = mr.size;
        mai.memoryTypeIndex = static_cast<uint32_t>(mt);
        if (vkAllocateMemory(dev, &mai, nullptr, &b.mem) != VK_SUCCESS) {
            vkDestroyBuffer(dev, b.buf, nullptr);
            b.buf = VK_NULL_HANDLE;
            return false;
        }
        if (vkBindBufferMemory(dev, b.buf, b.mem, 0) != VK_SUCCESS) {
            vkFreeMemory(dev, b.mem, nullptr);
            vkDestroyBuffer(dev, b.buf, nullptr);
            b.mem = VK_NULL_HANDLE;
            b.buf = VK_NULL_HANDLE;
            return false;
        }
        if (map_mem) {
            if (vkMapMemory(dev, b.mem, 0, sz, 0, &b.mapped) != VK_SUCCESS) {
                vkFreeMemory(dev, b.mem, nullptr);
                vkDestroyBuffer(dev, b.buf, nullptr);
                b.mem = VK_NULL_HANDLE;
                b.buf = VK_NULL_HANDLE;
                return false;
            }
        }
        return true;
    }

    void destroy_buf(VkBuf & b) {
        if (dev == VK_NULL_HANDLE) return;
        if (b.mapped) {
            vkUnmapMemory(dev, b.mem);
            b.mapped = nullptr;
        }
        if (b.buf != VK_NULL_HANDLE) {
            vkDestroyBuffer(dev, b.buf, nullptr);
            b.buf = VK_NULL_HANDLE;
        }
        if (b.mem != VK_NULL_HANDLE) {
            vkFreeMemory(dev, b.mem, nullptr);
            b.mem = VK_NULL_HANDLE;
        }
        b.size = 0;
    }

    bool create_pipe(VkPipe & p, const uint32_t * spv, size_t spv_bytes, uint32_t n_bindings, uint32_t pc_bytes) {
        std::vector<VkDescriptorSetLayoutBinding> binds(n_bindings);
        for (uint32_t i = 0; i < n_bindings; ++i) {
            binds[i].binding         = i;
            binds[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binds[i].descriptorCount = 1;
            binds[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dci{};
        dci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dci.bindingCount = n_bindings;
        dci.pBindings    = binds.data();
        if (vkCreateDescriptorSetLayout(dev, &dci, nullptr, &p.dsl) != VK_SUCCESS) return false;

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset     = 0;
        pcr.size       = pc_bytes;

        VkPipelineLayoutCreateInfo lci{};
        lci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        lci.setLayoutCount         = 1;
        lci.pSetLayouts            = &p.dsl;
        lci.pushConstantRangeCount = 1;
        lci.pPushConstantRanges    = &pcr;
        if (vkCreatePipelineLayout(dev, &lci, nullptr, &p.pl) != VK_SUCCESS) return false;

        VkShaderModuleCreateInfo sci{};
        sci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        sci.codeSize = spv_bytes;
        sci.pCode    = spv;
        VkShaderModule sm = VK_NULL_HANDLE;
        if (vkCreateShaderModule(dev, &sci, nullptr, &sm) != VK_SUCCESS) return false;

        VkComputePipelineCreateInfo pci{};
        pci.sType        = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pci.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pci.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
        pci.stage.module = sm;
        pci.stage.pName  = "main";
        pci.layout       = p.pl;
        VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pci, nullptr, &p.pipe);
        vkDestroyShaderModule(dev, sm, nullptr);
        return r == VK_SUCCESS;
    }

    void destroy_pipe(VkPipe & p) {
        if (dev == VK_NULL_HANDLE) return;
        if (p.pipe != VK_NULL_HANDLE) { vkDestroyPipeline(dev, p.pipe, nullptr); p.pipe = VK_NULL_HANDLE; }
        if (p.pl   != VK_NULL_HANDLE) { vkDestroyPipelineLayout(dev, p.pl, nullptr); p.pl = VK_NULL_HANDLE; }
        if (p.dsl  != VK_NULL_HANDLE) { vkDestroyDescriptorSetLayout(dev, p.dsl, nullptr); p.dsl = VK_NULL_HANDLE; }
    }

    void write_ds(VkDescriptorSet ds, const std::vector<VkBuffer> & bufs) {
        std::vector<VkDescriptorBufferInfo> infos(bufs.size());
        std::vector<VkWriteDescriptorSet>   writes(bufs.size());
        for (size_t i = 0; i < bufs.size(); ++i) {
            infos[i] = { bufs[i], 0, VK_WHOLE_SIZE };
            writes[i] = {};
            writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet          = ds;
            writes[i].dstBinding      = static_cast<uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo     = &infos[i];
        }
        vkUpdateDescriptorSets(dev, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }

    VkDescriptorSet get_prep_ds(VkBuffer q, VkBuffer k, VkBuffer v) {
        for (const auto & e : prep_cache) {
            if (e.q == q && e.k == k && e.v == v) return e.ds;
        }
        if (prep_cache.size() + reduce_cache.size() >= 2000) return VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo ai{};
        ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool     = io_pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts        = &pipe_prep.dsl;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        if (vkAllocateDescriptorSets(dev, &ai, &ds) != VK_SUCCESS) return VK_NULL_HANDLE;
        write_ds(ds, {
            q, k, v,
            q_had.buf, vram_tail.buf, host_tail.buf, host_store.buf, host_mm.buf,
            vram_qmid.buf, vram_qrad.buf, last_q.buf, state_buf.buf, q_max_ord.buf,
            vram_tail_mm.buf, indirect_buf.buf
        });
        prep_cache.push_back({ q, k, v, ds });
        return ds;
    }

    VkDescriptorSet get_reduce_ds(VkBuffer out) {
        for (const auto & e : reduce_cache) {
            if (e.out == out) return e.ds;
        }
        if (prep_cache.size() + reduce_cache.size() >= 2000) return VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo ai{};
        ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool     = io_pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts        = &pipe_reduce.dsl;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        if (vkAllocateDescriptorSets(dev, &ai, &ds) != VK_SUCCESS) return VK_NULL_HANDLE;
        write_ds(ds, { part.buf, out, state_buf.buf });
        reduce_cache.push_back({ out, ds });
        return ds;
    }

    bool init_vulkan(const ggml_vk_custom_op_ctx * cop) {
        if (initialized) return true;
        if (init_failed) return false;
        if (!cop || !cop->device || !cop->physical_device) {
            init_failed = true;
            return false;
        }
        if (chunk_disk_bytes < kChunkBytes || (chunk_disk_bytes % 4u) != 0) {
            LLAMA_LOG_WARN("[mnemo-kv-vk C4] unexpected chunk_disk_bytes=%zu\n", chunk_disk_bytes);
            init_failed = true;
            return false;
        }

        phys    = static_cast<VkPhysicalDevice>(cop->physical_device);
        dev     = static_cast<VkDevice>(cop->device);
        dev_idx = cop->device_idx;
        vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

        const VkMemoryPropertyFlags host_cached =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        const VkMemoryPropertyFlags host_coh =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const VkMemoryPropertyFlags dev_local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

        const VkDeviceSize layer_host_bytes = static_cast<VkDeviceSize>(max_pages) * chunk_disk_bytes;
        const VkDeviceSize host_store_bytes = static_cast<VkDeviceSize>(num_layers) * layer_host_bytes;
        const VkDeviceSize host_tail_bytes  = static_cast<VkDeviceSize>(num_layers) * chunk_disk_bytes;
        const VkDeviceSize host_mm_bytes    = static_cast<VkDeviceSize>(num_layers) * kMmSlots * kMmWordsSlot * 4u;
        const VkDeviceSize q8_layer_bytes   = static_cast<VkDeviceSize>(kNKV) * max_pages * kKRowBytes;
        const VkDeviceSize host_q8_bytes    = static_cast<VkDeviceSize>(num_layers) * q8_layer_bytes * 2u;

        bool ok = true;
        ok = ok && create_buf(host_store, host_store_bytes, host_cached, true);
        ok = ok && create_buf(host_tail,  host_tail_bytes,  host_cached, true);
        ok = ok && create_buf(host_mm,    host_mm_bytes,    host_cached, true);
        if (ok) {
            if (!create_buf(host_stage_q8, host_q8_bytes, host_cached, true)) {
                ok = create_buf(host_stage_q8, host_q8_bytes, host_coh, true);
            }
        }

        const VkDeviceSize vram_store_bytes   = static_cast<VkDeviceSize>(num_layers) * n_vram_slots * kChunkBytes;
        const VkDeviceSize vram_tail_bytes    = static_cast<VkDeviceSize>(num_layers) * kChunkBytes;
        const VkDeviceSize vram_tail_mm_bytes = static_cast<VkDeviceSize>(num_layers) * kMmWordsSlot * 4u;
        const VkDeviceSize vram_q_bytes       = static_cast<VkDeviceSize>(num_layers) * q8_layer_bytes;
        const VkDeviceSize last_q_bytes     = static_cast<VkDeviceSize>(num_layers) * kNQ * kD * sizeof(float);
        const VkDeviceSize q_had_bytes      = static_cast<VkDeviceSize>(kNQ) * kD * sizeof(float);
        const VkDeviceSize q_logits_bytes   = static_cast<VkDeviceSize>(kNQ) * max_pages * sizeof(float);
        const VkDeviceSize q_max_bytes      = static_cast<VkDeviceSize>(kNQ) * sizeof(uint32_t);
        const VkDeviceSize max_soft_wgs     = (max_pages + 63u) / 64u;
        const VkDeviceSize wg_sum_bytes     = max_soft_wgs * kNQ * sizeof(float);
        const VkDeviceSize gs_bytes         = static_cast<VkDeviceSize>(max_pages) * sizeof(float);
        const VkDeviceSize wg_t1_bytes      = max_soft_wgs * kNQ * sizeof(uint32_t);
        const VkDeviceSize state_bytes      = static_cast<VkDeviceSize>(num_layers) * sizeof(LayerStateGpu);
        const VkDeviceSize p2v_bytes        = static_cast<VkDeviceSize>(num_layers) * max_pages * sizeof(int32_t);
        const VkDeviceSize vo_bytes         = static_cast<VkDeviceSize>(num_layers) * n_vram_slots * sizeof(int32_t);
        const VkDeviceSize sel_bytes        = static_cast<VkDeviceSize>(num_layers) * kMaxSel * sizeof(uint32_t);
        const VkDeviceSize prom_bytes       = static_cast<VkDeviceSize>(kMaxSel) * 2u * sizeof(uint32_t);
        const VkDeviceSize part_bytes       = static_cast<VkDeviceSize>(kNKV) * kMaxChunks * 16u * (2u + kD) * sizeof(float);

        ok = ok && create_buf(vram_store,   vram_store_bytes,   dev_local, false);
        ok = ok && create_buf(vram_tail,    vram_tail_bytes,    dev_local, false);
        ok = ok && create_buf(vram_tail_mm, vram_tail_mm_bytes, dev_local, false);
        ok = ok && create_buf(vram_qmid,    vram_q_bytes,       dev_local, false);
        ok = ok && create_buf(vram_qrad,    vram_q_bytes,     dev_local, false);
        ok = ok && create_buf(last_q,       last_q_bytes,     dev_local, false);
        ok = ok && create_buf(q_had,        q_had_bytes,        dev_local, false);
        ok = ok && create_buf(q_logits,     q_logits_bytes,     dev_local, false);
        ok = ok && create_buf(q_max_ord,    q_max_bytes,        dev_local, false);
        ok = ok && create_buf(wg_sum,       wg_sum_bytes,       dev_local, false);
        ok = ok && create_buf(gs_buf,       gs_bytes,           dev_local, false);
        ok = ok && create_buf(gmax_buf,     gs_bytes,           dev_local, false);
        ok = ok && create_buf(wg_t1v,       wg_t1_bytes,        dev_local, false);
        ok = ok && create_buf(wg_t1i,       wg_t1_bytes,        dev_local, false);
        ok = ok && create_buf(sel_scratch,  4096u,              dev_local, false);
        ok = ok && create_buf(indirect_buf, 128u,               dev_local, false, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
        ok = ok && create_buf(state_buf,    state_bytes,        dev_local, false);
        ok = ok && create_buf(page_to_vram, p2v_bytes,        dev_local, false);
        ok = ok && create_buf(vram_owner,   vo_bytes,         dev_local, false);
        ok = ok && create_buf(sel_slots,    sel_bytes,        dev_local, false);
        ok = ok && create_buf(prom_list,    prom_bytes,       dev_local, false);
        ok = ok && create_buf(part,         part_bytes,       dev_local, false);

        ok = ok && create_pipe(pipe_prep,      mnemo_kv_vk_spv::mnemo_prep_append_spv,     mnemo_kv_vk_spv::mnemo_prep_append_spv_bytes,     15, sizeof(PcPrep));
        ok = ok && create_pipe(pipe_score,     mnemo_kv_vk_spv::mnemo_quest_score_spv,     mnemo_kv_vk_spv::mnemo_quest_score_spv_bytes,      6, sizeof(PcScore));
        ok = ok && create_pipe(pipe_soft1,     mnemo_kv_vk_spv::mnemo_quest_softmax1_spv,  mnemo_kv_vk_spv::mnemo_quest_softmax1_spv_bytes,   4, sizeof(PcSoft1));
        ok = ok && create_pipe(pipe_soft2,     mnemo_kv_vk_spv::mnemo_quest_softmax2_spv,  mnemo_kv_vk_spv::mnemo_quest_softmax2_spv_bytes,   7, sizeof(PcSoft2));
        ok = ok && create_pipe(pipe_select1,   mnemo_kv_vk_spv::mnemo_quest_select1_spv,   mnemo_kv_vk_spv::mnemo_quest_select1_spv_bytes,    7, sizeof(PcSelect1));
        ok = ok && create_pipe(pipe_exp_score, mnemo_kv_vk_spv::mnemo_quest_exp_score_spv, mnemo_kv_vk_spv::mnemo_quest_exp_score_spv_bytes,  4, sizeof(PcExpScore));
        ok = ok && create_pipe(pipe_select2,   mnemo_kv_vk_spv::mnemo_quest_select2_spv,   mnemo_kv_vk_spv::mnemo_quest_select2_spv_bytes,    9, sizeof(PcSelect2));
        ok = ok && create_pipe(pipe_promote,   mnemo_kv_vk_spv::mnemo_promote_spv,         mnemo_kv_vk_spv::mnemo_promote_spv_bytes,          4, sizeof(PcPromote));
        ok = ok && create_pipe(pipe_attn,      mnemo_kv_vk_spv::mnemo_paged_attn_spv,      mnemo_kv_vk_spv::mnemo_paged_attn_spv_bytes,       6, sizeof(PcAttn));
        ok = ok && create_pipe(pipe_reduce,    mnemo_kv_vk_spv::mnemo_paged_reduce_spv,    mnemo_kv_vk_spv::mnemo_paged_reduce_spv_bytes,     3, sizeof(PcReduce));

        if (ok) {
            VkDescriptorPoolSize ps{};
            ps.type            = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ps.descriptorCount = 128;
            VkDescriptorPoolCreateInfo pci{};
            pci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            pci.maxSets       = 16;
            pci.poolSizeCount = 1;
            pci.pPoolSizes    = &ps;
            ok = (vkCreateDescriptorPool(dev, &pci, nullptr, &static_pool) == VK_SUCCESS);

            VkDescriptorPoolSize ps2{};
            ps2.type            = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ps2.descriptorCount = 2048 * 15;
            VkDescriptorPoolCreateInfo pci2{};
            pci2.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            pci2.maxSets       = 2048;
            pci2.poolSizeCount = 1;
            pci2.pPoolSizes    = &ps2;
            ok = ok && (vkCreateDescriptorPool(dev, &pci2, nullptr, &io_pool) == VK_SUCCESS);
        }

        if (ok) {
            VkDescriptorSetLayout dsls[8] = {
                pipe_score.dsl, pipe_soft1.dsl, pipe_soft2.dsl,
                pipe_select1.dsl, pipe_exp_score.dsl, pipe_select2.dsl,
                pipe_promote.dsl, pipe_attn.dsl
            };
            VkDescriptorSet sets[8]{};
            VkDescriptorSetAllocateInfo ai{};
            ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            ai.descriptorPool     = static_pool;
            ai.descriptorSetCount = 8;
            ai.pSetLayouts        = dsls;
            ok = (vkAllocateDescriptorSets(dev, &ai, sets) == VK_SUCCESS);
            if (ok) {
                ds_score   = sets[0];
                ds_soft1   = sets[1];
                ds_soft2   = sets[2];
                ds_select1 = sets[3];
                ds_exp_sc  = sets[4];
                ds_select2 = sets[5];
                ds_promote = sets[6];
                ds_attn    = sets[7];
                write_ds(ds_score,   { q_had.buf, vram_qmid.buf, vram_qrad.buf, q_logits.buf, q_max_ord.buf, state_buf.buf });
                write_ds(ds_soft1,   { q_logits.buf, q_max_ord.buf, wg_sum.buf, state_buf.buf });
                write_ds(ds_soft2,   { q_logits.buf, wg_sum.buf, gs_buf.buf, gmax_buf.buf, wg_t1v.buf, wg_t1i.buf, state_buf.buf });
                write_ds(ds_select1, { q_logits.buf, gs_buf.buf, wg_t1v.buf, wg_t1i.buf, state_buf.buf, sel_scratch.buf, indirect_buf.buf });
                write_ds(ds_exp_sc,  { q_logits.buf, gs_buf.buf, sel_scratch.buf, state_buf.buf });
                write_ds(ds_select2, { q_logits.buf, gs_buf.buf, sel_scratch.buf, state_buf.buf, page_to_vram.buf, vram_owner.buf, sel_slots.buf, prom_list.buf, indirect_buf.buf });
                write_ds(ds_promote, { host_store.buf, vram_store.buf, prom_list.buf, state_buf.buf });
                write_ds(ds_attn,    { vram_store.buf, vram_tail.buf, q_had.buf, sel_slots.buf, part.buf, state_buf.buf });
            }
        }

        if (!ok) {
            LLAMA_LOG_ERROR("[mnemo-kv-vk C4] Vulkan resource creation failed; disabling GPU sparse attention\n");
            cleanup_vulkan();
            init_failed = true;
            return false;
        }

        std::memset(host_tail.mapped, 0, static_cast<size_t>(host_tail_bytes));
        std::memset(host_mm.mapped,   0, static_cast<size_t>(host_mm_bytes));

        const int bind_rc = mnemo_kv_bind_external_slab(
            st->handle,
            host_store.mapped, static_cast<size_t>(layer_host_bytes),
            host_tail.mapped,  chunk_disk_bytes);
        if (bind_rc != 0) {
            LLAMA_LOG_ERROR("[mnemo-kv-vk C4] mnemo_kv_bind_external_slab failed rc=%d\n", bind_rc);
            cleanup_vulkan();
            init_failed = true;
            return false;
        }

        initialized = true;
        if (vk_prof) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(phys, &props);
            ts_ns_per_tick = static_cast<double>(props.limits.timestampPeriod);
            VkQueryPoolCreateInfo qci{};
            qci.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qci.queryType  = VK_QUERY_TYPE_TIMESTAMP;
            qci.queryCount = num_layers * 7u;
            if (vkCreateQueryPool(dev, &qci, nullptr, &qpool) != VK_SUCCESS) {
                qpool = VK_NULL_HANDLE;
                vk_prof = false;
            }
        }
        const double vram_tot_mib = static_cast<double>(
            vram_store_bytes + vram_tail_bytes + 2 * vram_q_bytes + last_q_bytes +
            q_had_bytes + q_logits_bytes + q_max_bytes + state_bytes +
            p2v_bytes + vo_bytes + sel_bytes + prom_bytes + part_bytes) / (1024.0 * 1024.0);
        const double store_mib = static_cast<double>(vram_store_bytes) / (1024.0 * 1024.0);
        const double quest_mib = static_cast<double>(2 * vram_q_bytes) / (1024.0 * 1024.0);
        const double host_mib  = static_cast<double>(host_store_bytes) / (1024.0 * 1024.0);
        std::fprintf(stderr,
            "[mnemo-kv-vk C4] ACTIVE on Vulkan%zu: %uL %uQ/%uKV d=%u maxP=%u vram_slots=%u | VRAM=%.1fMiB (store=%.1f quest=%.1f) | HostStore=%.1fMiB (zero-copy shared)\n",
            dev_idx, num_layers, kNQ, kNKV, kD, max_pages, n_vram_slots,
            vram_tot_mib, store_mib, quest_mib, host_mib);
        std::fflush(stderr);
        return true;
    }

    void cleanup_vulkan() {
        if (dev != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(dev);
            prep_cache.clear();
            reduce_cache.clear();
            if (qpool       != VK_NULL_HANDLE) { vkDestroyQueryPool(dev, qpool, nullptr);           qpool = VK_NULL_HANDLE; }
            if (io_pool     != VK_NULL_HANDLE) { vkDestroyDescriptorPool(dev, io_pool, nullptr);     io_pool = VK_NULL_HANDLE; }
            if (static_pool != VK_NULL_HANDLE) { vkDestroyDescriptorPool(dev, static_pool, nullptr); static_pool = VK_NULL_HANDLE; }
            destroy_pipe(pipe_reduce);
            destroy_pipe(pipe_attn);
            destroy_pipe(pipe_promote);
            destroy_pipe(pipe_select2);
            destroy_pipe(pipe_exp_score);
            destroy_pipe(pipe_select1);
            destroy_pipe(pipe_soft2);
            destroy_pipe(pipe_soft1);
            destroy_pipe(pipe_score);
            destroy_pipe(pipe_prep);
            destroy_buf(part);
            destroy_buf(prom_list);
            destroy_buf(sel_slots);
            destroy_buf(vram_owner);
            destroy_buf(page_to_vram);
            destroy_buf(state_buf);
            destroy_buf(indirect_buf);
            destroy_buf(sel_scratch);
            destroy_buf(wg_t1i);
            destroy_buf(wg_t1v);
            destroy_buf(gmax_buf);
            destroy_buf(gs_buf);
            destroy_buf(wg_sum);
            destroy_buf(q_max_ord);
            destroy_buf(q_logits);
            destroy_buf(q_had);
            destroy_buf(last_q);
            destroy_buf(vram_qrad);
            destroy_buf(vram_qmid);
            destroy_buf(vram_tail_mm);
            destroy_buf(vram_tail);
            destroy_buf(vram_store);
            destroy_buf(host_stage_q8);
            destroy_buf(host_mm);
            destroy_buf(host_tail);
            destroy_buf(host_store);
            dev = VK_NULL_HANDLE;
            phys = VK_NULL_HANDLE;
        }
        initialized = false;
    }

    void drain_layer_minmax_range(uint32_t layer, int32_t p_start, int32_t p_end_inclusive, int32_t new_seq_len) {
        if (!host_mm.mapped || p_end_inclusive < p_start) return;
        const int32_t p_count    = p_end_inclusive - p_start + 1;
        const int32_t n_complete = new_seq_len / static_cast<int32_t>(kPT);
        const size_t  elems_page = static_cast<size_t>(kNKV) * kD; // 256 uint16
        sync_min_tmp.resize(static_cast<size_t>(p_count) * elems_page);
        sync_max_tmp.resize(static_cast<size_t>(p_count) * elems_page);

        const uint16_t * mm_layer = static_cast<const uint16_t *>(host_mm.mapped) +
            static_cast<size_t>(layer) * kMmSlots * (kMmWordsSlot * 2u);
        for (int32_t i = 0; i < p_count; ++i) {
            const int32_t p = p_start + i;
            const uint32_t slot = (p < n_complete) ? (static_cast<uint32_t>(p) & 511u) : 512u;
            const uint16_t * src = mm_layer + static_cast<size_t>(slot) * (kMmWordsSlot * 2u);
            std::memcpy(sync_min_tmp.data() + static_cast<size_t>(i) * elems_page, src,              elems_page * sizeof(uint16_t));
            std::memcpy(sync_max_tmp.data() + static_cast<size_t>(i) * elems_page, src + elems_page, elems_page * sizeof(uint16_t));
        }
        mnemo_kv_sync_from_gpu(
            st->handle,
            static_cast<int32_t>(layer),
            new_seq_len,
            p_start,
            p_count,
            sync_min_tmp.data(),
            sync_max_tmp.data());
    }

    void sync_gpu_to_cpu_layer_locked(uint32_t L) {
        if (!initialized || !st || !st->handle || L >= num_layers) return;
        if (gpu_last_pos[L] < 0) return;
        const int32_t new_seq_len = gpu_last_pos[L] + 1;
        const int32_t end_page    = gpu_last_pos[L] / static_cast<int32_t>(kPT);
        const int32_t p_start     = std::max<int32_t>(0, gpu_start_page[L]);
        drain_layer_minmax_range(L, p_start, end_page, new_seq_len);
        gpu_synced_complete[L] = new_seq_len / static_cast<int32_t>(kPT);
        gpu_need_sync[L]       = 1;
        gpu_start_page[L]      = -1;
        gpu_last_pos[L]        = -1;
    }

    void sync_gpu_to_cpu_locked() {
        if (!gpu_active || !initialized || !st || !st->handle) return;
        for (uint32_t L = 0; L < num_layers; ++L) {
            sync_gpu_to_cpu_layer_locked(L);
        }
        gpu_active = false;
    }

    bool sync_cpu_to_gpu_cmd(VkCommandBuffer cmd, uint32_t layer, int32_t pos0) {
        const int32_t n_complete = pos0 / static_cast<int32_t>(kPT);
        const int32_t tail_tok   = pos0 % static_cast<int32_t>(kPT);
        bool did_transfer = false;

        if (gpu_need_cache_inv[layer] || n_complete < gpu_synced_complete[layer]) {
            const VkDeviceSize p2v_off = static_cast<VkDeviceSize>(layer) * max_pages * sizeof(int32_t);
            const VkDeviceSize p2v_sz  = static_cast<VkDeviceSize>(max_pages) * sizeof(int32_t);
            const VkDeviceSize vo_off  = static_cast<VkDeviceSize>(layer) * n_vram_slots * sizeof(int32_t);
            const VkDeviceSize vo_sz   = static_cast<VkDeviceSize>(n_vram_slots) * sizeof(int32_t);
            vkCmdFillBuffer(cmd, page_to_vram.buf, p2v_off, p2v_sz, 0xffffffffu);
            vkCmdFillBuffer(cmd, vram_owner.buf,   vo_off,  vo_sz,  0xffffffffu);
            gpu_synced_complete[layer] = 0;
            gpu_need_cache_inv[layer]  = 0;
            did_transfer = true;
        }

        // Always reset turn-boundary reuse state (keeps warm PageToVram intact across turns!)
        LayerStateGpu init_st{};
        init_st.last_prior_complete = -1;
        vkCmdUpdateBuffer(cmd, state_buf.buf, static_cast<VkDeviceSize>(layer) * sizeof(LayerStateGpu), sizeof(LayerStateGpu), &init_st);
        did_transfer = true;

        // Upload newly closed CPU complete pages into VramQMid / VramQRad incrementally
        if (n_complete > gpu_synced_complete[layer]) {
            const int32_t p_start = gpu_synced_complete[layer];
            const int32_t p_cnt   = n_complete - p_start;
            const size_t q8_layer_bytes = static_cast<size_t>(kNKV) * max_pages * kKRowBytes;
            const size_t stage_base_off = static_cast<size_t>(layer) * q8_layer_bytes * 2u;
            const size_t half_bytes     = static_cast<size_t>(kNKV) * static_cast<size_t>(p_cnt) * kKRowBytes;
            uint8_t * st_mid = static_cast<uint8_t *>(host_stage_q8.mapped) + stage_base_off;
            uint8_t * st_rad = st_mid + q8_layer_bytes;
            mnemo_kv_export_quest_q8(st->handle, static_cast<int32_t>(layer), p_start, p_cnt, st_mid, st_rad);

            VkBufferCopy regions_mid[kNKV]{};
            VkBufferCopy regions_rad[kNKV]{};
            const VkDeviceSize kv_copy_sz = static_cast<VkDeviceSize>(p_cnt) * kKRowBytes;
            for (uint32_t kh = 0; kh < kNKV; ++kh) {
                const VkDeviceSize src_kv = static_cast<VkDeviceSize>(kh) * kv_copy_sz;
                const VkDeviceSize dst_kv = (static_cast<VkDeviceSize>(layer * kNKV + kh) * max_pages + static_cast<VkDeviceSize>(p_start)) * kKRowBytes;
                regions_mid[kh] = { stage_base_off + src_kv, dst_kv, kv_copy_sz };
                regions_rad[kh] = { stage_base_off + q8_layer_bytes + src_kv, dst_kv, kv_copy_sz };
            }
            vkCmdCopyBuffer(cmd, host_stage_q8.buf, vram_qmid.buf, kNKV, regions_mid);
            vkCmdCopyBuffer(cmd, host_stage_q8.buf, vram_qrad.buf, kNKV, regions_rad);
            (void)half_bytes;
            gpu_synced_complete[layer] = n_complete;
            did_transfer = true;
        }

        // Copy active partial tail page (HostTail -> VramTail) + export its FP16 min/max into HostMinMax slot 512
        if (tail_tok > 0) {
            VkBufferCopy tail_cp{};
            tail_cp.srcOffset = static_cast<VkDeviceSize>(layer) * chunk_disk_bytes;
            tail_cp.dstOffset = static_cast<VkDeviceSize>(layer) * kChunkBytes;
            tail_cp.size      = kChunkBytes;
            vkCmdCopyBuffer(cmd, host_tail.buf, vram_tail.buf, 1, &tail_cp);

            const size_t elems_page = static_cast<size_t>(kNKV) * kD;
            const VkDeviceSize mm_host_off = (static_cast<VkDeviceSize>(layer) * kMmSlots + 512u) * kMmWordsSlot * 4u;
            uint16_t * mm_slot = static_cast<uint16_t *>(host_mm.mapped) +
                (static_cast<size_t>(layer) * kMmSlots + 512u) * (kMmWordsSlot * 2u);
            mnemo_kv_export_minmax_page(st->handle, static_cast<int32_t>(layer), n_complete, mm_slot, mm_slot + elems_page);
            VkBufferCopy mm_cp{};
            mm_cp.srcOffset = mm_host_off;
            mm_cp.dstOffset = static_cast<VkDeviceSize>(layer) * kMmWordsSlot * 4u;
            mm_cp.size      = kMmWordsSlot * 4u;
            vkCmdCopyBuffer(cmd, host_mm.buf, vram_tail_mm.buf, 1, &mm_cp);
            did_transfer = true;
        }

        gpu_need_sync[layer]  = 0;
        gpu_start_page[layer] = n_complete;
        gpu_active            = true;
        return did_transfer;
    }

    uint32_t compute_budget_pages(uint32_t num_complete) const {
        const uint32_t min_p = kSinkPages + kRecentPages + 2u;
        int32_t b = static_cast<int32_t>(std::lround(static_cast<double>(num_complete) * st->budget_frac));
        if (st->max_budget_pages > 0) b = std::min(b, st->max_budget_pages);
        return std::min<uint32_t>(kMaxSel, std::max<uint32_t>(min_p, static_cast<uint32_t>(std::max<int32_t>(0, b))));
    }

    bool compute_op(ggml_tensor * node, const ggml_vk_custom_op_ctx * cop) {
        std::lock_guard<std::mutex> lock(sync_mtx);
        if (!init_vulkan(cop)) return false;

        mnemo_ggml_custom_op_params p{};
        std::memcpy(&p, node->op_params, sizeof(p));
        const auto * ud = static_cast<const llama_mnemo_kv_layer_ud *>(p.userdata);
        const uint32_t layer = static_cast<uint32_t>(ud->dense_layer);
        const int32_t  pos0  = st->cur_pos0;
        if (pos0 < 0 || pos0 >= st->max_seq_len || st->cur_n_tokens != 1) {
            return false;
        }

        VkCommandBuffer cmd = static_cast<VkCommandBuffer>(cop->cmd);
        VkBuffer buf_q   = reinterpret_cast<VkBuffer>(cop->src_buf[0]);
        VkBuffer buf_k   = reinterpret_cast<VkBuffer>(cop->src_buf[1]);
        VkBuffer buf_v   = reinterpret_cast<VkBuffer>(cop->src_buf[2]);
        VkBuffer buf_out = reinterpret_cast<VkBuffer>(cop->dst_buf);
        if (!buf_q || !buf_k || !buf_v || !buf_out) return false;

        VkDescriptorSet ds_prep   = get_prep_ds(buf_q, buf_k, buf_v);
        VkDescriptorSet ds_reduce = get_reduce_ds(buf_out);
        if (!ds_prep || !ds_reduce) return false;

        const uint32_t page_id      = static_cast<uint32_t>(pos0) >> 5u;
        const uint32_t tail_tokens  = (static_cast<uint32_t>(pos0) & 31u) + 1u;
        const uint32_t num_complete = page_id;

        // If continuous GPU generation approached the 512-slot HostMinMax ring, checkpoint completed prior pages to CPU (0 stall!)
        if (!gpu_need_sync[layer] && gpu_start_page[layer] >= 0 &&
            static_cast<int32_t>(page_id) - gpu_start_page[layer] >= 400 &&
            static_cast<int32_t>(page_id) >= 2) {
            const int32_t flush_end = static_cast<int32_t>(page_id) - 2;
            drain_layer_minmax_range(layer, gpu_start_page[layer], flush_end, (flush_end + 1) * static_cast<int32_t>(kPT));
            gpu_start_page[layer] = flush_end + 1;
        }

        // If pos0 rewound below previous GPU pos without explicit truncate, force sync/invalidation
        if (!gpu_need_sync[layer] && gpu_last_pos[layer] >= 0 && pos0 <= gpu_last_pos[layer]) {
            gpu_need_sync[layer]      = 1;
            gpu_need_cache_inv[layer] = 1;
        }

        if (gpu_need_sync[layer]) {
            if (sync_cpu_to_gpu_cmd(cmd, layer, pos0)) {
                cmd_transfer_to_compute_barrier(cmd);
            }
        }

        const uint32_t budget_p = compute_budget_pages(num_complete);
        const uint32_t fixed_cnt = std::min(kSinkPages, num_complete) +
                                   (num_complete - std::max(std::min(kSinkPages, num_complete),
                                                            num_complete > kRecentPages ? (num_complete - kRecentPages) : 0u));
        const uint32_t min_tot = (st->min_budget_pages > 0)
            ? std::max<uint32_t>(fixed_cnt + 2u, static_cast<uint32_t>(st->min_budget_pages))
            : std::max<uint32_t>(fixed_cnt + 2u, static_cast<uint32_t>(std::max<int32_t>(0, static_cast<int32_t>(std::lround(static_cast<double>(num_complete) * st->min_budget_frac)))));
        const uint32_t exp_max = (st->expand_max_pages > 0) ? std::min<uint32_t>(kMaxSel, static_cast<uint32_t>(st->expand_max_pages)) : 0u;

        if (vk_prof && qpool != VK_NULL_HANDLE && layer == 0) {
            if (qpool_has_prev) {
                std::vector<uint64_t> ts(num_layers * 7u, 0);
                if (vkGetQueryPoolResults(dev, qpool, 0, num_layers * 7u,
                                          ts.size() * sizeof(uint64_t), ts.data(), sizeof(uint64_t),
                                          VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
                    for (uint32_t L = 0; L < num_layers; ++L) {
                        for (int s = 0; s < 6; ++s) {
                            uint64_t t0 = ts[L * 7u + s], t1 = ts[L * 7u + s + 1];
                            if (t1 >= t0) prof_ms[s] += static_cast<double>(t1 - t0) * ts_ns_per_tick * 1e-6;
                        }
                    }
                    prof_steps += 1;
                    if ((prof_steps % 32u) == 0u) {
                        const double inv = 1.0 / 32.0;
                        double tot = (prof_ms[0]+prof_ms[1]+prof_ms[2]+prof_ms[3]+prof_ms[4]+prof_ms[5]) * inv;
                        std::fprintf(stderr,
                            "[mnemo-kv-vk PROF] GPU ms/step (28L): total=%.3f | prep=%.3f score=%.3f select=%.3f promote=%.3f attn=%.3f reduce=%.3f\n",
                            tot, prof_ms[0]*inv, prof_ms[1]*inv, prof_ms[2]*inv, prof_ms[3]*inv, prof_ms[4]*inv, prof_ms[5]*inv);
                        std::fflush(stderr);
                        for (int s = 0; s < 6; ++s) prof_ms[s] = 0.0;
                    }
                }
            }
            vkCmdResetQueryPool(cmd, qpool, 0, num_layers * 7u);
            qpool_has_prev = true;
        }
        const bool do_ts = vk_prof && qpool != VK_NULL_HANDLE;
        const uint32_t q0 = layer * 7u;
        if (do_ts) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, q0 + 0u);

        // ---- 1. Prep + Append K8V4 + Close Page + FreeKV Cosine Reuse ----
        PcPrep pc1{};
        pc1.layer             = layer;
        pc1.pos0              = static_cast<uint32_t>(pos0);
        pc1.max_pages         = max_pages;
        pc1.host_stride_words = host_stride_words;
        pc1.q_off             = static_cast<uint32_t>(cop->src_off[0] >> 2u);
        pc1.k_off             = static_cast<uint32_t>(cop->src_off[1] >> 2u);
        pc1.v_off             = static_cast<uint32_t>(cop->src_off[2] >> 2u);
        pc1.use_hadamard      = st->enable_hadamard ? 1u : 0u;
        pc1.budget_pages      = budget_p;
        pc1.dense_thresh      = static_cast<uint32_t>(std::max<int32_t>(0, st->dense_threshold));
        pc1.step_reuse        = static_cast<uint32_t>(std::max<int32_t>(1, st->step_reuse));
        pc1.reuse_cos         = st->reuse_cos;
        pc1.reuse_min_cos     = st->reuse_min_cos;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_prep.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_prep.pl, 0, 1, &ds_prep, 0, nullptr);
        vkCmdPushConstants(cmd, pipe_prep.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), &pc1);
        vkCmdDispatch(cmd, 1, 1, 1);
        cmd_indirect_barrier(cmd);
        if (do_ts) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, q0 + 1u);

        // ---- 2. Parallel Q8 Quest Score + 64-WG Softmax1 + 64-WG Softmax2 (0 launches on reuse via DispatchIndirect!) ----
        const uint32_t soft_wgs = (num_complete + 63u) / 64u;
        if (num_complete > 0) {
            PcScore pc2{};
            pc2.layer        = layer;
            pc2.num_complete = num_complete;
            pc2.max_pages    = max_pages;
            pc2.inv_sqrt_d   = 1.0f / std::sqrt(static_cast<float>(kD));
            pc2.alpha        = st->quest_alpha;

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_score.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_score.pl, 0, 1, &ds_score, 0, nullptr);
            vkCmdPushConstants(cmd, pipe_score.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2), &pc2);
            vkCmdDispatchIndirect(cmd, indirect_buf.buf, 0u);
            cmd_compute_barrier(cmd);

            PcSoft1 pc2b{ layer, num_complete };
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_soft1.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_soft1.pl, 0, 1, &ds_soft1, 0, nullptr);
            vkCmdPushConstants(cmd, pipe_soft1.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2b), &pc2b);
            vkCmdDispatchIndirect(cmd, indirect_buf.buf, 16u);
            cmd_compute_barrier(cmd);

            PcSoft2 pc2c{ layer, num_complete, soft_wgs };
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_soft2.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_soft2.pl, 0, 1, &ds_soft2, 0, nullptr);
            vkCmdPushConstants(cmd, pipe_soft2.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2c), &pc2c);
            vkCmdDispatchIndirect(cmd, indirect_buf.buf, 16u);
            cmd_compute_barrier(cmd);
        }
        if (do_ts) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, q0 + 2u);

        // ---- 3a. Quest Select Part 1 (Steps A + B + C + Twilight check; 0 launches on reuse!) ----
        PcSelect1 pc3a{};
        pc3a.layer            = layer;
        pc3a.num_complete     = num_complete;
        pc3a.max_pages        = max_pages;
        pc3a.n_vram_slots     = n_vram_slots;
        pc3a.max_sel          = kMaxSel;
        pc3a.sink_pages       = kSinkPages;
        pc3a.recent_pages     = kRecentPages;
        pc3a.budget_pages     = budget_p;
        pc3a.min_budget_pages = min_tot;
        pc3a.expand_max_pages = exp_max;
        pc3a.cofetch          = st->cofetch ? 1u : 0u;
        pc3a.n_wgs            = soft_wgs;
        pc3a.adapt_top_p      = st->adaptive_top_p;
        pc3a.cov_target       = st->coverage_target;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_select1.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_select1.pl, 0, 1, &ds_select1, 0, nullptr);
        vkCmdPushConstants(cmd, pipe_select1.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc3a), &pc3a);
        vkCmdDispatchIndirect(cmd, indirect_buf.buf, 32u);
        cmd_indirect_barrier(cmd);

        // ---- 3b. 64-WG Parallel Twilight Step D Scorer (0 launches if need_exp == 0!) ----
        if (num_complete > 0) {
            PcExpScore pc3b{ layer };
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_exp_score.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_exp_score.pl, 0, 1, &ds_exp_sc, 0, nullptr);
            vkCmdPushConstants(cmd, pipe_exp_score.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc3b), &pc3b);
            vkCmdDispatchIndirect(cmd, indirect_buf.buf, 48u);
            cmd_compute_barrier(cmd);
        }

        // ---- 3c. Quest Select Part 2 (Twilight pick + shared-mem VRAM slot resolver; 0 launches on reuse!) ----
        PcSelect2 pc3c{};
        pc3c.layer        = layer;
        pc3c.num_complete = num_complete;
        pc3c.max_pages    = max_pages;
        pc3c.n_vram_slots = n_vram_slots;
        pc3c.max_sel      = kMaxSel;
        pc3c.cofetch      = st->cofetch ? 1u : 0u;
        pc3c.cov_target   = st->coverage_target;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_select2.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_select2.pl, 0, 1, &ds_select2, 0, nullptr);
        vkCmdPushConstants(cmd, pipe_select2.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc3c), &pc3c);
        vkCmdDispatchIndirect(cmd, indirect_buf.buf, 32u);
        cmd_indirect_barrier(cmd);
        if (do_ts) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, q0 + 3u);

        // ---- 4. Promote cold misses HostStore -> VramStore (0 launches when n_promote == 0!) ----
        if (num_complete > 0) {
            PcPromote pc4{};
            pc4.layer             = layer;
            pc4.max_pages         = max_pages;
            pc4.n_vram_slots      = n_vram_slots;
            pc4.host_stride_words = host_stride_words;

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_promote.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_promote.pl, 0, 1, &ds_promote, 0, nullptr);
            vkCmdPushConstants(cmd, pipe_promote.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc4), &pc4);
            vkCmdDispatchIndirect(cmd, indirect_buf.buf, 64u);
            cmd_compute_barrier(cmd);
        }
        if (do_ts) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, q0 + 4u);

        // ---- 5. Paged Attention over VramStore + VramTail ----
        const bool is_dense_step = (st->dense_threshold > 0 && (pos0 + 1) <= st->dense_threshold) || (num_complete <= budget_p);
        uint32_t max_sel_bound = is_dense_step
            ? std::min<uint32_t>(kMaxSel, num_complete)
            : std::min<uint32_t>(kMaxSel, std::max<uint32_t>(budget_p, exp_max));
        const uint32_t dispatch_chunks = (max_sel_bound + 1u + 3u) / 4u;

        PcAttn pc5{};
        pc5.layer        = layer;
        pc5.tail_tokens  = tail_tokens;
        pc5.n_vram_slots = n_vram_slots;
        pc5.max_sel      = kMaxSel;
        pc5.max_chunks   = kMaxChunks;
        pc5.kq_scale     = ud->kq_scale;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_attn.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_attn.pl, 0, 1, &ds_attn, 0, nullptr);
        vkCmdPushConstants(cmd, pipe_attn.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc5), &pc5);
        vkCmdDispatch(cmd, dispatch_chunks, kNKV, 1);
        cmd_compute_barrier(cmd);
        if (do_ts) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, q0 + 5u);

        // ---- 6. Split-Softmax Reduce + Fused Inverse Hadamard -> Out ----
        PcReduce pc6{};
        pc6.layer        = layer;
        pc6.out_off      = static_cast<uint32_t>(cop->dst_off >> 2u);
        pc6.max_chunks   = kMaxChunks;
        pc6.use_hadamard = st->enable_hadamard ? 1u : 0u;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_reduce.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_reduce.pl, 0, 1, &ds_reduce, 0, nullptr);
        vkCmdPushConstants(cmd, pipe_reduce.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc6), &pc6);
        vkCmdDispatch(cmd, kNQ, 1, 1);
        if (do_ts) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, q0 + 6u);

        gpu_last_pos[layer] = pos0;
        if (tail_tokens == kPT) {
            // Page just closed on GPU: VramQMid/QRad & HostStore are already updated!
            gpu_synced_complete[layer] = std::max<int32_t>(gpu_synced_complete[layer], static_cast<int32_t>(page_id) + 1);
        }
        gpu_active = true;
        if (layer == num_layers - 1) {
            gpu_decode_steps += 1;
        }
        return true;
    }
};

bool llama_mnemo_kv_vk::env_enabled() {
    const char * v = std::getenv("LLAMA_MNEMO_KV_GPU");
    if (!v || !v[0]) return false; // explicit opt-in via LLAMA_MNEMO_KV_GPU=1 so streaming presets (LITE/PROMPT) never allocate C4 VRAM
    return std::atoi(v) != 0;
}

bool llama_mnemo_kv_vk::is_state_eligible(const llama_mnemo_kv_state & st) {
    if (!env_enabled()) return false;
    if (st.ram_fraction < 0.999f) return false;
    if (st.head_dim != static_cast<int32_t>(kD)) return false;
    if (st.num_kv_heads != static_cast<int32_t>(kNKV)) return false;
    if (st.num_q_heads != static_cast<int32_t>(kNQ)) return false;
    if (st.kv_quant_mode != MNEMO_KV_QUANT_K8V4) return false;
    const int32_t max_p = (st.max_seq_len + static_cast<int32_t>(kPT) - 1) / static_cast<int32_t>(kPT);
    if (max_p <= 0 || max_p > static_cast<int32_t>(kMaxPagesCap)) return false;
    if (st.dense_threshold > static_cast<int32_t>(kMaxSel * kPT)) return false;
    if (st.max_budget_pages > static_cast<int32_t>(kMaxSel)) return false;
    if (st.expand_max_pages > static_cast<int32_t>(kMaxSel)) return false;
    if (st.min_budget_pages > static_cast<int32_t>(kMaxSel)) return false;
    if (st.max_budget_pages == 0 && static_cast<double>(max_p) * st.budget_frac > static_cast<double>(kMaxSel)) return false;
    return true;
}

void llama_mnemo_kv_vk::register_global_handler(ggml_custom_op_t expected_fun) {
    g_expected_mnemo_fun = expected_fun;
    ggml_backend_vk_set_custom_op_handler(mnemo_vk_supports_cb, mnemo_vk_compute_cb, nullptr);
}

llama_mnemo_kv_vk::llama_mnemo_kv_vk(llama_mnemo_kv_state * st)
    : impl_(std::make_unique<Impl>(st)) {}

llama_mnemo_kv_vk::~llama_mnemo_kv_vk() = default;

bool llama_mnemo_kv_vk::is_gpu_active() const {
    return impl_ && impl_->gpu_active;
}

void llama_mnemo_kv_vk::sync_gpu_to_cpu() {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->sync_mtx);
    impl_->sync_gpu_to_cpu_locked();
}

void llama_mnemo_kv_vk::sync_gpu_to_cpu_layer(int32_t layer) {
    if (!impl_ || !impl_->gpu_active) return;
    if (layer < 0 || static_cast<uint32_t>(layer) >= impl_->num_layers) return;
    if (impl_->gpu_last_pos[static_cast<size_t>(layer)] < 0) return;
    std::lock_guard<std::mutex> lock(impl_->sync_mtx);
    impl_->sync_gpu_to_cpu_layer_locked(static_cast<uint32_t>(layer));
}

void llama_mnemo_kv_vk::on_cpu_step(int32_t layer) {
    if (!impl_) return;
    if (layer >= 0 && layer < static_cast<int32_t>(impl_->num_layers)) {
        impl_->gpu_need_sync[static_cast<size_t>(layer)] = 1;
    }
}

void llama_mnemo_kv_vk::on_reset() {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->sync_mtx);
    impl_->gpu_active = false;
    std::fill(impl_->gpu_start_page.begin(),      impl_->gpu_start_page.end(),      -1);
    std::fill(impl_->gpu_last_pos.begin(),        impl_->gpu_last_pos.end(),        -1);
    std::fill(impl_->gpu_synced_complete.begin(), impl_->gpu_synced_complete.end(),  0);
    std::fill(impl_->gpu_need_sync.begin(),       impl_->gpu_need_sync.end(),        1);
    std::fill(impl_->gpu_need_cache_inv.begin(),  impl_->gpu_need_cache_inv.end(),   1);
}

void llama_mnemo_kv_vk::on_truncate(int32_t new_seq_len) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->sync_mtx);
    impl_->sync_gpu_to_cpu_locked();
    const int32_t keep_p = std::max<int32_t>(0, new_seq_len / static_cast<int32_t>(kPT));
    for (uint32_t L = 0; L < impl_->num_layers; ++L) {
        impl_->gpu_synced_complete[L] = std::min<int32_t>(impl_->gpu_synced_complete[L], keep_p);
        impl_->gpu_need_sync[L]       = 1;
        impl_->gpu_need_cache_inv[L]  = 1;
    }
}

void llama_mnemo_kv_vk::on_state_load() {
    on_reset();
}

bool llama_mnemo_kv_vk::supports_op(const ggml_tensor * op, size_t device_idx) const {
    if (!impl_ || impl_->init_failed) return false;
    if (impl_->initialized && device_idx != impl_->dev_idx) return false;
    if (!impl_->initialized && device_idx != 0) return false;
    if (op->src[4] != nullptr) return false; // QSA & sinks stay on CPU
    if (!op->src[0] || !op->src[1] || !op->src[2] || !op->src[3]) return false;
    if (op->src[0]->ne[2] != 1) return false; // single-token decode only; prefill stays on CPU!
    if (op->src[0]->type != GGML_TYPE_F32 ||
        op->src[1]->type != GGML_TYPE_F32 ||
        op->src[2]->type != GGML_TYPE_F32 ||
        op->type         != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(op->src[0]) ||
        !ggml_is_contiguous(op->src[1]) ||
        !ggml_is_contiguous(op->src[2]) ||
        !ggml_is_contiguous(op)) {
        return false;
    }
    if (!impl_->initialized) {
        size_t free_vram = 0, total_vram = 0;
        ggml_backend_vk_get_device_memory(static_cast<int>(device_idx), &free_vram, &total_vram);
        if (total_vram > 0 && free_vram < impl_->est_vram_bytes + (128ULL << 20)) {
            return false;
        }
    }
    return true;
}

bool llama_mnemo_kv_vk::compute_op(ggml_tensor * node, const void * vk_cop_void) {
    if (!impl_) return false;
    return impl_->compute_op(node, static_cast<const ggml_vk_custom_op_ctx *>(vk_cop_void));
}
