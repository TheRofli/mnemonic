// M1 bench: paged decode attention over mneme-kv K8V4 pages on Vulkan, MiniCPM5 shape
// (28 layers, 32 query heads, 2 KV heads, head_dim 128, 32-token pages, one page chunk holds both KV heads).
// Checks the GPU result against an FP64 CPU reference that dequantizes the same page bytes, then times
// one token = 28 layers x (attention pass + merge pass) with GPU timestamps.
#include <vulkan/vulkan.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#define VK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { std::fprintf(stderr, "%s failed: %d (line %d)\n", #x, (int)r_, __LINE__); std::exit(1); } } while (0)

static const uint32_t L = 28, NQ = 32, NKV = 2, D = 128, PT = 32, GQA = 16, NB = D / 32;
static const uint32_t K_ROW = NB * 34, V_ROW = NB * 18;
static const uint32_t CHUNK = NKV * PT * (K_ROW + V_ROW);   // 13312 bytes, as mneme-kv's chunk payload

// ---------------- fp16 helpers ----------------
static uint16_t f2h(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000, mant = x & 0x7fffff; int32_t exp = int32_t((x >> 23) & 0xff) - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x800000; uint32_t shift = uint32_t(14 - exp);
        uint32_t h = mant >> shift; uint32_t rem = mant & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) h++;
        return uint16_t(sign | h);
    }
    if (exp >= 31) return uint16_t(sign | 0x7c00);
    uint32_t h = (uint32_t(exp) << 10) | (mant >> 13); uint32_t rem = mant & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) h++;
    return uint16_t(sign | h);
}
static float h2f(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000) << 16, exp = (h >> 10) & 0x1f, mant = h & 0x3ff, x;
    if (exp == 0) {
        if (mant == 0) x = sign;
        else { exp = 127 - 15 + 1; while (!(mant & 0x400)) { mant <<= 1; exp--; } mant &= 0x3ff; x = sign | (exp << 23) | (mant << 13); }
    } else if (exp == 31) x = sign | 0x7f800000 | (mant << 13);
    else x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    float f; std::memcpy(&f, &x, 4); return f;
}

// ---------------- mneme-kv K8V4 quantizers (same rules as src/avx2_kernels.cpp) ----------------
static void q8kv(const float* p, uint8_t* dst) {           // 34 bytes
    float amax = 0; for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
    float scale = amax > 1e-12f ? amax / 127.0f : 0.0f; uint16_t s16 = f2h(scale); float se = h2f(s16);
    float inv = se > 0 ? 1.0f / se : 0.0f; std::memcpy(dst, &s16, 2);
    for (int i = 0; i < 32; ++i) { int v = int(std::lround(p[i] * inv)); dst[2 + i] = uint8_t(int8_t(std::clamp(v, -127, 127))); }
}
static void q4kv(const float* p, uint8_t* dst) {           // 18 bytes
    float amax = 0; for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
    float scale = amax > 1e-12f ? amax / 7.0f : 0.0f; uint16_t s16 = f2h(scale); float se = h2f(s16);
    float inv = se > 0 ? 1.0f / se : 0.0f; std::memcpy(dst, &s16, 2);
    for (int i = 0; i < 16; ++i) {
        int lo = std::clamp(int(std::lround(p[i] * inv)), -7, 7) + 8, hi = std::clamp(int(std::lround(p[i + 16] * inv)), -7, 7) + 8;
        dst[2 + i] = uint8_t((lo & 15) | ((hi & 15) << 4));
    }
}
static float deq_k(const uint8_t* chunk, uint32_t kvh, uint32_t tok, uint32_t d) {
    const uint8_t* blk = chunk + (kvh * PT + tok) * K_ROW + (d / 32) * 34; uint16_t s; std::memcpy(&s, blk, 2);
    return float(int8_t(blk[2 + d % 32])) * h2f(s);
}
static float deq_v(const uint8_t* chunk, uint32_t kvh, uint32_t tok, uint32_t d) {
    const uint8_t* blk = chunk + NKV * PT * K_ROW + (kvh * PT + tok) * V_ROW + (d / 32) * 18; uint16_t s; std::memcpy(&s, blk, 2);
    uint32_t i = d % 32; uint8_t b = blk[2 + (i & 15)]; int nib = int(i < 16 ? (b & 15) : (b >> 4)) - 8;
    return float(nib) * h2f(s);
}

// ---------------- Vulkan plumbing ----------------
struct Ctx {
    VkInstance inst; VkPhysicalDevice pd; VkDevice dev; VkQueue q; uint32_t qf; VkCommandPool pool;
    VkPhysicalDeviceMemoryProperties mp; float ts_period; std::string name;
};
struct Buf { VkBuffer b = VK_NULL_HANDLE; VkDeviceMemory m = VK_NULL_HANDLE; VkDeviceSize size = 0; void* map = nullptr; };

static uint32_t mem_type(Ctx& c, uint32_t bits, VkMemoryPropertyFlags f) {
    for (uint32_t i = 0; i < c.mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (c.mp.memoryTypes[i].propertyFlags & f) == f) return i;
    std::fprintf(stderr, "no memory type\n"); std::exit(1);
}
static Buf make_buf(Ctx& c, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags f) {
    Buf b; b.size = size;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = size; bi.usage = usage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK(vkCreateBuffer(c.dev, &bi, nullptr, &b.b));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(c.dev, b.b, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.allocationSize = mr.size; ai.memoryTypeIndex = mem_type(c, mr.memoryTypeBits, f);
    VK(vkAllocateMemory(c.dev, &ai, nullptr, &b.m)); VK(vkBindBufferMemory(c.dev, b.b, b.m, 0));
    if (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) VK(vkMapMemory(c.dev, b.m, 0, size, 0, &b.map));
    return b;
}
static VkCommandBuffer begin(Ctx& c) {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ai.commandPool = c.pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
    VkCommandBuffer cb; VK(vkAllocateCommandBuffers(c.dev, &ai, &cb));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; VK(vkBeginCommandBuffer(cb, &bi)); return cb;
}
static void submit_wait(Ctx& c, VkCommandBuffer cb) {
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence f; VK(vkCreateFence(c.dev, &fi, nullptr, &f));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    VK(vkQueueSubmit(c.q, 1, &si, f)); VK(vkWaitForFences(c.dev, 1, &f, VK_TRUE, UINT64_MAX)); vkDestroyFence(c.dev, f, nullptr);
}
static void upload(Ctx& c, Buf& dst, const void* src, size_t n) {
    Buf st = make_buf(c, n, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    std::memcpy(st.map, src, n);
    VkCommandBuffer cb = begin(c); VkBufferCopy r{0, 0, n}; vkCmdCopyBuffer(cb, st.b, dst.b, 1, &r); VK(vkEndCommandBuffer(cb));
    submit_wait(c, cb); vkFreeCommandBuffers(c.dev, c.pool, 1, &cb);
    vkUnmapMemory(c.dev, st.m); vkDestroyBuffer(c.dev, st.b, nullptr); vkFreeMemory(c.dev, st.m, nullptr);
}
static std::vector<uint32_t> read_spv(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate); if (!f) { std::fprintf(stderr, "cannot open %s\n", p.c_str()); std::exit(1); }
    size_t n = size_t(f.tellg()); f.seekg(0); std::vector<uint32_t> v(n / 4); f.read(reinterpret_cast<char*>(v.data()), n); return v;
}
static VkPipeline make_pipe(Ctx& c, VkPipelineLayout pl, const std::string& spv) {
    auto code = read_spv(spv);
    VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; si.codeSize = code.size() * 4; si.pCode = code.data();
    VkShaderModule m; VK(vkCreateShaderModule(c.dev, &si, nullptr, &m));
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}; ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; ci.stage.module = m; ci.stage.pName = "main";
    ci.layout = pl; VkPipeline p; VK(vkCreateComputePipelines(c.dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p));
    vkDestroyShaderModule(c.dev, m, nullptr); return p;
}
static Ctx init_vk() {
    Ctx c{};
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ii.pApplicationInfo = &app; VK(vkCreateInstance(&ii, nullptr, &c.inst));
    uint32_t n = 0; vkEnumeratePhysicalDevices(c.inst, &n, nullptr); std::vector<VkPhysicalDevice> pds(n); vkEnumeratePhysicalDevices(c.inst, &n, pds.data());
    int pick = -1;
    if (const char* e = std::getenv("M1_DEVICE")) pick = std::atoi(e);
    for (uint32_t i = 0; i < n && pick < 0; ++i) { VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pds[i], &p); if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) pick = int(i); }
    if (pick < 0) pick = 0;
    c.pd = pds[pick]; VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(c.pd, &p); c.name = p.deviceName; c.ts_period = p.limits.timestampPeriod;
    vkGetPhysicalDeviceMemoryProperties(c.pd, &c.mp);
    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(c.pd, &nq, nullptr); std::vector<VkQueueFamilyProperties> qp(nq); vkGetPhysicalDeviceQueueFamilyProperties(c.pd, &nq, qp.data());
    c.qf = 0; for (uint32_t i = 0; i < nq; ++i) if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { c.qf = i; break; }
    float prio = 1.0f; VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qi.queueFamilyIndex = c.qf; qi.queueCount = 1; qi.pQueuePriorities = &prio;
    VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; di.queueCreateInfoCount = 1; di.pQueueCreateInfos = &qi;
    VK(vkCreateDevice(c.pd, &di, nullptr, &c.dev)); vkGetDeviceQueue(c.dev, c.qf, 0, &c.q);
    VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; pi.queueFamilyIndex = c.qf; pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VK(vkCreateCommandPool(c.dev, &pi, nullptr, &c.pool));
    return c;
}

struct AttnPC { uint32_t layer, n_pages, tail_tokens, n_kv_heads, chunk_bytes, n_chunks; float kq_scale; };
struct RedPC { uint32_t layer, n_kv_heads, n_chunks; };

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".";
    const uint32_t S = 4096;                          // page slots in the VRAM store (54.5 MB)
    const std::vector<uint32_t> page_counts = {48, 96, 144, 192};
    const std::vector<uint32_t> ppwg = {2, 4, 8};
    const uint32_t TAIL = 17, REPS = 200;

    Ctx c = init_vk();
    std::printf("device: %s, timestamp period %.2f ns\n", c.name.c_str(), c.ts_period);

    // ---- data
    std::mt19937 rng(1234); std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint8_t> store(size_t(S) * CHUNK);
    {
        std::vector<float> row(D);
        for (uint32_t s = 0; s < S; ++s) {
            uint8_t* ch = store.data() + size_t(s) * CHUNK;
            for (uint32_t h = 0; h < NKV; ++h)
                for (uint32_t t = 0; t < PT; ++t) {
                    for (auto& x : row) x = nd(rng) * 1.5f;
                    for (uint32_t b = 0; b < NB; ++b) q8kv(row.data() + b * 32, ch + (h * PT + t) * K_ROW + b * 34);
                    for (auto& x : row) x = nd(rng);
                    for (uint32_t b = 0; b < NB; ++b) q4kv(row.data() + b * 32, ch + NKV * PT * K_ROW + (h * PT + t) * V_ROW + b * 18);
                }
        }
    }
    std::vector<float> qv(size_t(L) * NQ * D); for (auto& x : qv) x = nd(rng);
    const uint32_t PMAX = page_counts.back();
    std::vector<uint32_t> slots(size_t(L) * PMAX);
    {
        std::vector<uint32_t> all(S); std::iota(all.begin(), all.end(), 0u);
        for (uint32_t l = 0; l < L; ++l) { std::shuffle(all.begin(), all.end(), rng); std::copy(all.begin(), all.begin() + PMAX, slots.begin() + size_t(l) * PMAX); }
    }
    const float kq_scale = 1.0f / std::sqrt(float(D));

    // ---- buffers
    const VkBufferUsageFlags SB = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    const VkMemoryPropertyFlags DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    Buf b_store = make_buf(c, store.size(), SB, DL); upload(c, b_store, store.data(), store.size());
    Buf b_q = make_buf(c, qv.size() * 4, SB, DL); upload(c, b_q, qv.data(), qv.size() * 4);
    Buf b_pages = make_buf(c, slots.size() * 4, SB, DL);
    const uint32_t max_chunks = (PMAX + 1) / 2;
    Buf b_part = make_buf(c, size_t(L) * NKV * max_chunks * GQA * (2 + D) * 4, SB, DL);
    Buf b_out = make_buf(c, size_t(L) * NQ * D * 4, SB, DL);
    Buf b_read = make_buf(c, b_out.size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

    // ---- descriptors and pipelines
    auto make_dsl = [&](uint32_t n) {
        std::vector<VkDescriptorSetLayoutBinding> bs(n);
        for (uint32_t i = 0; i < n; ++i) bs[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; ci.bindingCount = n; ci.pBindings = bs.data();
        VkDescriptorSetLayout l; VK(vkCreateDescriptorSetLayout(c.dev, &ci, nullptr, &l)); return l;
    };
    VkDescriptorSetLayout dsl_a = make_dsl(4), dsl_r = make_dsl(2);
    auto make_pl = [&](VkDescriptorSetLayout dsl, uint32_t pc_size) {
        VkPushConstantRange r{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size};
        VkPipelineLayoutCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; ci.setLayoutCount = 1; ci.pSetLayouts = &dsl; ci.pushConstantRangeCount = 1; ci.pPushConstantRanges = &r;
        VkPipelineLayout l; VK(vkCreatePipelineLayout(c.dev, &ci, nullptr, &l)); return l;
    };
    VkPipelineLayout pl_a = make_pl(dsl_a, sizeof(AttnPC)), pl_r = make_pl(dsl_r, sizeof(RedPC));
    VkDescriptorSetLayout dsl_2 = make_dsl(6);
    VkPipelineLayout pl_2 = make_pl(dsl_2, sizeof(AttnPC));
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 12};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = 3; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    VkDescriptorPool dp; VK(vkCreateDescriptorPool(c.dev, &dpi, nullptr, &dp));
    VkDescriptorSet ds_a, ds_r, ds_2;
    { VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; ai.descriptorPool = dp; ai.descriptorSetCount = 1; ai.pSetLayouts = &dsl_a; VK(vkAllocateDescriptorSets(c.dev, &ai, &ds_a)); ai.pSetLayouts = &dsl_r; VK(vkAllocateDescriptorSets(c.dev, &ai, &ds_r)); ai.pSetLayouts = &dsl_2; VK(vkAllocateDescriptorSets(c.dev, &ai, &ds_2)); }
    Buf b_cnt = make_buf(c, L * 4, SB, DL); { std::vector<uint32_t> z(L, 0); upload(c, b_cnt, z.data(), z.size() * 4); }
    auto bind = [&](VkDescriptorSet s, uint32_t i, Buf& b) {
        VkDescriptorBufferInfo bi{b.b, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; w.dstSet = s; w.dstBinding = i; w.descriptorCount = 1; w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w.pBufferInfo = &bi;
        vkUpdateDescriptorSets(c.dev, 1, &w, 0, nullptr);
    };
    bind(ds_a, 0, b_store); bind(ds_a, 1, b_q); bind(ds_a, 2, b_pages); bind(ds_a, 3, b_part);
    bind(ds_r, 0, b_part); bind(ds_r, 1, b_out);
    bind(ds_2, 0, b_store); bind(ds_2, 1, b_q); bind(ds_2, 2, b_pages); bind(ds_2, 3, b_part); bind(ds_2, 4, b_cnt); bind(ds_2, 5, b_out);
    std::vector<VkPipeline> p_attn; for (uint32_t w : ppwg) p_attn.push_back(make_pipe(c, pl_a, dir + "/attn_p" + std::to_string(w) + ".spv"));
    std::vector<VkPipeline> p_attn2; for (uint32_t w : ppwg) p_attn2.push_back(make_pipe(c, pl_2, dir + "/attn2_p" + std::to_string(w) + ".spv"));
    std::vector<VkPipeline> p_attn3; for (uint32_t w : ppwg) p_attn3.push_back(make_pipe(c, pl_a, dir + "/attn3_p" + std::to_string(w) + ".spv"));
    const int ver_lo = std::getenv("M1_VER") ? std::atoi(std::getenv("M1_VER")) : 1, ver_hi = std::getenv("M1_VER") ? ver_lo : 3;
    VkPipeline p_red = make_pipe(c, pl_r, dir + "/reduce.spv");

    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 2;
    VkQueryPool qpool; VK(vkCreateQueryPool(c.dev, &qpi, nullptr, &qpool));

    auto record_token = [&](VkCommandBuffer cb, uint32_t vi, uint32_t P, bool stamps, int ver) {
        const uint32_t w = ppwg[vi], n_chunks = (P + w - 1) / w;
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        if (stamps) { vkCmdResetQueryPool(cb, qpool, 0, 2); vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0); }
        for (uint32_t l = 0; l < L && ver == 2; ++l) {
            AttnPC a{l, P, TAIL, NKV, CHUNK, n_chunks, kq_scale};
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_attn2[vi]);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_2, 0, 1, &ds_2, 0, nullptr);
            vkCmdPushConstants(cb, pl_2, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(a), &a);
            vkCmdDispatch(cb, n_chunks, NKV, 1);
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
        for (uint32_t l = 0; l < L && ver != 2; ++l) {
            AttnPC a{l, P, TAIL, NKV, CHUNK, n_chunks, kq_scale};
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ver == 3 ? p_attn3[vi] : p_attn[vi]);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_a, 0, 1, &ds_a, 0, nullptr);
            vkCmdPushConstants(cb, pl_a, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(a), &a);
            vkCmdDispatch(cb, n_chunks, NKV, 1);
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            RedPC r{l, NKV, n_chunks};
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_red);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_r, 0, 1, &ds_r, 0, nullptr);
            vkCmdPushConstants(cb, pl_r, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(r), &r);
            vkCmdDispatch(cb, NQ, 1, 1);
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
        if (stamps) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
    };

    std::printf("ver  pages  pages/WG  max_abs_err  rel_err   token_us(med)  p90_us  per_layer_us  GB/s(read)\n");
    for (uint32_t P : page_counts) {
        // page lists for this P: the first P slots of each layer's shuffled list
        std::vector<uint32_t> pl(size_t(L) * P);
        for (uint32_t l = 0; l < L; ++l) std::copy(slots.begin() + size_t(l) * PMAX, slots.begin() + size_t(l) * PMAX + P, pl.begin() + size_t(l) * P);
        upload(c, b_pages, pl.data(), pl.size() * 4);
        // FP64 reference
        std::vector<double> ref(size_t(L) * NQ * D, 0.0);
        for (uint32_t l = 0; l < L; ++l)
            for (uint32_t qh = 0; qh < NQ; ++qh) {
                const uint32_t kvh = qh / GQA; const float* qq = qv.data() + (size_t(l) * NQ + qh) * D;
                std::vector<double> sc; sc.reserve(size_t(P) * PT);
                std::vector<std::pair<uint32_t, uint32_t>> keys;
                for (uint32_t p = 0; p < P; ++p) {
                    const uint8_t* ch = store.data() + size_t(pl[size_t(l) * P + p]) * CHUNK;
                    const uint32_t nt = (p + 1 == P) ? TAIL : PT;
                    for (uint32_t t = 0; t < nt; ++t) {
                        double s = 0; for (uint32_t d = 0; d < D; ++d) s += double(qq[d]) * kq_scale * deq_k(ch, kvh, t, d);
                        sc.push_back(s); keys.push_back({pl[size_t(l) * P + p], t});
                    }
                }
                double m = *std::max_element(sc.begin(), sc.end()), z = 0; for (auto& s : sc) { s = std::exp(s - m); z += s; }
                double* o = ref.data() + (size_t(l) * NQ + qh) * D;
                for (size_t k = 0; k < sc.size(); ++k) {
                    const uint8_t* ch = store.data() + size_t(keys[k].first) * CHUNK;
                    for (uint32_t d = 0; d < D; ++d) o[d] += sc[k] / z * deq_v(ch, kvh, keys[k].second, d);
                }
            }
        double ref_max = 0; for (double x : ref) ref_max = std::max(ref_max, std::fabs(x));
        for (int ver = ver_lo; ver <= ver_hi; ++ver)
        for (uint32_t vi = 0; vi < ppwg.size(); ++vi) {
            // correctness
            { std::vector<float> zero(size_t(L) * NQ * D, 0.0f); upload(c, b_out, zero.data(), zero.size() * 4); }
            VkCommandBuffer cb = begin(c); record_token(cb, vi, P, false, ver);
            VkBufferCopy r{0, 0, b_out.size}; vkCmdCopyBuffer(cb, b_out.b, b_read.b, 1, &r); VK(vkEndCommandBuffer(cb));
            submit_wait(c, cb); vkFreeCommandBuffers(c.dev, c.pool, 1, &cb);
            const float* g = static_cast<const float*>(b_read.map); double err = 0;
            for (size_t i = 0; i < ref.size(); ++i) err = std::max(err, std::fabs(double(g[i]) - ref[i]));
            // timing
            cb = begin(c); record_token(cb, vi, P, true, ver); VK(vkEndCommandBuffer(cb));
            std::vector<double> us;
            for (uint32_t rep = 0; rep < REPS + 10; ++rep) {
                submit_wait(c, cb);
                uint64_t ts[2]; VK(vkGetQueryPoolResults(c.dev, qpool, 0, 2, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
                if (rep >= 10) us.push_back(double(ts[1] - ts[0]) * c.ts_period / 1000.0);
            }
            vkFreeCommandBuffers(c.dev, c.pool, 1, &cb);
            std::sort(us.begin(), us.end());
            const double med = us[us.size() / 2], p90 = us[us.size() * 9 / 10];
            const double bytes = double(L) * P * CHUNK;   // every page chunk read once per layer (both kv heads)
            std::printf("v%d   %5u  %8u  %11.3e  %8.2e  %13.1f  %6.1f  %12.2f  %10.1f\n", ver, P, ppwg[vi], err, err / ref_max, med, p90, med / L, bytes / (med * 1e-6) / 1e9);
        }
    }
    return 0;
}
