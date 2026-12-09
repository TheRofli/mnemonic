// mnemonic phase-0 Vulkan microbenchmark: per-process VRAM cost of a bare compute device, host->device copy bandwidth
// (pinned staging), GPU read bandwidth from VRAM and from system RAM over PCIe (zero-copy), and submit->fence latency.
#include <vulkan/vulkan.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>
#include <cstdlib>
#include <thread>
#define VK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { std::printf("FAIL %s -> %d\n", #x, (int)r_); std::exit(1); } } while (0)
using clk = std::chrono::steady_clock;
static double ms(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

static VkPhysicalDevice g_pd; static bool g_budget = false;
static void budget(const char* tag) {
    if (!g_budget) return;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT b{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &b};
    vkGetPhysicalDeviceMemoryProperties2(g_pd, &p);
    for (uint32_t h = 0; h < p.memoryProperties.memoryHeapCount; ++h)
        if (p.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            std::printf("VRAM_USAGE %-28s heap%u process_usage=%.1f MiB budget=%.1f MiB\n", tag, h,
                        b.heapUsage[h] / 1048576.0, b.heapBudget[h] / 1048576.0);
}
static uint32_t find_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want && !(mp.memoryTypes[i].propertyFlags & avoid)) return i;
    return UINT32_MAX;
}
struct Buf { VkBuffer b; VkDeviceMemory m; void* map = nullptr; };
static Buf mkbuf(VkDevice d, const VkPhysicalDeviceMemoryProperties& mp, VkDeviceSize sz, VkBufferUsageFlags use, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) {
    Buf r{}; VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = sz; bi.usage = use; VK(vkCreateBuffer(d, &bi, nullptr, &r.b));
    VkMemoryRequirements req; vkGetBufferMemoryRequirements(d, r.b, &req);
    uint32_t t = find_type(mp, req.memoryTypeBits, want, avoid); if (t == UINT32_MAX) { std::printf("no memory type\n"); std::exit(1); }
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.allocationSize = req.size; ai.memoryTypeIndex = t; VK(vkAllocateMemory(d, &ai, nullptr, &r.m));
    VK(vkBindBufferMemory(d, r.b, r.m, 0));
    if (want & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) VK(vkMapMemory(d, r.m, 0, VK_WHOLE_SIZE, 0, &r.map));
    return r;
}
int main(int argc, char** argv) {
    const char* spv_path = argc > 1 ? argv[1] : "sum.spv";
    const VkDeviceSize SZ = 256ull << 20;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
    VkInstance inst; VK(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t n = 0; vkEnumeratePhysicalDevices(inst, &n, nullptr); std::vector<VkPhysicalDevice> pds(n); vkEnumeratePhysicalDevices(inst, &n, pds.data());
    g_pd = pds[0];
    for (auto pd : pds) { VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(pd, &pp); if (pp.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { g_pd = pd; break; } }
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(g_pd, &props); std::printf("DEVICE %s\n", props.deviceName);
    uint32_t ne = 0; vkEnumerateDeviceExtensionProperties(g_pd, nullptr, &ne, nullptr); std::vector<VkExtensionProperties> exts(ne); vkEnumerateDeviceExtensionProperties(g_pd, nullptr, &ne, exts.data());
    for (auto& e : exts) if (!std::strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) g_budget = true;
    budget("before_device");
    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(g_pd, &nq, nullptr); std::vector<VkQueueFamilyProperties> qf(nq); vkGetPhysicalDeviceQueueFamilyProperties(g_pd, &nq, qf.data());
    uint32_t qi = 0; for (uint32_t i = 0; i < nq; ++i) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qi = i; break; }
    float prio = 1.0f; VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qci.queueFamilyIndex = qi; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    const char* dext[] = {VK_EXT_MEMORY_BUDGET_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci; dci.enabledExtensionCount = g_budget ? 1 : 0; dci.ppEnabledExtensionNames = dext;
    VkDevice dev; VK(vkCreateDevice(g_pd, &dci, nullptr, &dev)); VkQueue q; vkGetDeviceQueue(dev, qi, 0, &q);
    budget("after_device");
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(g_pd, &mp);
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpi.queueFamilyIndex = qi; cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool; VK(vkCreateCommandPool(dev, &cpi, nullptr, &pool));
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cai.commandPool = pool; cai.commandBufferCount = 1; VkCommandBuffer cb; VK(vkAllocateCommandBuffers(dev, &cai, &cb));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; VK(vkCreateFence(dev, &fci, nullptr, &fence));
    auto run = [&](auto&& rec) { VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK(vkResetCommandBuffer(cb, 0)); VK(vkBeginCommandBuffer(cb, &bi)); rec(); VK(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        VK(vkResetFences(dev, 1, &fence)); VK(vkQueueSubmit(q, 1, &si, fence)); VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX)); };
    // 1. submit -> fence round trip (empty command buffer), the cost of one CPU<->GPU synchronization
    std::vector<double> lat; for (int i = 0; i < 2000; ++i) { auto a = clk::now(); run([] {}); lat.push_back(ms(a, clk::now()) * 1000.0); }
    std::sort(lat.begin(), lat.end());
    std::printf("SYNC_US median=%.1f p90=%.1f p99=%.1f\n", lat[lat.size() / 2], lat[lat.size() * 9 / 10], lat[lat.size() * 99 / 100]);
    // 2. pipeline (one compute shader) and descriptor objects
    std::ifstream f(spv_path, std::ios::binary); std::vector<char> spv((std::istreambuf_iterator<char>(f)), {});
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smi.codeSize = spv.size(); smi.pCode = (const uint32_t*)spv.data(); VkShaderModule sm; VK(vkCreateShaderModule(dev, &smi, nullptr, &sm));
    VkDescriptorSetLayoutBinding bnd[2] = {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT}, {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT}};
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dli.bindingCount = 2; dli.pBindings = bnd; VkDescriptorSetLayout dsl; VK(vkCreateDescriptorSetLayout(dev, &dli, nullptr, &dsl));
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 4};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pli.setLayoutCount = 1; pli.pSetLayouts = &dsl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
    VkPipelineLayout pl; VK(vkCreatePipelineLayout(dev, &pli, nullptr, &pl));
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main"}; cpci.layout = pl;
    VkPipeline pipe; VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8}; VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = 4; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    VkDescriptorPool dpool; VK(vkCreateDescriptorPool(dev, &dpi, nullptr, &dpool));
    budget("after_pipeline");
    if (const char* h = std::getenv("HOLD_MS")) {   // keep the bare device alive so OS counters can be sampled from outside
        std::printf("HOLDING %s ms\n", h); std::fflush(stdout); std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(h)));
    }
    // 3. buffers: 256 MiB device-local, 256 MiB pinned host (staging / zero-copy source), small device-local output
    Buf vram = mkbuf(dev, mp, SZ, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    Buf host = mkbuf(dev, mp, SZ, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    const uint32_t WG = 2048; Buf out = mkbuf(dev, mp, WG * 256 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    std::memset(host.map, 1, SZ);
    budget("after_256MiB_vram_buffer");
    // 4. copy bandwidth host -> device and device -> host
    for (int dir = 0; dir < 2; ++dir) {
        std::vector<double> t;
        for (int i = 0; i < 8; ++i) { auto a = clk::now(); run([&] { VkBufferCopy c{0, 0, SZ}; if (dir == 0) vkCmdCopyBuffer(cb, host.b, vram.b, 1, &c); else vkCmdCopyBuffer(cb, vram.b, host.b, 1, &c); }); t.push_back(ms(a, clk::now())); }
        std::sort(t.begin(), t.end()); std::printf("COPY_%s_GBps %.2f\n", dir == 0 ? "H2D" : "D2H", SZ / (t[t.size() / 2] / 1000.0) / 1e9);
    }
    // 5. GPU read bandwidth: VRAM and zero-copy system RAM over PCIe
    for (int src = 0; src < 2; ++src) {
        VkDescriptorSetAllocateInfo dsa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dsa.descriptorPool = dpool; dsa.descriptorSetCount = 1; dsa.pSetLayouts = &dsl; VkDescriptorSet ds; VK(vkAllocateDescriptorSets(dev, &dsa, &ds));
        VkDescriptorBufferInfo b0{src == 0 ? vram.b : host.b, 0, SZ}, b1{out.b, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b0}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b1}};
        vkUpdateDescriptorSets(dev, 2, w, 0, nullptr);
        uint32_t n16 = (uint32_t)(SZ / 16); std::vector<double> t;
        for (int i = 0; i < 8; ++i) { auto a = clk::now(); run([&] { vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &n16); vkCmdDispatch(cb, WG, 1, 1); }); t.push_back(ms(a, clk::now())); }
        std::sort(t.begin(), t.end()); std::printf("GPU_READ_%s_GBps %.2f\n", src == 0 ? "VRAM" : "ZEROCOPY_RAM", SZ / (t[t.size() / 2] / 1000.0) / 1e9);
    }
    std::printf("DONE\n");
    return 0;
}
