// Closer to one decode layer: N small dispatches with a full barrier between them (like ggml-vulkan's per-node sync),
// submitted after a CPU gap, completion detected by fence spin. GPU timestamps around the dispatches give the GPU span,
// so round trip - span = submission + completion latency. Optional background threads spinning like ggml's thread pool.
// Args: vk_rt3 <n_dispatch> <n_spinners> [rerecord 0|1]
#include <vulkan/vulkan.h>
#define NOMINMAX
#include <windows.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <thread>
#include <vector>
#define VK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s -> %d (line %d)\n", #x, (int)r_, __LINE__); exit(1); } } while (0)
static VkPhysicalDevice pd; static VkDevice dev;
static double now_us() { static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }(); LARGE_INTEGER c; QueryPerformanceCounter(&c); return c.QuadPart * 1e6 / f.QuadPart; }
struct Buf { VkBuffer b; VkDeviceMemory m; void* p = nullptr; };
static uint32_t mem_type(uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) if ((bits >> i & 1) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    return UINT32_MAX;
}
static Buf mkbuf(VkDeviceSize n, VkMemoryPropertyFlags want) {
    Buf b; VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = n;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VK(vkCreateBuffer(dev, &bi, nullptr, &b.b)); VkMemoryRequirements r; vkGetBufferMemoryRequirements(dev, b.b, &r);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.allocationSize = r.size; ai.memoryTypeIndex = mem_type(r.memoryTypeBits, want);
    VK(vkAllocateMemory(dev, &ai, nullptr, &b.m)); VK(vkBindBufferMemory(dev, b.b, b.m, 0));
    if (want & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) VK(vkMapMemory(dev, b.m, 0, n, 0, &b.p));
    return b;
}
int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int nd = argc > 1 ? atoi(argv[1]) : 20, nspin = argc > 2 ? atoi(argv[2]) : 0, rerec = argc > 3 ? atoi(argv[3]) : 0;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app; VkInstance inst; VK(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t n = 0; vkEnumeratePhysicalDevices(inst, &n, nullptr); std::vector<VkPhysicalDevice> pds(n); vkEnumeratePhysicalDevices(inst, &n, pds.data());
    for (auto p : pds) { VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(p, &pr); if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && !pd) pd = p; }
    if (!pd) pd = pds[0];
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(pd, &props);
    printf("using: %s | dispatches %d, spinners %d, rerecord %d\n", props.deviceName, nd, nspin, rerec);
    uint32_t qn = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, nullptr); std::vector<VkQueueFamilyProperties> qf(qn); vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qf.data());
    uint32_t qfi = 0; for (uint32_t i = 0; i < qn; ++i) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfi = i; break; }
    float prio = 1; VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qci.queueFamilyIndex = qfi; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VK(vkCreateDevice(pd, &dci, nullptr, &dev)); VkQueue q; vkGetDeviceQueue(dev, qfi, 0, &q);
    const VkDeviceSize N = 8192;
    Buf A = mkbuf(N, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), B = mkbuf(N, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buf In = mkbuf(N, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT), Out = mkbuf(N, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    std::ifstream fs("rt.spv", std::ios::binary); std::vector<char> code((std::istreambuf_iterator<char>(fs)), {});
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smi.codeSize = code.size(); smi.pCode = (const uint32_t*)code.data(); VkShaderModule sm; VK(vkCreateShaderModule(dev, &smi, nullptr, &sm));
    VkDescriptorSetLayoutBinding bd[2] = {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT}, {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT}};
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dli.bindingCount = 2; dli.pBindings = bd; VkDescriptorSetLayout dl; VK(vkCreateDescriptorSetLayout(dev, &dli, nullptr, &dl));
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pli.setLayoutCount = 1; pli.pSetLayouts = &dl; VkPipelineLayout pl; VK(vkCreatePipelineLayout(dev, &pli, nullptr, &pl));
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main"}; cpi.layout = pl;
    VkPipeline pipe; VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe));
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4}; VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = 2; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    VkDescriptorPool dp; VK(vkCreateDescriptorPool(dev, &dpi, nullptr, &dp));
    VkDescriptorSet ds[2]; VkDescriptorSetLayout dls[2] = {dl, dl}; VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dai.descriptorPool = dp; dai.descriptorSetCount = 2; dai.pSetLayouts = dls; VK(vkAllocateDescriptorSets(dev, &dai, ds));
    auto bind = [&](VkDescriptorSet s, VkBuffer a, VkBuffer b) { VkDescriptorBufferInfo i0{a, 0, N}, i1{b, 0, N}; VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &i0}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &i1}}; vkUpdateDescriptorSets(dev, 2, w, 0, nullptr); };
    bind(ds[0], A.b, B.b); bind(ds[1], B.b, A.b);
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 2; VkQueryPool qp; VK(vkCreateQueryPool(dev, &qpi, nullptr, &qp));
    VkCommandPoolCreateInfo cpo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; cpo.queueFamilyIndex = qfi; VkCommandPool pool; VK(vkCreateCommandPool(dev, &cpo, nullptr, &pool));
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cai.commandPool = pool; cai.commandBufferCount = 1; VkCommandBuffer cb; VK(vkAllocateCommandBuffers(dev, &cai, &cb));
    auto record = [&] {
        VK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; VK(vkBeginCommandBuffer(cb, &bi));
        vkCmdResetQueryPool(cb, qp, 0, 2);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_HOST_READ_BIT;
        VkBufferCopy c{0, 0, N}; vkCmdCopyBuffer(cb, In.b, A.b, 1, &c);
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        for (int d = 0; d < nd; ++d) {
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds[d & 1], 0, nullptr);
            vkCmdDispatch(cb, 8, 1, 1);
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
        vkCmdCopyBuffer(cb, (nd & 1) ? B.b : A.b, Out.b, 1, &c);
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        VK(vkEndCommandBuffer(cb));
    };
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; VK(vkCreateFence(dev, &fci, nullptr, &fence));
    std::atomic<bool> stop{false}; std::vector<std::thread> sp;
    for (int i = 0; i < nspin; ++i) sp.emplace_back([&] { volatile unsigned long long x = 0; while (!stop.load(std::memory_order_relaxed)) { x++; _mm_pause(); } });
    std::vector<float> host(2048, 1.f);
    record();
    for (double gap : {0.0, 300.0, 600.0, 1000.0}) {
        const int iters = 1500; std::vector<double> rt, span, rec_us;
        for (int i = 0; i < iters + 100; ++i) {
            if (gap > 0) { double g0 = now_us(); while (now_us() - g0 < gap) {} }
            double t0 = now_us();
            memcpy(In.p, host.data(), N);
            if (rerec) record();
            double tr = now_us();
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb; VK(vkQueueSubmit(q, 1, &si, fence));
            while (vkGetFenceStatus(dev, fence) != VK_SUCCESS) {}
            double t1 = now_us();
            VK(vkResetFences(dev, 1, &fence));
            uint64_t ts[2]; VK(vkGetQueryPoolResults(dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT));
            if (i >= 100) { rt.push_back(t1 - t0); span.push_back((ts[1] - ts[0]) * props.limits.timestampPeriod / 1000.0); rec_us.push_back(tr - t0); }
        }
        auto stat = [](std::vector<double> v) { std::sort(v.begin(), v.end()); double s = 0; for (double x : v) s += x; return std::make_pair(v[v.size() / 2], s / v.size()); };
        auto a = stat(rt), b = stat(span), c = stat(rec_us);
        printf("gap %5.0f us | round trip median %6.1f mean %6.1f | GPU span median %6.1f mean %6.1f | record median %5.1f | latency (mean rt - mean span - record) %6.1f us\n",
               gap, a.first, a.second, b.first, b.second, c.first, a.second - b.second - c.second);
    }
    stop = true; for (auto& t : sp) t.join();
    return 0;
}
