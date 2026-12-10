// Hand-off latency when the GPU work of the next layer is submitted before the CPU finishes (pre-armed), so the trigger
// is a host write: (a) baseline submit + fence spin; (b) baseline submit + poll a done word the shader writes to host
// memory; (c) pre-armed command buffer waiting on a host-set VkEvent; (d) pre-armed shader that spins on a host word.
// Timing: from the moment the CPU has its result (input written) to the moment it sees the GPU result.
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
    if (ai.memoryTypeIndex == UINT32_MAX) { fprintf(stderr, "no memory type %x\n", want); exit(1); }
    VK(vkAllocateMemory(dev, &ai, nullptr, &b.m)); VK(vkBindBufferMemory(dev, b.b, b.m, 0));
    if (want & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) VK(vkMapMemory(dev, b.m, 0, n, 0, &b.p));
    return b;
}
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app; VkInstance inst; VK(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t n = 0; vkEnumeratePhysicalDevices(inst, &n, nullptr); std::vector<VkPhysicalDevice> pds(n); vkEnumeratePhysicalDevices(inst, &n, pds.data());
    for (auto p : pds) { VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(p, &pr); if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && !pd) pd = p; }
    if (!pd) pd = pds[0];
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(pd, &props); printf("using: %s\n", props.deviceName);
    uint32_t qn = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, nullptr); std::vector<VkQueueFamilyProperties> qf(qn); vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qf.data());
    uint32_t qfi = 0; for (uint32_t i = 0; i < qn; ++i) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfi = i; break; }
    float prio = 1; VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qci.queueFamilyIndex = qfi; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VK(vkCreateDevice(pd, &dci, nullptr, &dev)); VkQueue q; vkGetDeviceQueue(dev, qfi, 0, &q);
    const VkDeviceSize N = 8192;
    const VkMemoryPropertyFlags HC = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    Buf F = mkbuf(256, HC), In = mkbuf(N, HC), Out = mkbuf(N, HC);
    volatile uint32_t* flags = (volatile uint32_t*)F.p; flags[0] = 0; flags[1] = 0;
    std::ifstream fs("gate.spv", std::ios::binary); std::vector<char> code((std::istreambuf_iterator<char>(fs)), {});
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smi.codeSize = code.size(); smi.pCode = (const uint32_t*)code.data(); VkShaderModule sm; VK(vkCreateShaderModule(dev, &smi, nullptr, &sm));
    VkDescriptorSetLayoutBinding bd[3]; for (int i = 0; i < 3; ++i) bd[i] = {(uint32_t)i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dli.bindingCount = 3; dli.pBindings = bd; VkDescriptorSetLayout dl; VK(vkCreateDescriptorSetLayout(dev, &dli, nullptr, &dl));
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 4};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pli.setLayoutCount = 1; pli.pSetLayouts = &dl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
    VkPipelineLayout pl; VK(vkCreatePipelineLayout(dev, &pli, nullptr, &pl));
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main"}; cpi.layout = pl;
    VkPipeline pipe; VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe));
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3}; VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    VkDescriptorPool dp; VK(vkCreateDescriptorPool(dev, &dpi, nullptr, &dp));
    VkDescriptorSet ds; VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dai.descriptorPool = dp; dai.descriptorSetCount = 1; dai.pSetLayouts = &dl; VK(vkAllocateDescriptorSets(dev, &dai, &ds));
    VkDescriptorBufferInfo bi0{F.b, 0, 256}, bi1{In.b, 0, N}, bi2{Out.b, 0, N};
    VkWriteDescriptorSet w[3] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi0},
                                 {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi1},
                                 {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi2}};
    vkUpdateDescriptorSets(dev, 3, w, 0, nullptr);
    VkCommandPoolCreateInfo cpo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; cpo.queueFamilyIndex = qfi; VkCommandPool pool; VK(vkCreateCommandPool(dev, &cpo, nullptr, &pool));
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cai.commandPool = pool; cai.commandBufferCount = 1; VkCommandBuffer cb; VK(vkAllocateCommandBuffers(dev, &cai, &cb));
    VkEventCreateInfo eci{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO}; VkEvent ev; VK(vkCreateEvent(dev, &eci, nullptr, &ev));
    auto record = [&](bool event_gate, uint32_t spin) {
        VK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; VK(vkBeginCommandBuffer(cb, &bi));
        VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; hb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT; hb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        if (event_gate) vkCmdWaitEvents(cb, 1, &ev, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 1, &hb, 0, nullptr, 0, nullptr);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &spin);
        vkCmdDispatch(cb, 1, 1, 1);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        VK(vkEndCommandBuffer(cb));
    };
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; VK(vkCreateFence(dev, &fci, nullptr, &fence));
    std::vector<float> host(2048, 1.f);
    uint32_t seq = 0;
    auto submit = [&] { VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb; VK(vkQueueSubmit(q, 1, &si, fence)); };
    auto wait_fence = [&] { while (vkGetFenceStatus(dev, fence) != VK_SUCCESS) {} VK(vkResetFences(dev, 1, &fence)); };
    // mode 0: submit at trigger, fence spin; 1: submit at trigger, poll done; 2: pre-armed event; 3: pre-armed spin shader
    auto run = [&](const char* name, int mode, double gap_us) {
        record(mode == 2, mode == 3 ? 1u : 0u);
        const int iters = 2000; std::vector<double> d; d.reserve(iters); int bad = 0;
        for (int i = 0; i < iters + 100; ++i) {
            const uint32_t s = ++seq;
            if (mode >= 2) submit();                       // arm before the CPU work
            if (gap_us > 0) { double g0 = now_us(); while (now_us() - g0 < gap_us) {} }
            double t0 = now_us();
            host[7] = (float)(s % 1000);
            memcpy(In.p, host.data(), N);
            std::atomic_thread_fence(std::memory_order_release);
            flags[0] = s;
            if (mode == 2) VK(vkSetEvent(dev, ev));
            if (mode <= 1) submit();
            int timeout = 0;
            if (mode == 0) { while (vkGetFenceStatus(dev, fence) != VK_SUCCESS) {} }
            else { while (flags[1] != s) { if (now_us() - t0 > 200000) { timeout = 1; break; } } }
            double t1 = now_us();
            if (timeout) { printf("  %s: iteration %d timed out (done=%u seq=%u)\n", name, i, flags[1], s); VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 5000000000ull)); VK(vkResetFences(dev, 1, &fence)); if (mode == 2) vkResetEvent(dev, ev); return; }
            if (mode != 0) wait_fence(); else VK(vkResetFences(dev, 1, &fence));
            if (mode == 2) VK(vkResetEvent(dev, ev));
            if (fabsf(((float*)Out.p)[7] - ((float)(s % 1000) * 1.0001f + 1.f)) > 1e-2f) ++bad;
            if (i >= 100) d.push_back(t1 - t0);
        }
        std::sort(d.begin(), d.end()); double sum = 0; for (double x : d) sum += x;
        printf("%-34s gap %5.0f us | median %7.1f  p10 %7.1f  p90 %7.1f  p99 %7.1f  mean %7.1f us  bad %d\n", name, gap_us, d[d.size() / 2], d[d.size() / 10], d[d.size() * 9 / 10], d[d.size() * 99 / 100], sum / d.size(), bad);
    };
    for (double gap : {0.0, 300.0, 600.0, 1000.0}) {
        run("submit at trigger, fence spin", 0, gap);
        run("submit at trigger, poll done", 1, gap);
        run("pre-armed, host event", 2, gap);
        run("pre-armed, spin shader", 3, gap);
    }
    printf("done\n");
    return 0;
}
