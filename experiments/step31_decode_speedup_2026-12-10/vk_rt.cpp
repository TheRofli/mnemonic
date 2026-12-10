// Round-trip latency of one CPU->GPU->CPU hand-off on Vulkan, the pattern a decode token repeats once per layer when the
// dense part of a layer runs on the GPU and its experts on the CPU: write 8 KB, submit a small dispatch, wait, read 8 KB.
// Variants: fence vs timeline semaphore, blocking wait vs spin, pre-recorded vs re-recorded command buffer, copies vs
// shader reading host-visible memory directly, and a CPU busy gap between hand-offs (the GPU idles while CPU experts run).
#include <vulkan/vulkan.h>
#define NOMINMAX
#include <windows.h>
#include <cmath>
#include <algorithm>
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
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app; VkInstance inst; VK(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t n = 0; vkEnumeratePhysicalDevices(inst, &n, nullptr); std::vector<VkPhysicalDevice> pds(n); vkEnumeratePhysicalDevices(inst, &n, pds.data());
    int want = getenv("RT_DEV") ? atoi(getenv("RT_DEV")) : -1;
    for (uint32_t i = 0; i < n; ++i) { VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pds[i], &p);
        printf("device %u: %s (type %d)\n", i, p.deviceName, (int)p.deviceType);
        if ((want < 0 && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && !pd) || (int)i == want) pd = pds[i]; }
    if (!pd) pd = pds[0];
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(pd, &props); printf("using: %s\n", props.deviceName);
    uint32_t qn = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, nullptr); std::vector<VkQueueFamilyProperties> qf(qn); vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qf.data());
    uint32_t qfi = 0; for (uint32_t i = 0; i < qn; ++i) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfi = i; break; }
    float prio = 1; VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qci.queueFamilyIndex = qfi; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES}; f12.timelineSemaphore = VK_TRUE;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.pNext = &f12; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VK(vkCreateDevice(pd, &dci, nullptr, &dev)); VkQueue q; vkGetDeviceQueue(dev, qfi, 0, &q);
    const VkDeviceSize N = 8192;
    Buf A = mkbuf(N, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), B = mkbuf(N, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buf In = mkbuf(N, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    Buf Out = mkbuf(N, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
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
    bind(ds[0], A.b, B.b);   // copy path: staging -> device -> dispatch -> device -> staging
    bind(ds[1], In.b, Out.b); // direct path: the shader reads and writes host-visible memory
    VkCommandPoolCreateInfo cpo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; cpo.queueFamilyIndex = qfi; VkCommandPool pool; VK(vkCreateCommandPool(dev, &cpo, nullptr, &pool));
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cai.commandPool = pool; cai.commandBufferCount = 1; VkCommandBuffer cb; VK(vkAllocateCommandBuffers(dev, &cai, &cb));
    auto record = [&](bool direct) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; VK(vkBeginCommandBuffer(cb, &bi));
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        if (!direct) { VkBufferCopy c{0, 0, N}; vkCmdCopyBuffer(cb, In.b, A.b, 1, &c);
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr); }
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds[direct ? 1 : 0], 0, nullptr);
        vkCmdDispatch(cb, 8, 1, 1);
        VkMemoryBarrier mb2{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb2.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT; mb2.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_HOST_READ_BIT;
        if (!direct) { vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb2, 0, nullptr, 0, nullptr);
            VkBufferCopy c{0, 0, N}; vkCmdCopyBuffer(cb, B.b, Out.b, 1, &c); }
        vkCmdPipelineBarrier(cb, direct ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb2, 0, nullptr, 0, nullptr);
        VK(vkEndCommandBuffer(cb));
    };
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; VK(vkCreateFence(dev, &fci, nullptr, &fence));
    VkSemaphoreTypeCreateInfo sti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO}; sti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO}; sci.pNext = &sti; VkSemaphore tl; VK(vkCreateSemaphore(dev, &sci, nullptr, &tl)); uint64_t tlv = 0;
    std::vector<float> host(2048, 1.f), back(2048);
    // mode: empty (no command buffer), rerec (re-record every time), direct (no copies), tl (timeline semaphore), spin (poll instead of blocking wait)
    auto run = [&](const char* name, bool empty, bool rerec, bool direct, bool timeline, bool spin, double gap_us) {
        const int iters = 3000; std::vector<double> d; d.reserve(iters);
        if (!empty) record(direct);
        for (int i = 0; i < iters + 200; ++i) {
            if (gap_us > 0) { double g0 = now_us(); while (now_us() - g0 < gap_us) {} }
            double t0 = now_us();
            if (!empty) memcpy(In.p, host.data(), N);
            if (!empty && rerec) { VK(vkResetCommandBuffer(cb, 0)); record(direct); }
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; VkTimelineSemaphoreSubmitInfo ts{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
            uint64_t sig = ++tlv;
            if (!empty) { si.commandBufferCount = 1; si.pCommandBuffers = &cb; }
            if (timeline) { ts.signalSemaphoreValueCount = 1; ts.pSignalSemaphoreValues = &sig; si.pNext = &ts; si.signalSemaphoreCount = 1; si.pSignalSemaphores = &tl; }
            VK(vkQueueSubmit(q, 1, &si, timeline ? VK_NULL_HANDLE : fence));
            if (timeline) {
                if (spin) { uint64_t v = 0; do { vkGetSemaphoreCounterValue(dev, tl, &v); } while (v < sig); }
                else { VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO}; wi.semaphoreCount = 1; wi.pSemaphores = &tl; wi.pValues = &sig; VK(vkWaitSemaphores(dev, &wi, UINT64_MAX)); }
            } else {
                if (spin) { while (vkGetFenceStatus(dev, fence) != VK_SUCCESS) {} }
                else VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
                VK(vkResetFences(dev, 1, &fence));
            }
            if (!empty) memcpy(back.data(), Out.p, N);
            if (i >= 200) d.push_back(now_us() - t0);
        }
        std::sort(d.begin(), d.end()); double s = 0; for (double x : d) s += x;
        printf("%-44s gap %5.0f us | median %7.1f  p10 %7.1f  p90 %7.1f  p99 %7.1f  mean %7.1f us%s\n", name, gap_us, d[d.size() / 2], d[d.size() / 10], d[d.size() * 9 / 10], d[d.size() * 99 / 100], s / d.size(),
               (!empty && fabsf(back[5] - (1.0001f + 1.f)) > 1e-3f) ? "  CHECK FAILED" : "");
    };
    for (double gap : {0.0, 300.0, 1000.0}) {
        run("empty submit, fence wait", true, false, false, false, false, gap);
        run("empty submit, fence spin", true, false, false, false, true, gap);
        run("copy+dispatch, fence wait", false, false, false, false, false, gap);
        run("copy+dispatch, fence spin", false, false, false, false, true, gap);
        run("copy+dispatch, re-record, fence wait", false, true, false, false, false, gap);
        run("copy+dispatch, timeline wait", false, false, false, true, false, gap);
        run("copy+dispatch, timeline spin", false, false, false, true, true, gap);
        run("direct (host-visible), fence wait", false, false, true, false, false, gap);
        run("direct (host-visible), timeline spin", false, false, true, true, true, gap);
    }
    printf("done\n");
    return 0;
}
