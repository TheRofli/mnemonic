"""v6.8.9 forecast calibration on the v6.8.8 measurements (srv_v688_matrix.jsonl): GPU Assist forecasts were 10-20% low,
so CFG showed MiniCPM5's GENERATE at 32K (32.9) above MAX (31.9) while MAX measured 39.7 vs 34.1."""
from pathlib import Path
A = Path(r"D:\Research\moe-ssd-cpu\app")

def patch(rel, edits):
    p = A / rel
    raw = p.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    t = (raw[3:] if bom else raw).decode("utf-8")
    crlf = "\r\n" in t
    t = t.replace("\r\n", "\n")
    for old, new in edits:
        n = t.count(old)
        assert n == 1, f"{rel}: {n}x {old[:80]!r}"
        t = t.replace(old, new)
    if crlf: t = t.replace("\n", "\r\n")
    p.write_bytes((b"\xef\xbb\xbf" if bom else b"") + t.encode("utf-8"))
    print("patched", rel, len(edits))

patch("Core/GpuPlanner.cs", [
    ("    // (MiniCPM5, 28 layers) and 12.0 ms (Qwen4, 41 layers) shorter, i.e. 0.38 / 0.29 ms less per layer.\n"
     "    public const double HandoffMsPerLayer = 0.24;\n",
     "    // (MiniCPM5, 28 layers) and 12.0 ms (Qwen4, 41 layers) shorter, i.e. 0.38 / 0.29 ms less per layer. 0.40 until v6.8.8;\n"
     "    // the v6.8.8 engine measured MiniCPM5 all dense layers 39.5 / 39.7 tok/s at 8K / 32K (forecast 33.4 / 31.9 with 0.40,\n"
     "    // 39.2 / 38.4 with 0.24) and Qwen4 32 of 41 blocks + MTP 27.7 at 8K (24.0 / 27.0).\n"
     "    public const double HandoffMsPerLayer = 0.24;\n"),
    ("    public static double EstimateDenseDecodeMs(GgufModelInfo info, double routedMs, double ssdWaitMs, double tflops, int ctxSize)\n",
     "    public static double EstimateDenseDecodeMs(GgufModelInfo info, double routedMs, double ssdWaitMs, double tflops, int ctxSize,\n"
     "        string kvType = \"f16\")\n"),
    ("        double kvGpuMs = KvF16Mib(info, ctxSize) / 1024.0 / EstimateMemGbs(tflops) * 1000.0;\n",
     "        double kvGpuMs = KvMib(info, ctxSize, kvType) / 1024.0 / EstimateMemGbs(tflops) * 1000.0;   // the cache as stored\n"),
    # KV-in-RAM gain: convex in the share of GPU blocks
    ("        double c = info.Arch == \"qwen4exp\" ? 0.75 : 0.55;\n"
     "        return 1.0 + c * denseShare * Math.Clamp(gpuBlockFrac, 0.0, 1.0);\n",
     "        // v6.8.8 engine: Qwen4 gains more per block the more blocks are on the GPU (its index pooling no longer crosses over):\n"
     "        // head + 11 / 36 of 41 blocks 1.12-1.20 / 1.70 over the CPU path (both with MTP), so the block share counts as f^1.5\n"
     "        double c = info.Arch == \"qwen4exp\" ? 1.09 : 0.55;\n"
     "        return 1.0 + c * denseShare * Math.Pow(Math.Clamp(gpuBlockFrac, 0.0, 1.0), 1.5);\n"),
])

patch("Core/RunPlanCalculator.cs", [
    ("            double dL = PredictDenseGpuTps(info, poolMb, cachePct, info.KTrain, hostBwGbs, archEffGpu, 1.0, tf, ctxSize);\n"
     "            double dB = balancedSupported ? PredictDenseGpuTps(info, poolMb, cachePct, kBalEff, hostBwGbs, archEffGpu, 0.88, tf, ctxSize) : dL;\n"
     "            double dT = balancedSupported ? PredictDenseGpuTps(info, poolMb, cachePct, kTurboEff, hostBwGbs, archEffGpu * turboExtraEff, 0.50, tf, ctxSize) : dL;\n",
     "            string kvT = gpuPlan.KvType;\n"
     "            double dL = PredictDenseGpuTps(info, poolMb, cachePct, info.KTrain, hostBwGbs, archEffGpu, 1.0, tf, ctxSize, kvT);\n"
     "            double dB = balancedSupported ? PredictDenseGpuTps(info, poolMb, cachePct, kBalEff, hostBwGbs, archEffGpu, 0.88, tf, ctxSize, kvT) : dL;\n"
     "            double dT = balancedSupported ? PredictDenseGpuTps(info, poolMb, cachePct, kTurboEff, hostBwGbs, archEffGpu * turboExtraEff, 0.50, tf, ctxSize, kvT) : dL;\n"),
    ("        double archEff, double coldWaitScale, double tflops, int ctxSize)\n    {\n",
     "        double archEff, double coldWaitScale, double tflops, int ctxSize, string kvType = \"f16\")\n    {\n"),
    ("        double ms = GpuPlanner.EstimateDenseDecodeMs(info, routedMs, ssdWaitMs, tflops, ctxSize);\n",
     "        double ms = GpuPlanner.EstimateDenseDecodeMs(info, routedMs, ssdWaitMs, tflops, ctxSize, kvType);\n"),
])

patch("Tests/V684PartialGpuTests.cs", [
    ("        Assert.InRange(GpuPlanner.KvInRamGain(q, 30 / 41.0), 1.40, 1.50);\n",
     "        Assert.InRange(GpuPlanner.KvInRamGain(q, 30 / 41.0), 1.45, 1.60);\n"
     "        // v6.8.8 engine: head + 36 of 41 blocks at 128K 24.9 tok/s vs 14.65 on the CPU path (both with MTP): 1.70\n"
     "        Assert.InRange(GpuPlanner.KvInRamGain(q, 36 / 41.0), 1.65, 1.80);\n"),
])
