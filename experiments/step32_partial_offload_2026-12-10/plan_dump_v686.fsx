// Prints the GPU Assist presets the v6.8.6 planner gives the real MiniCPM5 / Qwen4 files (step32c: KV cache in RAM).
#r @"D:\Research\moe-ssd-cpu\app\Tests\bin\Debug\net9.0-windows\mnemonic.dll"
open Mnemonic.App.Core

let host = HardwareInfo("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 60.0, 30, "DDR4", 3200, @"D:\", 400.0, false)
let gpu = GpuInfo(0, "NVIDIA GeForce RTX 4070 SUPER", 11997, 11229, false)
let engineDir = @"D:\Research\moe-ssd-cpu\third_party\llama.cpp"
let models =
    [ "MiniCPM5", GgufInspector.Inspect(@"D:\mnemonic-models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf"), 20.0
      "Qwen4 e6", GgufInspector.Inspect(@"D:\mnemonic-models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf"), 40.0 ]
for (name, info, ram) in models do
    printfn "== %s: NLayer %d, head %.0f MiB, block %.1f MiB, dense %.0f MiB, kv-in-ram gain all %.2f" name info.NLayer
        (GpuPlanner.HeadMib info) (GpuPlanner.LayerDenseMib info) (GpuPlanner.DenseGpuMib info) (GpuPlanner.KvInRamGain(info, 1.0))
    for ctx in [ 8192; 16384; 32768; 65536; 131072 ] do
        let cpu = RunPlanCalculator.Compute(info, host, ram, "balanced", ctx, null, engineDir, mnemeKvRamFrac = 0.20)
        let p = RunPlanCalculator.Compute(info, host, ram, "balanced", ctx, null, engineDir, mnemeKvRamFrac = 0.20,
                                          gpu = gpu, gpuEnabled = true, gpuPreset = 3)
        printfn "  ctx %6d  CPU gen %.1f prompt %.0f (mneme-kv %b)" ctx cpu.EstimatedTokPerSec cpu.Gpu.EstCpuPrefillTps cpu.MnemeKvActive
        if p.Gpu <> null && p.Gpu.Presets <> null then
            for x in p.Gpu.Presets do
                printfn "    %-6s %-6s ub %4d  %4d MiB  layers %2d kvOnGpu %-5b kv %-5s avail %-5b %-14s prompt %5.0f gen %5.1f"
                    x.Key x.Mode x.Ubatch x.VramMib x.DenseLayers x.KvOnGpu x.KvType x.Available x.Lock x.PromptTps x.DecodeTps
        let a = p.BuildServerArgs("127.0.0.1", 11435) |> Seq.toList
        let idx f = a |> List.tryFindIndex ((=) f) |> Option.map (fun i -> a.[i + 1]) |> Option.defaultValue "-"
        let env k = match p.EnvVars.TryGetValue k with | true, v -> v | _ -> "-"
        printfn "    max: -ngl %s -ot %s -ub %s nkvo %b  RS_OFFLOAD %s  mneme-kv %b" (idx "-ngl") (idx "-ot") (idx "-ub")
            (List.contains "-nkvo" a) (env "LLAMA_RS_OFFLOAD") p.MnemeKvActive
