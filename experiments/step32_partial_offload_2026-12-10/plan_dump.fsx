// Prints the GPU Assist presets the app plans for the real MiniCPM5 / Qwen4 files (step32 partial generate).
#r @"D:\Research\moe-ssd-cpu\app\Tests\bin\Debug\net9.0-windows\mnemonic.dll"
open Mnemonic.App.Core

let host = HardwareInfo("AMD Ryzen 5 5600 6-Core", 6, 12, 80.0, 60.0, 30, "DDR4", 3200, @"D:\", 400.0, false)
let gpu = GpuInfo(0, "NVIDIA GeForce RTX 4070 SUPER", 11997, 11229, false)
let engineDir = @"D:\Research\moe-ssd-cpu\third_party\llama.cpp"
let models =
    [ "MiniCPM5", GgufInspector.Inspect(@"D:\mnemonic-models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf"), 20.0
      "Qwen4 e6", GgufInspector.Inspect(@"D:\mnemonic-models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf"), 40.0 ]
for (name, info, ram) in models do
    printfn "== %s: NLayer %d, head %.0f MiB, block %.1f MiB, dense %.0f MiB" name info.NLayer (GpuPlanner.HeadMib info)
        (GpuPlanner.LayerDenseMib info) (GpuPlanner.DenseGpuMib info)
    for ctx in [ 4096; 8192; 32768; 65536 ] do
        let cpu = RunPlanCalculator.Compute(info, host, ram, "balanced", ctx, null, engineDir)
        let p = RunPlanCalculator.Compute(info, host, ram, "balanced", ctx, null, engineDir, gpu = gpu, gpuEnabled = true, gpuPreset = 3)
        printfn "  ctx %6d  CPU gen %.1f tok/s (mneme-kv %b)" ctx cpu.EstimatedTokPerSec cpu.MnemeKvActive
        if p.Gpu <> null && p.Gpu.Presets <> null then
            for x in p.Gpu.Presets do
                printfn "    %-6s %-6s ub %4d  %4d MiB  layers %2d head %-5b kv %-9s avail %-5b %-16s prompt %5.0f gen %5.1f"
                    x.Key x.Mode x.Ubatch x.VramMib x.DenseLayers x.HeadOnGpu x.KvType x.Available x.Lock x.PromptTps x.DecodeTps
        let a = p.BuildServerArgs("127.0.0.1", 11435) |> Seq.toList
        let idx f = a |> List.tryFindIndex ((=) f) |> Option.map (fun i -> a.[i + 1]) |> Option.defaultValue "-"
        printfn "    max args: -ngl %s -ot %s -ub %s -ctk %s" (idx "-ngl") (idx "-ot") (idx "-ub") (idx "-ctk")
