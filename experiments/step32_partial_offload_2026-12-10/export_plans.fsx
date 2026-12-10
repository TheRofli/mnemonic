// Writes the app's llama-server plans (exe, args, env) at 128K context for srv_bench.py (SRV_PLANS=plans_128k.json):
// the CPU path (GPU Assist off) and the same plan on the Vulkan engine, for MiniCPM5 and Qwen4 e6.
#r @"D:\Research\moe-ssd-cpu\app\Tests\bin\Debug\net9.0-windows\mnemonic.dll"
open System.Text.Json
open Mnemonic.App.Core

let host = HardwareInfo("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 60.0, 30, "DDR4", 3200, @"D:\", 400.0, false)
let gpu = GpuInfo(0, "NVIDIA GeForce RTX 4070 SUPER", 11997, 11229, false)
let engineDir = @"D:\Research\moe-ssd-cpu\third_party\llama.cpp"
let ctx = 131072
let plans = ResizeArray<obj>()
for (tag, path, ram) in [ "M", @"D:\mnemonic-models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf", 20.0
                          "Q", @"D:\mnemonic-models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf", 40.0 ] do
    let info = GgufInspector.Inspect(path)
    let cpu = RunPlanCalculator.Compute(info, host, ram, "balanced", ctx, null, engineDir, mnemeKvRamFrac = 0.20)
    let vk = RunPlanCalculator.Compute(info, host, ram, "balanced", ctx, null, engineDir, gpu = gpu, gpuEnabled = true, gpuPreset = 1, mnemeKvRamFrac = 0.20)
    let env = cpu.EnvVars |> Seq.map (fun kv -> kv.Key, kv.Value) |> dict
    let args = cpu.BuildServerArgs("127.0.0.1", 18097) |> Seq.toArray
    printfn "%s cpu: mneme-kv %b pool %d MiB exe %s" tag cpu.MnemeKvActive cpu.PoolMb cpu.BinaryServerPath
    printfn "  args: %s" (System.String.Join(" ", args))
    printfn "%s prompt preset: %s" tag vk.BinaryServerPath
    plans.Add(dict [ "name", box (tag + "128_cpu"); "exe", box cpu.BinaryServerPath; "args", box args; "env", box env ])
    plans.Add(dict [ "name", box (tag + "128_vk"); "exe", box vk.BinaryServerPath; "args", box args; "env", box env ])
let json = JsonSerializer.Serialize(dict [ "plans", box plans ], JsonSerializerOptions(WriteIndented = true))
System.IO.File.WriteAllText(@"D:\Research\moe-ssd-cpu\experiments\step32_partial_offload_2026-12-10\plans_128k.json", json)
printfn "written"
