// Writes the v6.8.6 app's own llama-server plans (exe, args, env) at 128K for srv_bench.py (SRV_PLANS=plans_v686.json):
// Qwen4 e6 CPU path, GPU Assist generate and max (KV cache in RAM), MiniCPM5 max.
#r @"D:\Research\moe-ssd-cpu\app\Tests\bin\Debug\net9.0-windows\mnemonic.dll"
open System.Text.Json
open Mnemonic.App.Core

let host = HardwareInfo("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 60.0, 30, "DDR4", 3200, @"D:\", 400.0, false)
let gpu = GpuInfo(0, "NVIDIA GeForce RTX 4070 SUPER", 11997, 11229, false)
let engineDir = @"D:\Research\moe-ssd-cpu\third_party\llama.cpp"
let ctx = 131072
let plans = ResizeArray<obj>()
let add name (p: EngineRunPlan) =
    let args = p.BuildServerArgs("127.0.0.1", 18097) |> Seq.toArray
    let env = p.EnvVars |> Seq.map (fun kv -> kv.Key, kv.Value) |> dict
    printfn "%s: %s\n  est %.1f tok/s, VRAM %d MiB, mneme-kv %b\n  %s" name p.BinaryServerPath p.EstimatedTokPerSec
        (if p.Gpu <> null then p.Gpu.EstVramMib else 0) p.MnemeKvActive (System.String.Join(" ", args))
    plans.Add(dict [ "name", box name; "exe", box p.BinaryServerPath; "args", box args; "env", box env ])
let q = GgufInspector.Inspect(@"D:\mnemonic-models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf")
let m = GgufInspector.Inspect(@"D:\mnemonic-models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf")
add "Q128_app_cpu" (RunPlanCalculator.Compute(q, host, 40.0, "balanced", ctx, null, engineDir, mnemeKvRamFrac = 0.20))
for preset, tag in [ 2, "gen"; 3, "max" ] do
    add ("Q128_app_" + tag) (RunPlanCalculator.Compute(q, host, 40.0, "balanced", ctx, null, engineDir, mnemeKvRamFrac = 0.20,
                                                       gpu = gpu, gpuEnabled = true, gpuPreset = preset))
add "M128_app_max" (RunPlanCalculator.Compute(m, host, 20.0, "balanced", ctx, null, engineDir, mnemeKvRamFrac = 0.20,
                                              gpu = gpu, gpuEnabled = true, gpuPreset = 3))
let json = JsonSerializer.Serialize(dict [ "plans", box plans ], JsonSerializerOptions(WriteIndented = true))
System.IO.File.WriteAllText(@"D:\Research\moe-ssd-cpu\experiments\step32_partial_offload_2026-12-10\plans_v686.json", json)
printfn "written"
