// v6.8.6 release test with the installed MTP draft (what the app runs for Qwen4 when mtp-Qwen4-35B-A3B-Q4_0.gguf is present):
// CPU path, LITE and MAX at 8K and 128K, dist engines -> plans_mtp.json (srv_bench with SRV_KEEP_SPEC=1).
#r @"D:\Research\moe-ssd-cpu\app\Tests\bin\Debug\net9.0-windows\mnemonic.dll"
open System.Text.Json
open Mnemonic.App.Core

let host = HardwareInfo("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 60.0, 30, "DDR4", 3200, @"D:\", 400.0, false)
let gpu = GpuInfo(0, "NVIDIA GeForce RTX 4070 SUPER", 11997, 11229, false)
let engineDir = @"D:\Research\moe-ssd-cpu\dist\mnemonic-win64\engine"
let draft = @"D:\mnemonic-models\qwen4\mtp-Qwen4-35B-A3B-Q4_0.gguf"
let q = GgufInspector.Inspect(@"D:\mnemonic-models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf")
let plans = ResizeArray<obj>()
let add name (p: EngineRunPlan) =
    let args = p.BuildServerArgs("127.0.0.1", 18097) |> Seq.toArray
    let env = p.EnvVars |> Seq.map (fun kv -> kv.Key, kv.Value) |> dict
    let v = if p.Gpu <> null then p.Gpu.EstVramMib else 0
    printfn "%-14s mode %-6s est %5.1f tok/s VRAM %4d  %s" name (if p.Gpu <> null then p.Gpu.Mode else "-") p.EstimatedTokPerSec v
        (System.String.Join(" ", args |> Array.skipWhile (fun a -> a <> "-md") |> Array.truncate 10))
    plans.Add(dict [ "name", box name; "exe", box p.BinaryServerPath; "args", box args; "env", box env; "est_vram", box v ])
for ctx in [ 8192; 131072 ] do
    let k = sprintf "Q%d" (ctx / 1024)
    add (k + "_cpu_mtp") (RunPlanCalculator.Compute(q, host, 40.0, "balanced", ctx, draft, engineDir, mnemeKvRamFrac = 0.20))
    for preset, p in [ 0, "lite"; 2, "gen"; 3, "max" ] do
        add (k + "_" + p + "_mtp") (RunPlanCalculator.Compute(q, host, 40.0, "balanced", ctx, draft, engineDir, mnemeKvRamFrac = 0.20,
                                                              gpu = gpu, gpuEnabled = true, gpuPreset = preset))
let json = JsonSerializer.Serialize(dict [ "plans", box plans ], JsonSerializerOptions(WriteIndented = true))
System.IO.File.WriteAllText(@"D:\Research\moe-ssd-cpu\experiments\step32_partial_offload_2026-12-10\plans_mtp.json", json)
printfn "written %d plans" plans.Count
