// v6.8.8 release test: the app's own llama-server plans for MiniCPM5 and Qwen4 e6 at 8K / 32K / 128K, the CPU path and the
// four GPU Assist presets, with the engines from the release package (dist), for srv_bench.py (SRV_PLANS=plans_v688.json).
#r @"D:\Research\moe-ssd-cpu\app\Tests\bin\Debug\net9.0-windows\mnemonic.dll"
open System.Text.Json
open Mnemonic.App.Core

let host = HardwareInfo("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 60.0, 30, "DDR4", 3200, @"D:\", 400.0, false)
let gpu = GpuInfo(0, "NVIDIA GeForce RTX 4070 SUPER", 11997, 11229, false)
let engineDir = @"D:\Research\moe-ssd-cpu\dist\mnemonic-win64\engine"
let plans = ResizeArray<obj>()
let add name (p: EngineRunPlan) =
    let args = p.BuildServerArgs("127.0.0.1", 18097) |> Seq.toArray
    let env = p.EnvVars |> Seq.map (fun kv -> kv.Key, kv.Value) |> dict
    let g = p.Gpu
    let desc =
        if g = null || g.Mode = "off" then "cpu"
        else sprintf "%s preset %d ub %d layers %d kvOnGpu %b kv %s kvGpuLayers %d" g.Mode g.Preset g.Ubatch g.DenseLayers g.KvOnGpu g.KvType g.KvGpuLayers
    let estPp = if g <> null && g.Mode <> "off" then g.EstPrefillTps else 0.0
    printfn "%-9s %-66s est %5.1f tok/s pp %5.0f VRAM %4d mkv %-5b mtp %b" name desc p.EstimatedTokPerSec estPp
        (if g <> null then g.EstVramMib else 0) p.MnemeKvActive p.SelfMtp
    plans.Add(dict [ "name", box name; "exe", box p.BinaryServerPath; "args", box args; "env", box env;
                     "desc", box desc; "est_tps", box p.EstimatedTokPerSec; "est_pp", box estPp;
                     "est_vram", box (if g <> null then g.EstVramMib else 0) ])
let models =
    [ "M", GgufInspector.Inspect(@"D:\mnemonic-models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf"), 20.0
      "Q", GgufInspector.Inspect(@"D:\mnemonic-models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf"), 40.0 ]
for (tag, info, ram) in models do
    for ctx in [ 8192; 32768; 131072 ] do
        let k = sprintf "%s%d" tag (ctx / 1024)
        add (k + "_cpu") (RunPlanCalculator.Compute(info, host, ram, "balanced", ctx, null, engineDir, mnemeKvRamFrac = 0.20))
        for preset, p in [ 0, "lite"; 1, "prompt"; 2, "gen"; 3, "max" ] do
            add (k + "_" + p) (RunPlanCalculator.Compute(info, host, ram, "balanced", ctx, null, engineDir, mnemeKvRamFrac = 0.20,
                                                         gpu = gpu, gpuEnabled = true, gpuPreset = preset))
let json = JsonSerializer.Serialize(dict [ "plans", box plans ], JsonSerializerOptions(WriteIndented = true))
System.IO.File.WriteAllText(@"D:\Research\moe-ssd-cpu\experiments\step33_v688_2026-12-11\plans_v688.json", json)
printfn "written %d plans" plans.Count
