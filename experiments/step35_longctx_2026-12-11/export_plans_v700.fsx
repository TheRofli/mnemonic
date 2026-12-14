// v7.0.0 release plans: MiniCPM5 (Q4_K E5), mneme-1 Preview (Q4_K E5), and Qwen4 (E6 Q3_K), Balanced,
// at the default 4K context, 32K and 128K: SSD, Full RAM (CPU), and Full RAM + each GPU Assist preset.
#r @"D:\Research\moe-ssd-cpu\app\Tests\bin\Debug\net9.0-windows\mnemonic.dll"
open System.Text.Json
open Mnemonic.App.Core

let host = HardwareInfo("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 60.0, 30, "DDR4", 3200, @"D:\", 400.0, false)
let gpu = GpuInfo(0, "NVIDIA GeForce RTX 4070 SUPER", 11997, 11229, false)
let engineDir = @"D:\Research\moe-ssd-cpu\third_party\llama.cpp"
let plans = ResizeArray<obj>()
let add name (p: EngineRunPlan) =
    let args = p.BuildServerArgs("127.0.0.1", 18097) |> Seq.toArray
    let env = p.EnvVars |> Seq.map (fun kv -> kv.Key, kv.Value) |> dict
    let g = p.Gpu
    let desc =
        if g = null || g.Mode = "off" then "cpu"
        elif g.KvGpuSparse then sprintf "%s preset %d ub %d layers %d kvOnGpu false kv k8v4 kvGpuSparse true" g.Mode g.Preset g.Ubatch g.DenseLayers
        else sprintf "%s preset %d ub %d layers %d kvOnGpu %b kv %s kvGpuLayers %d" g.Mode g.Preset g.Ubatch g.DenseLayers g.KvOnGpu g.KvType g.KvGpuLayers
    let estPp = if g <> null && g.Mode <> "off" then g.EstPrefillTps else 0.0
    printfn "%-10s %-66s est %5.1f tok/s pp %5.0f VRAM %4d mkv %-5b mtp %-5b t %s" name desc p.EstimatedTokPerSec estPp
        (if g <> null then g.EstVramMib else 0) p.MnemoKvActive p.SelfMtp (args.[(Array.findIndex ((=) "-t") args) + 1])
    plans.Add(dict [ "name", box name; "exe", box p.BinaryServerPath; "args", box args; "env", box env;
                     "desc", box desc; "est_tps", box p.EstimatedTokPerSec; "est_pp", box estPp;
                     "est_vram", box (if g <> null then g.EstVramMib else 0) ])
let models =
    [ "M", GgufInspector.Inspect(@"D:\mnemonic-models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf"), 6.0, 20.0
      "N", GgufInspector.Inspect(@"D:\mnemonic-models\mneme1\mneme-1-15B-A2.5B-preview-Q4_K_exps.gguf"), 6.0, 20.0
      "Q", GgufInspector.Inspect(@"D:\mnemonic-models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf"), 9.0, 40.0 ]
for (tag, info, ramSsd, ramFull) in models do
    for ctx in [ 4096; 32768; 131072 ] do
        let k = sprintf "%s%d" tag (ctx / 1024)
        add (k + "_ssd") (RunPlanCalculator.Compute(info, host, ramSsd, "balanced", ctx, null, engineDir))
        add (k + "_ram") (RunPlanCalculator.Compute(info, host, ramFull, "balanced", ctx, null, engineDir))
        for preset, p in [ 0, "lite"; 1, "prompt"; 2, "gen"; 3, "max" ] do
            add (k + "_" + p) (RunPlanCalculator.Compute(info, host, ramFull, "balanced", ctx, null, engineDir,
                                                         gpu = gpu, gpuEnabled = true, gpuPreset = preset))
let json = JsonSerializer.Serialize(dict [ "plans", box plans ], JsonSerializerOptions(WriteIndented = true))
System.IO.File.WriteAllText(@"D:\Research\moe-ssd-cpu\experiments\step35_longctx_2026-12-11\plans_v700.json", json)
printfn "written %d plans" plans.Count
for s in ModelCatalog.Scan(@"D:\mnemonic-models") do
    printfn "SCAN %-10s installed=%-5b e5=%-5b path=%s" s.Spec.Id s.IsInstalled s.IsOptimizedE5 (if isNull s.InstalledPath then "-" else s.InstalledPath)
