"""Stage 1 (app): with the whole model in RAM the mnemo-kv cache goes to RAM too when it fits. The NVMe tier exists to save
RAM; in Full RAM mode there is none to save, and MiniCPM5 at 128K waited 19 ms per token on page reads (Qwen4 10-13 ms)
with 60 GB free. The user's tier (20/80 ...) still applies whenever the expert pool shares the budget (SSD mode)."""
from pathlib import Path
p = Path(r"D:\Research\moe-ssd-cpu\app\Core\RunPlanCalculator.cs")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
t = (raw[3:] if bom else raw).decode("utf-8"); crlf = "\r\n" in t; t = t.replace("\r\n", "\n")

def rep(a, b, n=1):
    global t
    assert t.count(a) == n, (t.count(a), a[:80])
    t = t.replace(a, b)

rep("""            break;
        }
        if (gpuPlan.ResidentLayers)
        {""",
"""            break;
        }

        // v6.9.1: with the whole model in RAM (no expert pool to share the budget with) the KV cache goes to RAM too when it
        // fits: the NVMe tier exists to save RAM. MiniCPM5 at 128K waited 19 ms per token on page reads with 60 GB free.
        double kvRamFracRun = effectiveKvRamFrac;
        if (mnemoKvActive && effectiveKvRamFrac < 0.999 && poolMb == 0 && info.IsMoe)
        {
            long kvAll = info.ComputeKvBytes(ctxSize, useMnemoKv: true, 1.0, maxRamPages: 0);
            double extraGib = Math.Max(0L, kvAll - kvBytes) / (1024.0 * 1024 * 1024);
            if (targetGib + extraGib <= host.AvailRamGib - 1.5)
            {
                kvRamFracRun = 1.0;
                kvBytes = Math.Max(kvBytes, kvAll);
                fixedBytes += (long)(extraGib * 1024 * 1024 * 1024);
                ramMinGib = Math.Round(ramMinGib + extraGib, 2);
                ramMaxGib = Math.Round(ramMaxGib + extraGib, 2);
                targetGib = Math.Round(targetGib + extraGib, 2);
            }
        }
        if (gpuPlan.ResidentLayers)
        {""")
rep("""            env["LLAMA_MNEMO_KV_RAM_FRAC"] = effectiveKvRamFrac.ToString("F2", CultureInfo.InvariantCulture);""",
    """            env["LLAMA_MNEMO_KV_RAM_FRAC"] = kvRamFracRun.ToString("F2", CultureInfo.InvariantCulture);""")
rep("""            if (effectiveKvRamFrac < 0.999)
            {
                env["LLAMA_MNEMO_KV_MAX_RAM_PAGES"] = "256";""",
    """            if (kvRamFracRun < 0.999)
            {
                env["LLAMA_MNEMO_KV_MAX_RAM_PAGES"] = "256";""")
for mode in ("1.0", "0.88", "0.78"):
    rep(f"EstimateKvOverheadMs(info, ctxSize, mnemoKvActive, effectiveKvRamFrac, adaptiveScale: {mode}, hostBwGbs)",
        f"EstimateKvOverheadMs(info, ctxSize, mnemoKvActive, kvRamFracRun, adaptiveScale: {mode}, hostBwGbs)")
rep("""            MnemoKvRamFraction: effectiveKvRamFrac,""", """            MnemoKvRamFraction: kvRamFracRun,""")
if crlf: t = t.replace("\n", "\r\n")
p.write_bytes((b"\xef\xbb\xbf" if bom else b"") + t.encode("utf-8"))
print("ok")
