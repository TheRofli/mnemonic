"""Step 11 (mnemo v5): Live Pure-CPU + 16 GB PC RAM-Limiter + Ryzen 5 5600 (-t 5) Benchmark Suite.

Models (both on Samsung 970 EVO Plus 1TB, D:\\Research\\moe-ssd-cpu\\models\\):
  1) LiquidAI/LFM2.5-24B-A2B-Q4_K_M (13.53 GiB, 24B total / 2.3B active, 38 MoE x 64 experts top-4)
     + quantized LFM2.5-24B-A2B-DSpark-Q4_K_M.gguf (190.4 MiB)
  2) unsloth/Qwen4-35B-A3B-UD-Q4_K_M (32.77 GiB = 22.04 GiB 00001 MoE+dense + 10.73 GiB 00002 20B PLE Engram,
     40 MoE x 256 experts top-8) + quantized mtp-Qwen4-35B-A3B-Q4_0.gguf (1.00 GiB)

Binary: LLVM 23.1.7 clang-cl + lld-link Release AVX2/FMA/OpenMP (build-mnemo-clang), GPU 100% OFF.
Measures: tok/s, prompt t/s, TTFT, wall_s, Peak WS, Peak Private Commit, Windows Standby,
PhysicalDisk(1 D: E:) decode GB/s & MiB/tok, mnemo v5 stats, and 100% SHA-256 bit-exactness.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

STAGE2_DIR = Path(__file__).resolve().parents[1] / "step07_stage2_local"
sys.path.insert(0, str(STAGE2_DIR))
import bench_part2_mmap_16gb as m
import bench_part2c_cliff_proof as c2

os.environ["CUDA_VISIBLE_DEVICES"] = ""

BIN_DIR = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-clang\bin")
CLI = BIN_DIR / "llama-cli.exe"
COMP = BIN_DIR / "llama-completion.exe"

M_LFM = Path(r"D:\Research\moe-ssd-cpu\models\lfm25\LFM2.5-24B-A2B-Q4_K_M.gguf")
D_LFM = Path(r"D:\Research\moe-ssd-cpu\models\lfm25\LFM2.5-24B-A2B-DSpark-Q4_K_M.gguf")
M_Q4 = Path(r"D:\Research\moe-ssd-cpu\models\qwen4\UD-Q4_K_M\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
D_Q4 = Path(r"D:\Research\moe-ssd-cpu\models\qwen4\MTP\mtp-Qwen4-35B-A3B-Q4_0.gguf")

OUT_JSON = Path(__file__).resolve().parent / "mnemo_v5_live_results.json"

PROMPTS = {
    "prose": (
        "Explain in detail how modern NVMe SSDs implement wear leveling, garbage collection, "
        "over-provisioning, and FTL mapping tables, and how random 4KB read latency differs from "
        "256KB sequential queue depth 8 throughput under heavy host memory pressure on Windows NTFS."
    ),
    "code": (
        "Write a clean, well-documented C++17 lock-free ring buffer class template "
        "LockFreeRingBuffer<T, Capacity> using std::atomic with acquire/release memory ordering, "
        "cache-line padding to prevent false sharing, push/pop/try_push_batch methods, and a small main() unit test."
    ),
}

RE_TIMINGS = re.compile(r"\[\s*Prompt:\s*([\d.]+)\s*t/s\s*\|\s*Generation:\s*([\d.]+)\s*t/s\s*\]")


def save_json(data: dict) -> None:
    OUT_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def run_monitored_cli(
    model: Path,
    prompt: str,
    tag: str,
    extra_args: list[str],
    n_gen: int = 256,
    threads: int = 7,
    timeout_s: int = 900,
) -> dict:
    cmd = [
        str(CLI), "-m", str(model),
        "-ngl", "0", "-t", str(threads), "-td", str(threads),
        "-c", "4096", "--temp", "0", "--seed", "42",
        "-n", str(n_gen), "--single-turn", "--simple-io", "--show-timings",
        "-p", prompt,
        *extra_args,
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_MOE_SSD_")}
    env["CUDA_VISIBLE_DEVICES"] = ""

    mon = m.DiskAndMemMonitor()
    mon.start()
    time.sleep(0.25)

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", env=env,
    )
    h = m.kernel32.OpenProcess(0x0400 | 0x0010, False, proc.pid)
    peak_ws = 0
    peak_priv = 0
    timed_out = False
    try:
        while proc.poll() is None:
            if h:
                pmc = m.PROCESS_MEMORY_COUNTERS_EX()
                pmc.cb = C.sizeof(pmc)
                if m.psapi.GetProcessMemoryInfo(h, C.byref(pmc), pmc.cb):
                    peak_ws = max(peak_ws, pmc.PeakWorkingSetSize)
                    peak_priv = max(peak_priv, pmc.PrivateUsage, pmc.PeakPagefileUsage)
            if time.perf_counter() - t0 > timeout_s:
                timed_out = True
                proc.kill()
                break
            time.sleep(0.2)
        stdout, stderr = proc.communicate(timeout=30)
    finally:
        if h:
            m.kernel32.CloseHandle(h)

    wall_s = time.perf_counter() - t0
    disk_stats = mon.stop()

    prompt_tps = 0.0
    gen_tps = 0.0
    moe_ssd_lines: list[str] = []
    for line in (stdout + "\n" + stderr).splitlines():
        s = line.strip()
        if "[moe-ssd" in s:
            moe_ssd_lines.append(s)
        mm = RE_TIMINGS.search(s)
        if mm:
            prompt_tps = float(mm.group(1))
            gen_tps = float(mm.group(2))

    # Estimate decode window from end of run using n_gen / gen_tps
    decode_dur_s = (n_gen / gen_tps) if gen_tps > 0.1 else max(1.0, wall_s * 0.5)
    ttft_est_s = max(0.0, wall_s - decode_dur_s)
    dec_start_idx = max(0, len(mon.samples) - int(round(decode_dur_s)) - 1)
    decode_samples = mon.samples[dec_start_idx:] if dec_start_idx < len(mon.samples) else []
    decode_read_gib = round(sum(s["read_bytes_s"] for s in decode_samples) / (1024**3), 3)
    decode_mib_per_tok = round((decode_read_gib * 1024.0) / max(1, n_gen), 1)
    decode_mean_gb_s = round(float(np.mean([s["read_bytes_s"] for s in decode_samples])) / 1e9, 3) if decode_samples else 0.0
    decode_max_standby = round(max([s["standby_mib"] for s in decode_samples]) / 1024.0, 2) if decode_samples else 0.0

    clean_out = "\n".join(
        l for l in stdout.splitlines()
        if not l.strip().startswith("[ Prompt:") and not l.strip().startswith("Exiting...")
    ).strip()

    res = {
        "tag": tag,
        "rc": proc.returncode,
        "timed_out": timed_out,
        "threads": threads,
        "n_gen": n_gen,
        "wall_s": round(wall_s, 2),
        "ttft_est_s": round(ttft_est_s, 2),
        "prompt_tok_s": round(prompt_tps, 2),
        "gen_tok_s": round(gen_tps, 2),
        "ms_per_tok": round(1000.0 / gen_tps, 2) if gen_tps > 0 else 0.0,
        "peak_ws_gib": round(peak_ws / 1024**3, 2),
        "peak_private_commit_gib": round(peak_priv / 1024**3, 2),
        "physical_disk_D_total": disk_stats,
        "pure_decode_window": {
            "decode_read_gib": decode_read_gib,
            "decode_mib_per_tok": decode_mib_per_tok,
            "decode_mean_gb_s": decode_mean_gb_s,
            "decode_max_standby_gib": decode_max_standby,
        },
        "moe_ssd_logs": moe_ssd_lines,
        "stdout_len": len(clean_out),
        "stdout_sha256_prefix": hashlib.sha256(clean_out.encode("utf-8")).hexdigest()[:16],
        "stdout_preview": clean_out[:240],
    }
    print(
        f"  [{tag:44s}] rc={res['rc']} tg={res['gen_tok_s']:5.2f} t/s ({res['ms_per_tok']:5.1f} ms) "
        f"| wall={res['wall_s']:5.1f}s ttft~{res['ttft_est_s']:4.1f}s | ws={res['peak_ws_gib']:4.2f}G priv={res['peak_private_commit_gib']:4.2f}G "
        f"| PhysD={disk_stats['total_read_gib']:5.2f}G (dec {decode_mib_per_tok:5.1f} MiB/t @ {decode_mean_gb_s:.2f} GB/s) "
        f"| stby={decode_max_standby:.2f}G",
        flush=True,
    )
    for ml in moe_ssd_lines:
        if "[moe-ssd STATS]" in ml or "ACTIVE" in ml or "AUTO budget" in ml:
            print(f"      {ml}", flush=True)
    return res


def verify_bit_exact(name: str, model: Path, budget_mb: int, n_gen: int = 128) -> dict:
    """Strict 100% SHA-256 bit-exactness check using llama-completion -nr (-lm dio Full-RAM vs mnemo v5)."""
    p = PROMPTS["prose"]
    def _run(extra: list[str]) -> tuple[int, str, str]:
        cmd = [
            str(COMP), "-m", str(model), "-ngl", "0", "-t", "7", "-nr", "-no-cnv",
            "-c", "2048", "-n", str(n_gen), "--temp", "0", "--seed", "42",
            "-p", p, "--no-display-prompt", *extra,
        ]
        env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_MOE_SSD_")}
        env["CUDA_VISIBLE_DEVICES"] = ""
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
        return r.returncode, r.stdout, hashlib.sha256(r.stdout.encode("utf-8")).hexdigest()[:16]

    rc_s, txt_s, sha_s = _run(["--moe-ssd-mb", str(budget_mb)])
    rc_r, txt_r, sha_r = _run(["-lm", "dio", "--moe-ssd-mb", "0"])
    exact = (rc_s == 0 and rc_r == 0 and txt_s == txt_r)
    print(f"  [BIT-EXACT {name}] mnemo_{budget_mb}MB={sha_s} vs FullRAM_dio_nr={sha_r} -> EXACT={exact} (len={len(txt_s)})", flush=True)
    return {"model": name, "n_gen": n_gen, "budget_mb": budget_mb, "sha_mnemo": sha_s, "sha_fullram_nr": sha_r, "bit_exact": exact, "len": len(txt_s)}


def main() -> None:
    for p in (CLI, COMP, M_LFM, D_LFM, M_Q4, D_Q4):
        assert p.exists(), f"Missing {p}"

    results: dict = {
        "binary": str(CLI),
        "compiler": "LLVM 23.1.7 clang-cl + lld-link (AVX2/FMA/F16C/BMI2/OpenMP 5.1, static, CPU-only)",
        "host_note": (
            "Measured on Ryzen 7 5800XT (8c/16t) + 80 GB DDR4 (Zero-Commit HARDWS_MIN limiter for 16 GB PC emulation) "
            "+ Samsung 970 EVO Plus 1TB NVMe (PhysicalDisk 1 D: E:), GPU OFF. "
            "-t 5 simulates 6-core Ryzen 5 5600 (5 compute + 1 OS/IOCP), NOT yet measured on physical Ryzen 5 5600."
        ),
        "bit_exactness": {},
        "lfm25_sweep": {},
        "qwen4_sweep": {},
        "pareto_lossy": {},
        "head2head_16gb_busy": {},
    }

    # 1. 100% SHA-256 Bit-Exactness Verification (n=128, -nr, zero mmap pollution)
    print("=== 1. STRICT 100% SHA-256 BIT-EXACTNESS VERIFICATION (n=128, -nr) ===", flush=True)
    results["bit_exactness"]["lfm25"] = verify_bit_exact("LFM2.5-24B-A2B", M_LFM, 6000, n_gen=128)
    results["bit_exactness"]["qwen4"] = verify_bit_exact("Qwen4-35B-A3B", M_Q4, 6000, n_gen=128)
    save_json(results)

    # 2. LFM2.5-24B-A2B Direct I/O Sweep + Full-RAM Ceiling (-t 7 and -t 5 = R5 5600 sim, n=256)
    print("\n=== 2. LFM2.5-24B-A2B-Q4_K_M (13.53 GiB) + DSpark-Q4_K_M (190 MiB) SWEEP (n=256) ===", flush=True)
    dspark4 = ["-md", str(D_LFM), "--spec-type", "draft-dspark", "--spec-draft-n-max", "4", "--spec-draft-p-min", "0.5"]
    dspark6 = ["-md", str(D_LFM), "--spec-type", "draft-dspark", "--spec-draft-n-max", "6", "--spec-draft-p-min", "0.4"]
    lfm_cfgs = [
        ("mnemo_8000MB_nospec_t7_prose", "prose", ["--moe-ssd-mb", "8000", "--moe-ssd-stats"], 7),
        ("mnemo_8000MB_dspark4_t7_prose", "prose", ["--moe-ssd-mb", "8000", "--moe-ssd-stats", *dspark4], 7),
        ("mnemo_8000MB_dspark4_t7_code", "code", ["--moe-ssd-mb", "8000", "--moe-ssd-stats", *dspark4], 7),
        ("mnemo_6000MB_nospec_t7_prose", "prose", ["--moe-ssd-mb", "6000", "--moe-ssd-stats"], 7),
        ("mnemo_6000MB_dspark4_t7_prose", "prose", ["--moe-ssd-mb", "6000", "--moe-ssd-stats", *dspark4], 7),
        ("mnemo_6000MB_dspark4_t5_prose", "prose", ["--moe-ssd-mb", "6000", "--moe-ssd-stats", *dspark4], 5),
        ("mnemo_4000MB_dspark4_t7_prose", "prose", ["--moe-ssd-mb", "4000", "--moe-ssd-stats", *dspark4], 7),
        ("fullram_dio_nospec_t7_prose", "prose", ["-lm", "dio", "--moe-ssd-mb", "0"], 7),
        ("fullram_dio_dspark6_t7_prose", "prose", ["-lm", "dio", "--moe-ssd-mb", "0", *dspark6], 7),
        ("fullram_dio_dspark4_t7_code", "code", ["-lm", "dio", "--moe-ssd-mb", "0", *dspark4], 7),
        ("fullram_dio_nospec_t5_prose", "prose", ["-lm", "dio", "--moe-ssd-mb", "0"], 5),
        ("fullram_dio_dspark6_t5_prose", "prose", ["-lm", "dio", "--moe-ssd-mb", "0", *dspark6], 5),
        ("fullram_dio_dspark4_t5_code", "code", ["-lm", "dio", "--moe-ssd-mb", "0", *dspark4], 5),
    ]
    for tag, pkey, args, th in lfm_cfgs:
        results["lfm25_sweep"][tag] = run_monitored_cli(M_LFM, PROMPTS[pkey], tag, args, n_gen=256, threads=th)
        save_json(results)

    # 3. Qwen4-35B-A3B Direct I/O Sweep + Full-RAM Ceiling (-t 7 and -t 5 = R5 5600 sim, n=256)
    print("\n=== 3. QWEN4-35B-A3B-UD-Q4_K_M (32.77 GiB) + MTP-Q4_0 (1.00 GiB) SWEEP (n=256) ===", flush=True)
    mtp3 = ["-md", str(D_Q4), "--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-p-min", "0.5"]
    q4_cfgs = [
        ("mnemo_8000MB_mtp3_t7_prose", "prose", ["--moe-ssd-mb", "8000", "--moe-ssd-stats", *mtp3], 7),
        ("mnemo_8000MB_mtp3_t7_code", "code", ["--moe-ssd-mb", "8000", "--moe-ssd-stats", *mtp3], 7),
        ("mnemo_6000MB_nospec_t7_prose", "prose", ["--moe-ssd-mb", "6000", "--moe-ssd-stats"], 7),
        ("mnemo_6000MB_mtp3_t7_prose", "prose", ["--moe-ssd-mb", "6000", "--moe-ssd-stats", *mtp3], 7),
        ("mnemo_6000MB_mtp3_t7_code", "code", ["--moe-ssd-mb", "6000", "--moe-ssd-stats", *mtp3], 7),
        ("mnemo_6000MB_mtp3_t5_prose", "prose", ["--moe-ssd-mb", "6000", "--moe-ssd-stats", *mtp3], 5),
        ("mnemo_6000MB_mtp3_t5_code", "code", ["--moe-ssd-mb", "6000", "--moe-ssd-stats", *mtp3], 5),
        ("mnemo_4000MB_mtp3_t7_prose", "prose", ["--moe-ssd-mb", "4000", "--moe-ssd-stats", *mtp3], 7),
        ("fullram_dio_nospec_t7_prose", "prose", ["-lm", "dio", "--moe-ssd-mb", "0"], 7),
        ("fullram_dio_mtp3_t7_prose", "prose", ["-lm", "dio", "--moe-ssd-mb", "0", *mtp3], 7),
        ("fullram_dio_mtp3_t7_code", "code", ["-lm", "dio", "--moe-ssd-mb", "0", *mtp3], 7),
        ("fullram_dio_mtp3_t5_prose", "prose", ["-lm", "dio", "--moe-ssd-mb", "0", *mtp3], 5),
        ("fullram_dio_mtp3_t5_code", "code", ["-lm", "dio", "--moe-ssd-mb", "0", *mtp3], 5),
    ]
    for tag, pkey, args, th in q4_cfgs:
        results["qwen4_sweep"][tag] = run_monitored_cli(M_Q4, PROMPTS[pkey], tag, args, n_gen=256, threads=th)
        save_json(results)

    # 4. Controlled Lossy Speed-vs-Quality Pareto Points (Dynamic Top-K Pruning via --override-kv)
    print("\n=== 4. CONTROLLED LOSSY PARETO (TOP-K EXPERT PRUNING, n=256) ===", flush=True)
    pareto_cfgs = [
        ("lfm25_top3_mnemo6000_dspark4_t7", M_LFM, "prose", ["--override-kv", "lfm2moe.expert_used_count=int:3", "--moe-ssd-mb", "6000", "--moe-ssd-stats", *dspark4], 7),
        ("lfm25_top3_fullram_dspark6_t7", M_LFM, "prose", ["--override-kv", "lfm2moe.expert_used_count=int:3", "-lm", "dio", "--moe-ssd-mb", "0", *dspark6], 7),
        ("lfm25_top3_fullram_dspark6_t5", M_LFM, "prose", ["--override-kv", "lfm2moe.expert_used_count=int:3", "-lm", "dio", "--moe-ssd-mb", "0", *dspark6], 5),
        ("qwen4_top6_mnemo6000_mtp3_t7", M_Q4, "prose", ["--override-kv", "qwen4exp.expert_used_count=int:6", "--moe-ssd-mb", "6000", "--moe-ssd-stats", *mtp3], 7),
        ("qwen4_top4_mnemo6000_mtp3_t7", M_Q4, "prose", ["--override-kv", "qwen4exp.expert_used_count=int:4", "--moe-ssd-mb", "6000", "--moe-ssd-stats", *mtp3], 7),
    ]
    for tag, mdl, pkey, args, th in pareto_cfgs:
        results["pareto_lossy"][tag] = run_monitored_cli(mdl, PROMPTS[pkey], tag, args, n_gen=256, threads=th)
        save_json(results)

    # 5. LIVE HEAD-TO-HEAD INSIDE BUSY 16 GB WINDOWS PC RAM CAP (avail = 7.5 GiB, e.g. Chrome + VS Code open!)
    # Run mnemo v5 FIRST (clean NTFS, 0 Standby!), Stock -lm mmap -nr LAST!
    print("\n=== 5. LIVE 16 GB PC HEAD-TO-HEAD (avail_phys = 7.5 GiB, Zero-Commit HARDWS_MIN) ===", flush=True)
    pool = c2.build_large_readonly_pool(target_gib=78.0)
    pool = [p for p in pool if "moe-ssd-cpu" not in str(p).lower()]
    m.BALLOON_FILES = pool
    print(f"[pool] Read-only balloon pool: {sum(p.stat().st_size for p in pool)/1024**3:.2f} GiB ({len(pool)} files)", flush=True)

    limiter = m.ZeroCommitRAMLimiter()
    try:
        lim_info = limiter.acquire(target_avail_phys_gib=7.5, flush_dip_avail_gib=3.0)
        results["head2head_16gb_busy"]["limiter"] = lim_info

        # Order: ALL mnemo v5 Direct I/O runs FIRST, then Stock -lm mmap -nr LAST!
        h2h_runs = [
            # --- LFM2.5-24B-A2B (13.53 GiB) inside 7.5 GiB avail RAM ---
            ("lfm25_mnemo_auto_nospec_t7_prose", M_LFM, "prose", ["--moe-ssd-mb", "auto", "--moe-ssd-stats"], 7),
            ("lfm25_mnemo_auto_dspark4_t7_prose", M_LFM, "prose", ["--moe-ssd-mb", "auto", "--moe-ssd-stats", *dspark4], 7),
            ("lfm25_mnemo_auto_dspark4_t5_prose", M_LFM, "prose", ["--moe-ssd-mb", "auto", "--moe-ssd-stats", *dspark4], 5),
            # --- Qwen4-35B-A3B (32.77 GiB) inside 7.5 GiB avail RAM ---
            ("qwen4_mnemo_auto_nospec_t7_prose", M_Q4, "prose", ["--moe-ssd-mb", "auto", "--moe-ssd-stats"], 7),
            ("qwen4_mnemo_auto_mtp3_t7_prose", M_Q4, "prose", ["--moe-ssd-mb", "auto", "--moe-ssd-stats", *mtp3], 7),
            ("qwen4_mnemo_auto_mtp3_t7_code", M_Q4, "code", ["--moe-ssd-mb", "auto", "--moe-ssd-stats", *mtp3], 7),
            ("qwen4_mnemo_auto_mtp3_t5_prose", M_Q4, "prose", ["--moe-ssd-mb", "auto", "--moe-ssd-stats", *mtp3], 5),
            # --- Stock -lm mmap -nr LAST (will pollute Standby!) ---
            ("lfm25_stock_mmap_nr_t7_prose", M_LFM, "prose", ["-lm", "mmap", "-nr", "--moe-ssd-mb", "0"], 7),
            ("lfm25_stock_mmap_nr_t5_prose", M_LFM, "prose", ["-lm", "mmap", "-nr", "--moe-ssd-mb", "0"], 5),
            ("qwen4_stock_mmap_nr_t7_prose", M_Q4, "prose", ["-lm", "mmap", "-nr", "--moe-ssd-mb", "0"], 7),
            ("qwen4_stock_mmap_nr_t7_code", M_Q4, "code", ["-lm", "mmap", "-nr", "--moe-ssd-mb", "0"], 7),
        ]
        for tag, mdl, pkey, args, th in h2h_runs:
            r = run_monitored_cli(mdl, PROMPTS[pkey], f"16GB_{tag}", args, n_gen=256, threads=th)
            r["limiter_ws_after_gib"] = m.get_self_ws_gib()
            results["head2head_16gb_busy"][tag] = r
            save_json(results)
        lim_info["self_ws_after_all_runs_gib"] = m.get_self_ws_gib()
    finally:
        limiter.release()
        time.sleep(1.5)
        print(f"[limiter] Released! Restored mem: {m.get_mem_status()}", flush=True)
    save_json(results)
    print(f"\n[ALL DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
