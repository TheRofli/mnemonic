"""Stage 4 Live Verification Benchmark: Patched llama.cpp (MOE-SSD Win32 IOCP Direct I/O)
vs Stock llama.cpp (-lm mmap -nr) using the EXACT SAME compiled binary!

Follows ssd-inference-benchmark/SKILL.md:
- Same binary (build-cpu/bin/Release/llama-completion.exe), same AVX2 compiler, GPU disabled!
- Verifies 100% BIT-EXACT text identity between Stock Full-RAM and MOE-SSD (B1 & C1)!
- Measures exact Process Peak Working Set, Peak Private Commit, Windows Standby Cache,
  TTFT (load + prompt), Decode tok/s (n=256), PhysicalDisk(1 D: E:) total & decode-only MiB/tok!
- Tests across:
  1) Full-RAM baseline (LLAMA_MOE_SSD_MB=0) -> exact MSVC compiler ceiling
  2) Clean 16 GB PC (8.5 GiB avail -> LLAMA_MOE_SSD_MB=4800, ~26% expert cache)
  3) Busy 16 GB PC (6.5 GiB avail -> LLAMA_MOE_SSD_MB=2800, ~15% expert cache)
  4) Tight / 48 GB MoE equiv (5.2 GiB avail -> LLAMA_MOE_SSD_MB=1400, ~7.4% expert cache)
  5) Extreme / 80 GB MoE equiv (4.2 GiB avail -> LLAMA_MOE_SSD_MB=750, ~4.0% expert cache)
- On BOTH Cohesive AND Multi-Domain n=256 prompts!
"""

from __future__ import annotations

import ctypes as C
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

STAGE2_DIR = Path(__file__).resolve().parents[1] / "step07_stage2_local"
sys.path.insert(0, str(STAGE2_DIR))
import bench_part2_mmap_16gb as m
import bench_part2c_cliff_proof as c2

os.environ["CUDA_VISIBLE_DEVICES"] = ""

PATCHED_COMP = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-cpu\bin\Release\llama-completion.exe")
MODEL_PATH = Path(r"D:\Research\moe-ssd-cpu\models\Qwen3.6-35B-A3B-UD-Q4_K_M.gguf")
OUT_JSON = Path(__file__).resolve().parent / "stage4_live_results.json"


def run_monitored_completion(
    prompt: str,
    tag: str,
    env_extra: dict[str, str],
    n_gen: int = 256,
    threads: int = 8,
    load_mode: str = "mmap",
) -> dict:
    cmd = [
        str(PATCHED_COMP), "-m", str(MODEL_PATH),
        "-ngl", "0", "-t", str(threads), "-lm", load_mode, "-nr", "-no-cnv", "-c", "4096",
        "-n", str(n_gen), "--temp", "0", "--seed", "42",
        "-p", prompt, "--no-display-prompt",
    ]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", **env_extra}
    mon = m.DiskAndMemMonitor()
    mon.start()
    time.sleep(0.3)

    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    h = m.kernel32.OpenProcess(0x0400 | 0x0010, False, proc.pid)
    peak_ws = 0
    peak_priv = 0
    try:
        while proc.poll() is None:
            if h:
                pmc = m.PROCESS_MEMORY_COUNTERS_EX()
                pmc.cb = C.sizeof(pmc)
                if m.psapi.GetProcessMemoryInfo(h, C.byref(pmc), pmc.cb):
                    peak_ws = max(peak_ws, pmc.PeakWorkingSetSize)
                    peak_priv = max(peak_priv, pmc.PrivateUsage, pmc.PeakPagefileUsage)
            time.sleep(0.15)
        stdout, stderr = proc.communicate(timeout=30)
    finally:
        if h:
            m.kernel32.CloseHandle(h)

    wall_s = time.perf_counter() - t0
    disk_stats = mon.stop()

    timings = {}
    moe_ssd_lines = []
    for line in stderr.splitlines():
        if "[moe-ssd" in line:
            moe_ssd_lines.append(line.strip())
        elif "load time" in line:
            try:
                timings["load_ms"] = round(float(line.split("=")[1].split("ms")[0].strip()), 1)
            except Exception:
                pass
        elif "prompt eval time" in line:
            try:
                timings["prompt_ms"] = round(float(line.split("=")[1].split("ms")[0].strip()), 1)
            except Exception:
                pass
        elif "eval time" in line and "prompt" not in line:
            try:
                timings["eval_ms"] = round(float(line.split("=")[1].split("ms")[0].strip()), 1)
                inner = line.split("(")[1]
                timings["tg_ms_per_tok"] = round(float(inner.split("ms per token")[0].strip().split()[-1]), 2)
                timings["tg_tok_s"] = round(float(inner.split(",")[1].split("tokens per second")[0].strip()), 3)
            except Exception:
                pass

    decode_start_s = int(round((timings.get("load_ms", 0.0) + timings.get("prompt_ms", 0.0)) / 1000.0)) + 1
    decode_samples = mon.samples[decode_start_s:] if decode_start_s < len(mon.samples) else []
    decode_read_gib = round(sum(s["read_bytes_s"] for s in decode_samples) / (1024**3), 3)
    decode_mib_per_tok = round((decode_read_gib * 1024.0) / max(1, n_gen), 1)
    decode_mean_gb_s = round(float(np.mean([s["read_bytes_s"] for s in decode_samples])) / 1e9, 3) if decode_samples else 0.0
    decode_max_standby = round(max([s["standby_mib"] for s in decode_samples]) / 1024.0, 2) if decode_samples else 0.0

    return {
        "tag": tag,
        "rc": proc.returncode,
        "wall_s": round(wall_s, 2),
        "threads": threads,
        "peak_ws_gib": round(peak_ws / 1024**3, 2),
        "peak_private_commit_gib": round(peak_priv / 1024**3, 2),
        "timings": timings,
        "ttft_s": round((timings.get("load_ms", 0.0) + timings.get("prompt_ms", 0.0)) / 1000.0, 2),
        "physical_disk_D_total": disk_stats,
        "pure_decode_window": {
            "decode_read_gib": decode_read_gib,
            "decode_mib_per_tok": decode_mib_per_tok,
            "decode_mean_gb_s": decode_mean_gb_s,
            "decode_max_standby_gib": decode_max_standby,
        },
        "moe_ssd_logs": moe_ssd_lines,
        "stdout_len": len(stdout),
        "stdout_sha256_prefix": __import__("hashlib").sha256(stdout.encode("utf-8")).hexdigest()[:16],
        "stdout_text": stdout,
    }


def main():
    assert PATCHED_COMP.exists(), f"Missing {PATCHED_COMP}"
    results = {"binary": str(PATCHED_COMP), "model": str(MODEL_PATH), "full_ram": {}, "moe_ssd_runs": {}}

    # 1. Same-binary Stock Full-RAM Ceiling (n=256 on both prompts -> exact bit-exact reference!)
    print("=== 1. SAME-BINARY STOCK FULL-RAM REFERENCE (LLAMA_MOE_SSD_MB=0, -t 8, n=256) ===", flush=True)
    ref_texts = {}
    for ptag, ptxt in [("cohesive", c2.PROMPT_COHESIVE), ("multidomain", c2.PROMPT_MULTIDOMAIN)]:
        r = run_monitored_completion(ptxt, f"stock_fullram_{ptag}", {"LLAMA_MOE_SSD_MB": "0"}, n_gen=256, threads=8)
        ref_texts[ptag] = r.pop("stdout_text")
        results["full_ram"][ptag] = r
        print(
            f"  [Full-RAM {ptag:11s}] tg={r['timings'].get('tg_tok_s'):5.2f} tok/s ({r['timings'].get('tg_ms_per_tok'):5.1f} ms/tok) "
            f"| TTFT={r['ttft_s']:4.2f}s | peak_ws={r['peak_ws_gib']}G | sha={r['stdout_sha256_prefix']}",
            flush=True,
        )

    # 2. Live MOE-SSD Direct I/O runs across exact RAM budgets (ZERO OS cache tricks — FILE_FLAG_NO_BUFFERING bypasses Standby List!)
    # Compare B1 (0 PF) vs C1 (Naive0.5L) at each budget, checking 100% BIT-EXACT match against Full-RAM ref!
    configs = [
        # (label, budget_mb, prefetch, threads)
        ("avail8.5G_4800MB_B1_noPF",   4800, 0, 7),
        ("avail8.5G_4800MB_C1_N05L",   4800, 1, 7),
        ("avail6.5G_2800MB_B1_noPF",   2800, 0, 7),
        ("avail6.5G_2800MB_C1_N05L",   2800, 1, 7),
        ("avail5.2G_1400MB_B1_noPF",   1400, 0, 7),
        ("avail5.2G_1400MB_C1_N05L",   1400, 1, 7),
        ("avail4.2G_750MB_C1_N05L",     750, 1, 7),
    ]

    print("\n=== 2. LIVE MOE-SSD DIRECT I/O (FILE_FLAG_NO_BUFFERING, 100% PHYSICAL NVMe READS) ===", flush=True)
    for label, mb, pf, th in configs:
        results["moe_ssd_runs"][label] = {}
        for ptag, ptxt in [("cohesive", c2.PROMPT_COHESIVE), ("multidomain", c2.PROMPT_MULTIDOMAIN)]:
            env_e = {
                "LLAMA_MOE_SSD_MB": str(mb),
                "LLAMA_MOE_SSD_PREFETCH": str(pf),
                "LLAMA_MOE_SSD_STATS": "1",
            }
            r = run_monitored_completion(ptxt, f"{label}_{ptag}", env_e, n_gen=256, threads=th)
            txt = r.pop("stdout_text")
            r["bit_exact_vs_fullram"] = (txt == ref_texts[ptag])
            results["moe_ssd_runs"][label][ptag] = r
            dw = r["pure_decode_window"]
            print(
                f"  [{label:26s} | {ptag:11s}] tg={r['timings'].get('tg_tok_s'):5.2f} tok/s ({r['timings'].get('tg_ms_per_tok'):5.1f} ms/tok) "
                f"| TTFT={r['ttft_s']:4.2f}s | peak_ws={r['peak_ws_gib']:4.2f}G priv={r['peak_private_commit_gib']:4.2f}G "
                f"| PhysD={r['physical_disk_D_total']['total_read_gib']:5.2f}G (dec {dw['decode_mib_per_tok']:5.1f} MiB/tok @ {dw['decode_mean_gb_s']:.2f} GB/s) "
                f"| EXACT={r['bit_exact_vs_fullram']}",
                flush=True,
            )
            for ml in r["moe_ssd_logs"]:
                print(f"      {ml}", flush=True)

    # 3. SAME-BINARY HEAD-TO-HEAD INSIDE REAL 5.2 GiB RAM LIMITER (Stock -lm mmap -nr vs MOE-SSD 1400 MiB C1!)
    print("\n=== 3. SAME-BINARY HEAD-TO-HEAD INSIDE HARD 5.2 GiB RAM LIMIT (Zero-Commit HARDWS_MIN) ===", flush=True)
    pool = c2.build_large_readonly_pool(target_gib=78.0)
    m.BALLOON_FILES = pool
    results["same_binary_5.2GiB_head2head"] = {}
    limiter = m.ZeroCommitRAMLimiter()
    try:
        lim_info = limiter.acquire(target_avail_phys_gib=5.2, flush_dip_avail_gib=2.6)
        results["same_binary_5.2GiB_head2head"]["limiter"] = lim_info

        for mode_label, env_e, th in [
            ("STOCK_mmap_nr_in_5.2GiB", {"LLAMA_MOE_SSD_MB": "0"}, 8),
            ("MOE_SSD_1400MB_C1_in_5.2GiB", {"LLAMA_MOE_SSD_MB": "1400", "LLAMA_MOE_SSD_PREFETCH": "1", "LLAMA_MOE_SSD_STATS": "1"}, 7),
        ]:
            results["same_binary_5.2GiB_head2head"][mode_label] = {}
            for ptag, ptxt in [("cohesive", c2.PROMPT_COHESIVE), ("multidomain", c2.PROMPT_MULTIDOMAIN)]:
                r = run_monitored_completion(ptxt, f"{mode_label}_{ptag}", env_e, n_gen=256, threads=th)
                txt = r.pop("stdout_text")
                r["bit_exact_vs_fullram"] = (txt == ref_texts[ptag])
                r["limiter_ws_after_gib"] = m.get_self_ws_gib()
                results["same_binary_5.2GiB_head2head"][mode_label][ptag] = r
                dw = r["pure_decode_window"]
                print(
                    f"  [{mode_label:28s} | {ptag:11s}] tg={r['timings'].get('tg_tok_s'):5.2f} tok/s ({r['timings'].get('tg_ms_per_tok'):5.1f} ms/tok) "
                    f"| TTFT={r['ttft_s']:5.2f}s | peak_ws={r['peak_ws_gib']:4.2f}G priv={r['peak_private_commit_gib']:4.2f}G "
                    f"| PhysD={r['physical_disk_D_total']['total_read_gib']:5.2f}G (dec {dw['decode_mib_per_tok']:5.1f} MiB/tok) "
                    f"| standby={dw['decode_max_standby_gib']}G | lim_ws={r['limiter_ws_after_gib']}G | EXACT={r['bit_exact_vs_fullram']}",
                    flush=True,
                )
                for ml in r["moe_ssd_logs"]:
                    print(f"      {ml}", flush=True)
        lim_info["self_ws_after_all_runs_gib"] = m.get_self_ws_gib()
    finally:
        limiter.release()
        time.sleep(1.5)
        print(f"[limiter] Released! Restored mem: {m.get_mem_status()}", flush=True)

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
