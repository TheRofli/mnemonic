"""Step 12 — Stage 1 (E1 + E2 + E4 + F1/F2/F5):
A/B benchmark for Qwen4-35B-A3B-UD-Q4_K_M on Pure CPU Zen 3 + DDR4-3200:
  - E1: GGML_OPENMP=ON (PASSIVE / KMP_BLOCKTIME=1ms) vs GGML_OPENMP=OFF (--poll 0 / 10 / 50, --prio -1, --cpu-mask)
        with a live NORMAL-priority UI jitter probe (measuring Sleep(1) p50/p95/p99/max in ms; target p99 < 16 ms!)
  - E2: MTP n_max = 1 vs 2 vs 3 (p_min = 0.75 vs 0.50), embedded blk.40 vs external mtp-Q4_0 (1.00 GiB)
  - E4: Strict <= 8.0 GiB total Working Set (-ub 128, -ctk q8_0 -ctv q8_0, skipping unused blk.40) + F4 (Naive1L OFF vs ON)
"""
from __future__ import annotations

import ctypes as C
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
import numpy as np

STAGE2_DIR = Path(__file__).resolve().parents[1] / "step07_stage2_local"
sys.path.insert(0, str(STAGE2_DIR))
import bench_part2_mmap_16gb as m

CLI_OMP   = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-clang\bin\llama-cli.exe")
CLI_NOOMP = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-noomp\bin\llama-cli.exe")
M_Q4      = Path(r"D:\Research\moe-ssd-cpu\models\qwen4\UD-Q4_K_M\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
D_Q4      = Path(r"D:\Research\moe-ssd-cpu\models\qwen4\MTP\mtp-Qwen4-35B-A3B-Q4_0.gguf")
OUT_JSON  = Path(__file__).resolve().parent / "stage1_e1_e2_e4_results.json"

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


class UIJitterMonitor:
    """Measures Windows UI scheduling smoothness from a NORMAL-priority thread using Sleep(1) intervals."""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self.deltas_ms: list[float] = []
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        self.deltas_ms.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        # Request 1ms Windows timer resolution during test, then restore
        winmm = C.WinDLL("winmm")
        winmm.timeBeginPeriod(1)
        try:
            while not self._stop.is_set():
                t0 = time.perf_counter()
                time.sleep(0.005)  # 5ms target tick (simulating 200Hz input / 60Hz frame budget 16.6ms)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.deltas_ms.append(dt_ms)
        finally:
            winmm.timeEndPeriod(1)

    def stop(self) -> dict:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        if not self.deltas_ms:
            return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0, "over_16ms": 0}
        arr = np.array(self.deltas_ms)
        return {
            "n_ticks": int(len(arr)),
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "p99_ms": round(float(np.percentile(arr, 99)), 2),
            "max_ms": round(float(np.max(arr)), 2),
            "over_16ms": int(np.sum(arr > 16.6)),
        }


def save_json(data: dict) -> None:
    OUT_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def run_case(
    cli: Path,
    tag: str,
    pkey: str,
    extra: list[str],
    threads: int,
    n_gen: int = 192,
    env_extra: dict[str, str] | None = None,
) -> dict:
    cmd = [
        str(cli), "-m", str(M_Q4),
        "-ngl", "0", "-t", str(threads), "-td", str(threads),
        "-c", "4096", "--temp", "0", "--seed", "42",
        "-n", str(n_gen), "--single-turn", "--simple-io", "--show-timings",
        "-p", PROMPTS[pkey],
        *extra,
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_MOE_SSD_", "OMP_", "KMP_"))}
    env["CUDA_VISIBLE_DEVICES"] = ""
    if env_extra:
        env.update(env_extra)

    ui = UIJitterMonitor()
    mon = m.DiskAndMemMonitor()
    mon.start()
    ui.start()
    time.sleep(0.2)

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", env=env,
    )
    out_buf: list[str] = []
    err_buf: list[str] = []
    t_out = threading.Thread(target=lambda: out_buf.append(proc.stdout.read()) if proc.stdout else None, daemon=True)
    t_err = threading.Thread(target=lambda: err_buf.append(proc.stderr.read()) if proc.stderr else None, daemon=True)
    t_out.start()
    t_err.start()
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
        proc.wait(timeout=30)
        t_out.join(timeout=10)
        t_err.join(timeout=10)
        stdout = "".join(out_buf)
        stderr = "".join(err_buf)
    finally:
        if h:
            m.kernel32.CloseHandle(h)

    wall_s = time.perf_counter() - t0
    ui_stats = ui.stop()
    disk_stats = mon.stop()

    prompt_tps, gen_tps = 0.0, 0.0
    moe_lines = []
    for line in (stdout + "\n" + stderr).splitlines():
        s = line.strip()
        if "[moe-ssd" in s or "CPU compute buffer size" in s or "CPU model buffer size" in s:
            moe_lines.append(s)
        mm = RE_TIMINGS.search(s)
        if mm:
            prompt_tps = float(mm.group(1))
            gen_tps = float(mm.group(2))

    res = {
        "tag": tag,
        "rc": proc.returncode,
        "binary": cli.parent.parent.name,
        "threads": threads,
        "prompt": pkey,
        "n_gen": n_gen,
        "wall_s": round(wall_s, 2),
        "prompt_tok_s": round(prompt_tps, 2),
        "gen_tok_s": round(gen_tps, 2),
        "ms_per_tok": round(1000.0 / gen_tps, 2) if gen_tps > 0 else 0.0,
        "peak_ws_gib": round(peak_ws / 1024**3, 2),
        "peak_priv_gib": round(peak_priv / 1024**3, 2),
        "ui_jitter": ui_stats,
        "phys_disk_total_gib": disk_stats["total_read_gib"],
        "moe_lines": moe_lines,
    }
    print(
        f"  [{tag:46s}] rc={res['rc']} tg={res['gen_tok_s']:5.2f} t/s ({res['ms_per_tok']:5.1f}ms) "
        f"| wall={res['wall_s']:4.1f}s | ws={res['peak_ws_gib']:4.2f}G priv={res['peak_priv_gib']:4.2f}G "
        f"| UI p99={ui_stats['p99_ms']:4.1f}ms max={ui_stats['max_ms']:5.1f}ms (>16ms:{ui_stats['over_16ms']})",
        flush=True,
    )
    for ml in moe_lines:
        if "[moe-ssd STATS]" in ml or "ACTIVE" in ml:
            print(f"      {ml}", flush=True)
    return res


def main() -> None:
    assert CLI_OMP.exists() and CLI_NOOMP.exists(), "Missing binaries"
    results: dict = {
        "note": "Stage 1 (E1+E2+E4+F1/F2/F5): Qwen4-35B-A3B-UD-Q4_K_M on Ryzen 7 5800XT (8c/16t, Zen 3 DDR4), GPU OFF.",
        "e1_openmp_vs_threadpool": {},
        "e2_mtp_depth_and_f4": {},
        "e4_strict_8gib_ws": {},
    }

    # --- E1: OpenMP vs GGML_OPENMP=OFF (ggml_threadpool) + UI Jitter! ---
    # Test on Full-RAM (-lm dio) FIRST to isolate pure CPU barrier speedup without SSD variance,
    # AND on mnemo 4500MB (fits <= 8.0 GiB WS!) to verify real-world SSD + UI smoothness!
    print("=== E1: GGML_OPENMP=ON vs GGML_OPENMP=OFF (FULL-RAM NO-SPEC, n=192, isolates barriers!) ===", flush=True)
    e1_full = [
        ("omp_t7_active_fullram",       CLI_OMP,   ["-lm", "dio", "--moe-ssd-mb", "0"], 7, {"OMP_WAIT_POLICY": "ACTIVE"}),
        ("omp_t5_blocktime1_fullram",   CLI_OMP,   ["-lm", "dio", "--moe-ssd-mb", "0"], 5, {"KMP_BLOCKTIME": "1"}),
        ("omp_t4_passive_fullram",      CLI_OMP,   ["-lm", "dio", "--moe-ssd-mb", "0"], 4, {"OMP_WAIT_POLICY": "PASSIVE"}),
        ("noomp_t7_poll50_fullram",     CLI_NOOMP, ["-lm", "dio", "--moe-ssd-mb", "0", "--poll", "50"], 7, {}),
        ("noomp_t5_poll0_prio-1_full",  CLI_NOOMP, ["-lm", "dio", "--moe-ssd-mb", "0", "--poll", "0", "--prio", "-1"], 5, {}),
        ("noomp_t5_poll10_prio-1_full", CLI_NOOMP, ["-lm", "dio", "--moe-ssd-mb", "0", "--poll", "10", "--prio", "-1"], 5, {}),
        ("noomp_t4_poll0_prio-1_mask",  CLI_NOOMP, ["-lm", "dio", "--moe-ssd-mb", "0", "--poll", "0", "--prio", "-1", "--cpu-mask", "0x154", "--cpu-strict", "1"], 4, {}),
        ("noomp_t5_poll0_prio-1_mask",  CLI_NOOMP, ["-lm", "dio", "--moe-ssd-mb", "0", "--poll", "0", "--prio", "-1", "--cpu-mask", "0x554", "--cpu-strict", "1"], 5, {}),
    ]
    for tag, cli, extra, th, envx in e1_full:
        results["e1_openmp_vs_threadpool"][tag] = run_case(cli, tag, "prose", extra, th, n_gen=192, env_extra=envx)
        save_json(results)

    # --- E2 + F4: MTP depth (n=1 vs 2 vs 3, p_min=0.75 vs 0.50), embedded vs external Q4_0, Naive1L OFF vs ON ---
    # Using GGML_OPENMP=OFF, -t 5 --prio -1 --poll 0, -ub 128 -ctk q8_0 -ctv q8_0, mnemo 4500MB!
    print("\n=== E2 + F4: MTP DEPTH (n=1/2/3), EMBEDDED vs EXT Q4_0, NAIVE1L OFF vs ON (NOOMP, n=192) ===", flush=True)
    base_e2 = ["--moe-ssd-mb", "4500", "--moe-ssd-stats", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0", "--prio", "-1", "--poll", "0"]
    e2_cases = [
        ("noomp_m4500_nospec_pf1",            "prose", [*base_e2, "--moe-ssd-prefetch", "1"]),
        ("noomp_m4500_nospec_pf0",            "prose", [*base_e2, "--moe-ssd-prefetch", "0"]),
        ("noomp_m4500_extQ40_n1_p075_pf0",    "prose", [*base_e2, "--moe-ssd-prefetch", "0", "-md", str(D_Q4), "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.75"]),
        ("noomp_m4500_extQ40_n1_p000_pf0",    "prose", [*base_e2, "--moe-ssd-prefetch", "0", "-md", str(D_Q4), "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"]),
        ("noomp_m4500_extQ40_n2_p075_pf0",    "prose", [*base_e2, "--moe-ssd-prefetch", "0", "-md", str(D_Q4), "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.75"]),
        ("noomp_m4500_extQ40_n3_p050_pf0",    "prose", [*base_e2, "--moe-ssd-prefetch", "0", "-md", str(D_Q4), "--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-p-min", "0.5"]),
        ("noomp_m4500_extQ40_n1_p075_pf1",    "prose", [*base_e2, "--moe-ssd-prefetch", "1", "-md", str(D_Q4), "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.75"]),
        ("noomp_m4500_embMTP_n1_p075_pf0",    "prose", [*base_e2, "--moe-ssd-prefetch", "0", "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.75"]),
        ("noomp_m4500_extQ40_n1_p075_code",   "code",  [*base_e2, "--moe-ssd-prefetch", "0", "-md", str(D_Q4), "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.75"]),
        ("noomp_m4500_extQ40_n2_p075_code",   "code",  [*base_e2, "--moe-ssd-prefetch", "0", "-md", str(D_Q4), "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.75"]),
    ]
    for tag, pkey, extra in e2_cases:
        results["e2_mtp_depth_and_f4"][tag] = run_case(CLI_NOOMP, tag, pkey, extra, 5, n_gen=192)
        save_json(results)

    # --- E4: Verify exact <= 8.0 GiB total Working Set sweet spot (NOOMP, zero-lag preset) ---
    print("\n=== E4: STRICT <= 8.0 GiB TOTAL WORKING SET SWEEP (NOOMP, --prio -1 --poll 0, n=256) ===", flush=True)
    e4_cases = [
        ("8GB_m3600_extQ40_n1_t5_prose",  "prose", ["--moe-ssd-mb", "3600", "--moe-ssd-prefetch", "0", "--moe-ssd-stats", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0", "--prio", "-1", "--poll", "0", "-md", str(D_Q4), "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.75"], 5),
        ("8GB_m3600_extQ40_n1_t4_mask",   "prose", ["--moe-ssd-mb", "3600", "--moe-ssd-prefetch", "0", "--moe-ssd-stats", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0", "--prio", "-1", "--poll", "0", "--cpu-mask", "0x154", "--cpu-strict", "1", "-md", str(D_Q4), "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.75"], 4),
        ("8GB_m3600_extQ40_n1_t5_code",   "code",  ["--moe-ssd-mb", "3600", "--moe-ssd-prefetch", "0", "--moe-ssd-stats", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0", "--prio", "-1", "--poll", "0", "-md", str(D_Q4), "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.75"], 5),
        ("8GB_m4200_embMTP_n1_t5_prose",  "prose", ["--moe-ssd-mb", "4200", "--moe-ssd-prefetch", "0", "--moe-ssd-stats", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0", "--prio", "-1", "--poll", "0", "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.75"], 5),
        ("8GB_m4800_nospec_t5_prose",     "prose", ["--moe-ssd-mb", "4800", "--moe-ssd-prefetch", "0", "--moe-ssd-stats", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0", "--prio", "-1", "--poll", "0"], 5),
    ]
    for tag, pkey, extra, th in e4_cases:
        results["e4_strict_8gib_ws"][tag] = run_case(CLI_NOOMP, tag, pkey, extra, th, n_gen=256)
        save_json(results)

    print(f"\n[STAGE 1 DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
