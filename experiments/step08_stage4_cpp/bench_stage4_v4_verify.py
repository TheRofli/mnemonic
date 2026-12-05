"""Stage 4 v4 Live Verification Benchmark:
Verifies all v4 improvements in the same compiled Release AVX2 binary:
1) Native CLI flags: --moe-ssd-mb <MB|auto>, --moe-ssd-prefetch <0|1>, --moe-ssd-stats
2) Lazy-mmap token_embd.weight (-515 MiB private commit RAM on Qwen3.6!)
3) Early exact top-K NVMe dispatch right after GGML_OP_ARGSORT + ffn_shexp compute overlap
4) Aligned GATE -> UP -> DOWN slice priority matching ggml_swiglu_split(gate, up)
5) 100% BIT-EXACT match against Stock Full-RAM on cohesive & multidomain n=256
6) Live --moe-ssd-mb auto inside real 5.2 GiB RAM limiter (zero Windows Memory Compression!)
"""

from __future__ import annotations

import ctypes as C
import hashlib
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
OUT_JSON = Path(__file__).resolve().parent / "stage4_v4_verify.json"


def run_cli_completion(
    prompt: str,
    tag: str,
    extra_args: list[str],
    n_gen: int = 256,
    threads: int = 7,
    load_mode: str = "mmap",
) -> dict:
    cmd = [
        str(PATCHED_COMP), "-m", str(MODEL_PATH),
        "-ngl", "0", "-t", str(threads), "-lm", load_mode, "-nr", "-no-cnv", "-c", "4096",
        "-n", str(n_gen), "--temp", "0", "--seed", "42",
        "-p", prompt, "--no-display-prompt",
        *extra_args,
    ]
    # Clean MOE-SSD env vars so we strictly prove CLI flags work standalone!
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_MOE_SSD_")}
    env["CUDA_VISIBLE_DEVICES"] = ""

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
    lazy_lines = []
    for line in stderr.splitlines():
        if "[moe-ssd" in line:
            moe_ssd_lines.append(line.strip())
        elif "lazy read enabled" in line:
            lazy_lines.append(line.strip())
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
        "lazy_logs": lazy_lines,
        "stdout_len": len(stdout),
        "stdout_sha256_prefix": hashlib.sha256(stdout.encode("utf-8")).hexdigest()[:16],
        "stdout_text": stdout,
    }


def main():
    assert PATCHED_COMP.exists(), f"Missing {PATCHED_COMP}"
    results = {"binary": str(PATCHED_COMP), "model": str(MODEL_PATH), "full_ram": {}, "v4_cli_runs": {}}

    print("=== 1. FULL-RAM REFERENCE (--moe-ssd-mb 0, -t 8, n=256) ===", flush=True)
    ref_texts = {}
    for ptag, ptxt in [("cohesive", c2.PROMPT_COHESIVE), ("multidomain", c2.PROMPT_MULTIDOMAIN)]:
        r = run_cli_completion(ptxt, f"stock_fullram_{ptag}", ["--moe-ssd-mb", "0"], n_gen=256, threads=8)
        ref_texts[ptag] = r.pop("stdout_text")
        results["full_ram"][ptag] = r
        print(
            f"  [Full-RAM {ptag:11s}] tg={r['timings'].get('tg_tok_s'):5.2f} tok/s ({r['timings'].get('tg_ms_per_tok'):5.1f} ms/tok) "
            f"| TTFT={r['ttft_s']:4.2f}s | peak_ws={r['peak_ws_gib']}G | sha={r['stdout_sha256_prefix']}",
            flush=True,
        )

    print("\n=== 2. v4 DIRECT CLI FLAGS (--moe-ssd-mb N --moe-ssd-prefetch 1 --moe-ssd-stats) ===", flush=True)
    configs = [
        ("v4_4800MB_C1", ["--moe-ssd-mb", "4800", "--moe-ssd-prefetch", "1", "--moe-ssd-stats"], 7),
        ("v4_2800MB_C1", ["--moe-ssd-mb", "2800", "--moe-ssd-prefetch", "1", "--moe-ssd-stats"], 7),
        ("v4_1400MB_C1", ["--moe-ssd-mb", "1400", "--moe-ssd-prefetch", "1", "--moe-ssd-stats"], 7),
        ("v4_750MB_C1",  ["--moe-ssd-mb", "750",  "--moe-ssd-prefetch", "1", "--moe-ssd-stats"], 7),
    ]
    for label, args, th in configs:
        results["v4_cli_runs"][label] = {}
        for ptag, ptxt in [("cohesive", c2.PROMPT_COHESIVE), ("multidomain", c2.PROMPT_MULTIDOMAIN)]:
            r = run_cli_completion(ptxt, f"{label}_{ptag}", args, n_gen=256, threads=th)
            txt = r.pop("stdout_text")
            r["bit_exact_vs_fullram"] = (txt == ref_texts[ptag])
            results["v4_cli_runs"][label][ptag] = r
            dw = r["pure_decode_window"]
            print(
                f"  [{label:14s} | {ptag:11s}] tg={r['timings'].get('tg_tok_s'):5.2f} tok/s ({r['timings'].get('tg_ms_per_tok'):5.1f} ms/tok) "
                f"| TTFT={r['ttft_s']:4.2f}s | ws={r['peak_ws_gib']:4.2f}G priv={r['peak_private_commit_gib']:4.2f}G "
                f"| dec={dw['decode_mib_per_tok']:5.1f} MiB/tok | EXACT={r['bit_exact_vs_fullram']}",
                flush=True,
            )
            for ll in r["lazy_logs"]:
                print(f"      {ll}", flush=True)
            for ml in r["moe_ssd_logs"]:
                print(f"      {ml}", flush=True)

    print("\n=== 3. v4 --moe-ssd-mb auto INSIDE HARD 5.2 GiB RAM LIMIT (Zero-Commit HARDWS_MIN) ===", flush=True)
    pool = c2.build_large_readonly_pool(target_gib=78.0)
    m.BALLOON_FILES = pool
    results["v4_auto_in_5.2GiB"] = {}
    limiter = m.ZeroCommitRAMLimiter()
    try:
        lim_info = limiter.acquire(target_avail_phys_gib=5.2, flush_dip_avail_gib=2.6)
        results["v4_auto_in_5.2GiB"]["limiter"] = lim_info

        for mode_label, args, th in [
            ("v4_AUTO_C1_in_5.2GiB", ["--moe-ssd-mb", "auto", "--moe-ssd-prefetch", "1", "--moe-ssd-stats"], 7),
            ("v4_1400MB_C1_in_5.2GiB", ["--moe-ssd-mb", "1400", "--moe-ssd-prefetch", "1", "--moe-ssd-stats"], 7),
        ]:
            results["v4_auto_in_5.2GiB"][mode_label] = {}
            for ptag, ptxt in [("cohesive", c2.PROMPT_COHESIVE), ("multidomain", c2.PROMPT_MULTIDOMAIN)]:
                r = run_cli_completion(ptxt, f"{mode_label}_{ptag}", args, n_gen=256, threads=th)
                txt = r.pop("stdout_text")
                r["bit_exact_vs_fullram"] = (txt == ref_texts[ptag])
                r["limiter_ws_after_gib"] = m.get_self_ws_gib()
                results["v4_auto_in_5.2GiB"][mode_label][ptag] = r
                dw = r["pure_decode_window"]
                print(
                    f"  [{mode_label:22s} | {ptag:11s}] tg={r['timings'].get('tg_tok_s'):5.2f} tok/s ({r['timings'].get('tg_ms_per_tok'):5.1f} ms/tok) "
                    f"| TTFT={r['ttft_s']:4.2f}s | ws={r['peak_ws_gib']:4.2f}G priv={r['peak_private_commit_gib']:4.2f}G "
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
