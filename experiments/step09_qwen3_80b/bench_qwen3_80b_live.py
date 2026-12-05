"""Phase C (Step 09): Live Killer-Proof Benchmark on Qwen3-Next-80B-A3B-Instruct-Q4_K_M (45.09 GiB)!
Same compiled MSVC Release AVX2 binary (llama-completion.exe, b12499 + ggml-moe-ssd v4.1), GPU disabled.

Tests:
1) Exact GGUF structural layout audit (48 layers, 512 experts, top-10, routed vs non-routed GiB).
2) Same-binary Full-RAM ceiling & 100% Bit-Exact SHA-256 reference on 80 GB host (--moe-ssd-mb 0, -t 8, n=256).
3) Pure Direct I/O sweep across 16 GB PC cache budgets (4000 / 2000 / 1100 MiB) on cohesive & multidomain n=256.
4) LIVE SAME-BINARY HEAD-TO-HEAD inside real 16 GB Windows PC RAM caps (Zero-Commit HARDWS_MIN limiter):
   - Clean 16 GB PC (avail_phys = 8.5 GiB): Stock -lm mmap -nr (-t 8) vs MOE-SSD v4.1 --moe-ssd-mb auto (-t 7)
   - Busy  16 GB PC (avail_phys = 6.5 GiB): Stock -lm mmap -nr (-t 8) vs MOE-SSD v4.1 --moe-ssd-mb auto (-t 7)
Records tok/s, ms/tok, TTFT, Peak WS, Peak Private Commit, Windows Standby Cache,
PhysicalDisk(1 D: E:) decode MiB/tok & GB/s, Naive0.5L precision/RA, and 100% BIT-EXACT match!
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
import bench_part1_ram_and_nvme as p1
import bench_part2_mmap_16gb as m
import bench_part2c_cliff_proof as c2

os.environ["CUDA_VISIBLE_DEVICES"] = ""

PATCHED_COMP = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-cpu\bin\Release\llama-completion.exe")
MODEL_PATH = Path(r"D:\Research\moe-ssd-cpu\models\Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf")
OUT_JSON = Path(__file__).resolve().parent / "qwen3_80b_live_results.json"


def save_json(data: dict) -> None:
    OUT_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")


def run_cli_completion(
    prompt: str,
    tag: str,
    extra_args: list[str],
    n_gen: int = 256,
    threads: int = 7,
    load_mode: str = "mmap",
    timeout_s: int = 1200,
) -> dict:
    cmd = [
        str(PATCHED_COMP), "-m", str(MODEL_PATH),
        "-ngl", "0", "-t", str(threads), "-lm", load_mode, "-nr", "-no-cnv", "-c", "4096",
        "-n", str(n_gen), "--temp", "0", "--seed", "42",
        "-p", prompt, "--no-display-prompt",
        *extra_args,
    ]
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
        "timed_out": timed_out,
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
        "stdout_sha256_prefix": hashlib.sha256(stdout.encode("utf-8")).hexdigest()[:16],
        "stdout_preview": stdout[:200],
        "stdout_text": stdout,
    }


def main():
    assert PATCHED_COMP.exists(), f"Missing {PATCHED_COMP}"
    assert MODEL_PATH.exists(), f"Missing {MODEL_PATH}"

    results = {
        "binary": str(PATCHED_COMP),
        "model": str(MODEL_PATH),
        "host_note": "Ryzen 7 5800XT (8c/16t) + 80 GB RAM (Zero-Commit HARDWS_MIN limited) + Samsung 970 EVO Plus 1TB (D:), GPU OFF",
        "gguf_layout": {},
        "full_ram": {},
        "direct_io_sweep": {},
        "head2head_16gb_caps": {},
    }

    # 1. Exact GGUF Structural Audit
    print("=== 1. GGUF STRUCTURAL AUDIT (Qwen3-Next-80B-A3B-Instruct-Q4_K_M) ===", flush=True)
    layout = p1.inspect_gguf_layout(MODEL_PATH)
    results["gguf_layout"] = layout
    print(
        f"  File={layout['file_gib']:.3f} GiB | routed={layout['routed_experts_gib']:.3f} GiB ({layout['routed_share_pct']:.2f}%) "
        f"| non_routed={layout['non_routed_gib']:.3f} GiB | single_expert={layout['single_expert_mib_mean']:.4f} MiB "
        f"| types={layout['routed_type_hist']} | 4K_aligned={layout['routed_tensors_4k_aligned']}",
        flush=True,
    )
    print(f"  Meta: {layout['meta_sample']}", flush=True)
    save_json(results)

    # 2. Same-Binary Stock Full-RAM Reference (fits inside 80 GB host RAM -> exact ceiling & bit-exact SHA-256!)
    print("\n=== 2. SAME-BINARY FULL-RAM REFERENCE (--moe-ssd-mb 0, -t 8, n=256) ===", flush=True)
    ref_texts = {}
    for ptag, ptxt in [("cohesive", c2.PROMPT_COHESIVE), ("multidomain", c2.PROMPT_MULTIDOMAIN)]:
        r = run_cli_completion(ptxt, f"fullram_{ptag}", ["--moe-ssd-mb", "0"], n_gen=256, threads=8)
        ref_texts[ptag] = r.pop("stdout_text")
        results["full_ram"][ptag] = r
        print(
            f"  [Full-RAM {ptag:11s}] tg={r['timings'].get('tg_tok_s', 0):5.2f} tok/s ({r['timings'].get('tg_ms_per_tok', 0):6.1f} ms/tok) "
            f"| TTFT={r['ttft_s']:5.2f}s | ws={r['peak_ws_gib']}G priv={r['peak_private_commit_gib']}G | sha={r['stdout_sha256_prefix']}",
            flush=True,
        )
    save_json(results)

    # 3. Direct I/O Sweep (no limiter, 100% physical NVMe reads via FILE_FLAG_NO_BUFFERING)
    print("\n=== 3. LIVE MOE-SSD v4.1 DIRECT I/O SWEEP ON 80B-A3B (n=256, -t 7) ===", flush=True)
    sweep_cfgs = [
        ("v41_4000MB_C1", ["--moe-ssd-mb", "4000", "--moe-ssd-prefetch", "1", "--moe-ssd-stats"], 7),
        ("v41_2000MB_C1", ["--moe-ssd-mb", "2000", "--moe-ssd-prefetch", "1", "--moe-ssd-stats"], 7),
        ("v41_1100MB_C1", ["--moe-ssd-mb", "1100", "--moe-ssd-prefetch", "1", "--moe-ssd-stats"], 7),
    ]
    for label, args, th in sweep_cfgs:
        results["direct_io_sweep"][label] = {}
        for ptag, ptxt in [("cohesive", c2.PROMPT_COHESIVE), ("multidomain", c2.PROMPT_MULTIDOMAIN)]:
            r = run_cli_completion(ptxt, f"{label}_{ptag}", args, n_gen=256, threads=th)
            txt = r.pop("stdout_text")
            r["bit_exact_vs_fullram"] = (txt == ref_texts[ptag])
            results["direct_io_sweep"][label][ptag] = r
            dw = r["pure_decode_window"]
            print(
                f"  [{label:14s} | {ptag:11s}] tg={r['timings'].get('tg_tok_s', 0):5.2f} tok/s ({r['timings'].get('tg_ms_per_tok', 0):6.1f} ms/tok) "
                f"| TTFT={r['ttft_s']:5.2f}s | ws={r['peak_ws_gib']:4.2f}G priv={r['peak_private_commit_gib']:4.2f}G "
                f"| PhysD={r['physical_disk_D_total']['total_read_gib']:6.2f}G (dec {dw['decode_mib_per_tok']:5.1f} MiB/tok @ {dw['decode_mean_gb_s']:.2f} GB/s) "
                f"| EXACT={r['bit_exact_vs_fullram']}",
                flush=True,
            )
            for ml in r["moe_ssd_logs"]:
                print(f"      {ml}", flush=True)
        save_json(results)

    # 4. LIVE SAME-BINARY HEAD-TO-HEAD INSIDE REAL 16 GB WINDOWS PC RAM CAPS!
    pool = c2.build_large_readonly_pool(target_gib=78.0)
    # Double-check our 80B model is NEVER in the balloon pool
    pool = [p for p in pool if "qwen3-next-80b" not in str(p).lower() and "moe-ssd-cpu" not in str(p).lower()]
    m.BALLOON_FILES = pool
    print(f"\n[pool] Read-only balloon pool size: {sum(p.stat().st_size for p in pool)/1024**3:.2f} GiB across {len(pool)} files", flush=True)

    for reg_name, target_avail, dip_avail in [
        ("clean_16gb_avail_8.5GiB", 8.5, 3.0),
        ("busy_16gb_avail_6.5GiB", 6.5, 2.8),
    ]:
        print(f"\n=== 4. HEAD-TO-HEAD INSIDE {reg_name} (Zero-Commit HARDWS_MIN) ===", flush=True)
        results["head2head_16gb_caps"][reg_name] = {}
        limiter = m.ZeroCommitRAMLimiter()
        try:
            lim_info = limiter.acquire(target_avail_phys_gib=target_avail, flush_dip_avail_gib=dip_avail)
            results["head2head_16gb_caps"][reg_name]["limiter"] = lim_info

            for mode_label, args, th in [
                ("STOCK_mmap_nr", ["--moe-ssd-mb", "0"], 8),
                ("MOE_SSD_v41_AUTO", ["--moe-ssd-mb", "auto", "--moe-ssd-prefetch", "1", "--moe-ssd-stats"], 7),
            ]:
                results["head2head_16gb_caps"][reg_name][mode_label] = {}
                for ptag, ptxt in [("cohesive", c2.PROMPT_COHESIVE), ("multidomain", c2.PROMPT_MULTIDOMAIN)]:
                    r = run_cli_completion(ptxt, f"{reg_name}_{mode_label}_{ptag}", args, n_gen=256, threads=th)
                    txt = r.pop("stdout_text")
                    r["bit_exact_vs_fullram"] = (txt == ref_texts[ptag])
                    r["limiter_ws_after_gib"] = m.get_self_ws_gib()
                    results["head2head_16gb_caps"][reg_name][mode_label][ptag] = r
                    dw = r["pure_decode_window"]
                    print(
                        f"  [{reg_name} | {mode_label:16s} | {ptag:11s}] tg={r['timings'].get('tg_tok_s', 0):5.2f} tok/s ({r['timings'].get('tg_ms_per_tok', 0):6.1f} ms/tok) "
                        f"| TTFT={r['ttft_s']:5.2f}s | ws={r['peak_ws_gib']:5.2f}G priv={r['peak_private_commit_gib']:4.2f}G "
                        f"| PhysD={r['physical_disk_D_total']['total_read_gib']:6.2f}G (dec {dw['decode_mib_per_tok']:5.1f} MiB/tok) "
                        f"| standby={dw['decode_max_standby_gib']}G | lim_ws={r['limiter_ws_after_gib']}G | EXACT={r['bit_exact_vs_fullram']}",
                        flush=True,
                    )
                    for ml in r["moe_ssd_logs"]:
                        print(f"      {ml}", flush=True)
                    save_json(results)
            lim_info["self_ws_after_all_runs_gib"] = m.get_self_ws_gib()
        finally:
            limiter.release()
            time.sleep(1.5)
            print(f"[limiter] Released {reg_name}! Restored mem: {m.get_mem_status()}", flush=True)
        save_json(results)

    print(f"\n[DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
