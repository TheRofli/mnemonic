"""Step 10: Live Proof of GPU (~2.4-3.0 GiB VRAM) + RAM (~10 GiB) + NVMe SSD Hybrid MoE Inference!
Uses build-cuda/bin/Release/llama-completion.exe (CUDA sm_89 + AVX2 + ggml-moe-ssd v4.2).

Proves exact real-world speed, VRAM footprint (via nvidia-smi), RAM footprint, TTFT, PhysicalDisk D:,
Naive1L prefetch precision/RA, and 100% bit-exactness on:
  1) Qwen3-Next-80B-A3B-Instruct-Q4_K_M (45.09 GiB, 96.7% routed, 1.49 GiB dense -> ~2.3 GiB VRAM!)
     - Hybrid Full-RAM ceiling (-ngl 99 -ot "\.ffn_.*_exps\.=CPU" --moe-ssd-mb 0)
     - Direct I/O hybrid sweep: 8500 MiB (~10 GiB RAM total), 4000 MiB (~5.5 GiB RAM), 2000 MiB (~3.5 GiB RAM)
     - Ablation: --moe-ssd-prefetch 0 vs 1 at 8500 MiB
     - Live Head-to-Head inside 10.0 GiB avail RAM limiter (Zero-Commit HARDWS_MIN):
       Stock GPU+CPU mmap (-ngl 99 -ot "\.ffn_.*_exps\.=CPU" -lm mmap -nr) vs MOE-SSD v4.2 (-ngl 99 --moe-ssd-mb auto)
  2) Qwen3.6-35B-A3B-UD-Q4_K_M (20.61 GiB, 88.5% routed, 2.38 GiB dense -> ~3.0 GiB VRAM!)
     - Hybrid Full-RAM ceiling vs 8500 MiB (~10 GiB RAM) & 4000 MiB (~5.5 GiB RAM)
"""

from __future__ import annotations

import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import numpy as np

STAGE2_DIR = Path(__file__).resolve().parents[1] / "step07_stage2_local"
sys.path.insert(0, str(STAGE2_DIR))
import bench_part2_mmap_16gb as m
import bench_part2c_cliff_proof as c2

CUDA_COMP = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-hybrid\bin\Release\llama-completion.exe")
MODEL_80B = Path(r"D:\Research\moe-ssd-cpu\models\Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf")
MODEL_35B = Path(r"D:\Research\moe-ssd-cpu\models\Qwen3.6-35B-A3B-UD-Q4_K_M.gguf")
OUT_JSON = Path(__file__).resolve().parent / "gpu_hybrid_live_results.json"


def save_json(data: dict) -> None:
    OUT_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")


def query_vram_used_mib(pid: int) -> tuple[int, int]:
    """Return (process_vram_mib, total_gpu_vram_mib) via nvidia-smi."""
    proc_mib = 0
    tot_mib = 0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=2, stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            tot_mib = int(out.splitlines()[0].strip())
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True, timeout=2, stderr=subprocess.DEVNULL,
        ).strip()
        for line in out.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
                proc_mib = int(parts[1])
    except Exception:
        pass
    return proc_mib, tot_mib


def run_hybrid_completion(
    model_path: Path,
    prompt: str,
    tag: str,
    extra_args: list[str],
    n_gen: int = 256,
    threads: int = 7,
    ngl: int = 99,
    timeout_s: int = 900,
) -> dict:
    cmd = [
        str(CUDA_COMP), "-m", str(model_path),
        "-ngl", str(ngl), "-t", str(threads), "-lm", "mmap", "-nr", "-no-cnv", "-c", "4096",
        "-n", str(n_gen), "--temp", "0", "--seed", "42", "-v",
        "-p", prompt, "--no-display-prompt",
        *extra_args,
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_MOE_SSD_") and k != "CUDA_VISIBLE_DEVICES"}

    _, base_tot_vram_mib = query_vram_used_mib(0)
    mon = m.DiskAndMemMonitor()
    mon.start()
    time.sleep(0.3)

    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", env=env)
    out_chunks: list[str] = []
    err_chunks: list[str] = []
    def _drain(stream, bucket):
        try:
            bucket.append(stream.read())
        except Exception:
            pass
    t_out = threading.Thread(target=_drain, args=(proc.stdout, out_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_chunks), daemon=True)
    t_out.start()
    t_err.start()

    h = m.kernel32.OpenProcess(0x0400 | 0x0010, False, proc.pid)
    peak_ws = 0
    peak_priv = 0
    peak_proc_vram_mib = 0
    peak_tot_vram_mib = 0
    last_smi = 0.0
    timed_out = False
    try:
        while proc.poll() is None:
            if h:
                pmc = m.PROCESS_MEMORY_COUNTERS_EX()
                pmc.cb = C.sizeof(pmc)
                if m.psapi.GetProcessMemoryInfo(h, C.byref(pmc), pmc.cb):
                    peak_ws = max(peak_ws, pmc.PeakWorkingSetSize)
                    peak_priv = max(peak_priv, pmc.PrivateUsage, pmc.PeakPagefileUsage)
            now = time.perf_counter()
            if now - last_smi >= 1.5:
                pv, tv = query_vram_used_mib(proc.pid)
                peak_proc_vram_mib = max(peak_proc_vram_mib, pv)
                peak_tot_vram_mib = max(peak_tot_vram_mib, tv)
                last_smi = now
            if now - t0 > timeout_s:
                timed_out = True
                proc.kill()
                break
            time.sleep(0.15)
        proc.wait(timeout=30)
        t_out.join(timeout=15)
        t_err.join(timeout=15)
        stdout = "".join(out_chunks)
        stderr = "".join(err_chunks)
    finally:
        if h:
            m.kernel32.CloseHandle(h)

    wall_s = time.perf_counter() - t0
    disk_stats = mon.stop()

    timings = {}
    moe_ssd_lines = []
    cuda_buf_lines = []
    vram_breakdown = {}
    for line in stderr.splitlines():
        if "[moe-ssd" in line:
            moe_ssd_lines.append(line.strip())
        elif "CUDA0" in line and ("buffer size" in line or "KV buffer" in line or "compute buffer" in line or "RS buffer" in line or "memory_breakdown" in line):
            cuda_buf_lines.append(line.strip())
            if "memory_breakdown" in line:
                # Example: |   - CUDA0 (RTX 4070 SUPER) | 12281 = 9169 + (1839 =  1355 +     171 +     312) +        1272 |
                mm = re.search(r"\(\s*(\d+)\s*=\s*(\d+)\s*\+\s*(\d+)\s*\+\s*(\d+)\s*\)", line)
                if mm:
                    vram_breakdown = {
                        "self_mib": int(mm.group(1)),
                        "model_mib": int(mm.group(2)),
                        "context_mib": int(mm.group(3)),
                        "compute_mib": int(mm.group(4)),
                    }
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
        "vram_self_mib": vram_breakdown.get("self_mib", 0),
        "vram_breakdown": vram_breakdown,
        "vram_smi_delta_mib": max(0, peak_tot_vram_mib - base_tot_vram_mib) if peak_tot_vram_mib and base_tot_vram_mib else 0,
        "peak_proc_vram_mib": peak_proc_vram_mib,
        "peak_tot_vram_mib": peak_tot_vram_mib,
        "timings": timings,
        "ttft_s": round((timings.get("load_ms", 0.0) + timings.get("prompt_ms", 0.0)) / 1000.0, 2),
        "physical_disk_D_total": disk_stats,
        "pure_decode_window": {
            "decode_read_gib": decode_read_gib,
            "decode_mib_per_tok": decode_mib_per_tok,
            "decode_mean_gb_s": decode_mean_gb_s,
            "decode_max_standby_gib": decode_max_standby,
        },
        "cuda_buf_logs": cuda_buf_lines,
        "moe_ssd_logs": moe_ssd_lines,
        "stdout_len": len(stdout),
        "stdout_sha256_prefix": hashlib.sha256(stdout.encode("utf-8")).hexdigest()[:16],
        "stdout_text": stdout,
    }


def main():
    assert CUDA_COMP.exists(), f"Missing {CUDA_COMP}"
    assert MODEL_80B.exists(), f"Missing {MODEL_80B}"

    results = {
        "binary": str(CUDA_COMP),
        "host_note": "Ryzen 7 5800XT + RTX 4070 SUPER (offloading ONLY dense layers + KV = ~2.3-3.0 GiB VRAM, 0 experts in VRAM!) + 80 GB RAM (limited) + Samsung 970 EVO Plus 1TB (D:)",
        "qwen3_80b": {"full_ram": {}, "direct_io_sweep": {}, "head2head_10gib_ram": {}},
        "qwen36_35b": {"full_ram": {}, "direct_io_sweep": {}},
    }

    # ==================== 1. QWEN3-NEXT-80B-A3B (45.09 GiB) ====================
    print("=== 1. QWEN3-NEXT-80B-A3B HYBRID FULL-RAM CEILING (-ngl 99 -ot exps=CPU, -t 7 & -t 8) ===", flush=True)
    ref80_t7 = {}
    for ptag, ptxt in [("cohesive", c2.PROMPT_COHESIVE), ("multidomain", c2.PROMPT_MULTIDOMAIN)]:
        r = run_hybrid_completion(
            MODEL_80B, ptxt, f"80b_hybrid_fullram_t7_{ptag}",
            ["-ot", r"\.ffn_.*_exps\.=CPU", "--moe-ssd-mb", "0"], n_gen=256, threads=7,
        )
        ref80_t7[ptag] = r.pop("stdout_text")
        results["qwen3_80b"]["full_ram"][f"t7_{ptag}"] = r
        print(
            f"  [80B Hybrid Full-RAM -t 7 | {ptag:11s}] tg={r['timings'].get('tg_tok_s', 0):5.2f} tok/s ({r['timings'].get('tg_ms_per_tok', 0):5.1f} ms/tok) "
            f"| TTFT={r['ttft_s']:5.2f}s | RAM_ws={r['peak_ws_gib']:5.2f}G | VRAM={r['vram_self_mib']} MiB (dSMI={r['vram_smi_delta_mib']}) | sha={r['stdout_sha256_prefix']}",
            flush=True,
        )
        for cl in r["cuda_buf_logs"]:
            print(f"      {cl}", flush=True)
    save_json(results)

    print("\n=== 2. QWEN3-NEXT-80B-A3B GPU (~2.3 GiB) + RAM + NVMe DIRECT I/O SWEEP ===", flush=True)
    sweep80 = [
        ("hybrid_8500MB_PF0", ["--moe-ssd-mb", "8500", "--moe-ssd-prefetch", "0", "--moe-ssd-stats"], 7),
        ("hybrid_8500MB_PF1", ["--moe-ssd-mb", "8500", "--moe-ssd-prefetch", "1", "--moe-ssd-stats"], 7),
        ("hybrid_4000MB_PF1", ["--moe-ssd-mb", "4000", "--moe-ssd-prefetch", "1", "--moe-ssd-stats"], 7),
        ("hybrid_2000MB_PF1", ["--moe-ssd-mb", "2000", "--moe-ssd-prefetch", "1", "--moe-ssd-stats"], 7),
    ]
    for label, args, th in sweep80:
        results["qwen3_80b"]["direct_io_sweep"][label] = {}
        for ptag, ptxt in [("cohesive", c2.PROMPT_COHESIVE), ("multidomain", c2.PROMPT_MULTIDOMAIN)]:
            r = run_hybrid_completion(MODEL_80B, ptxt, f"80b_{label}_{ptag}", args, n_gen=256, threads=th)
            txt = r.pop("stdout_text")
            r["bit_exact_vs_hybrid_fullram_t7"] = (txt == ref80_t7[ptag])
            results["qwen3_80b"]["direct_io_sweep"][label][ptag] = r
            dw = r["pure_decode_window"]
            print(
                f"  [{label:18s} | {ptag:11s}] tg={r['timings'].get('tg_tok_s', 0):5.2f} tok/s ({r['timings'].get('tg_ms_per_tok', 0):5.1f} ms/tok) "
                f"| TTFT={r['ttft_s']:5.2f}s | RAM_ws={r['peak_ws_gib']:5.2f}G priv={r['peak_private_commit_gib']:5.2f}G | VRAM={r['vram_self_mib']} MiB "
                f"| dec={dw['decode_mib_per_tok']:5.1f} MiB/tok @ {dw['decode_mean_gb_s']:.2f} GB/s | EXACT={r['bit_exact_vs_hybrid_fullram_t7']}",
                flush=True,
            )
            for ml in r["moe_ssd_logs"]:
                print(f"      {ml}", flush=True)
        save_json(results)

    # ==================== 3. LIVE HEAD-TO-HEAD INSIDE 10.0 GiB RAM LIMITER ====================
    print("\n=== 3. LIVE HEAD-TO-HEAD ON 80B INSIDE 10.0 GiB RAM CAP + ~2.3 GiB GPU ===", flush=True)
    pool = c2.build_large_readonly_pool(target_gib=78.0)
    pool = [p for p in pool if "qwen3-next-80b" not in str(p).lower() and "moe-ssd-cpu" not in str(p).lower()]
    m.BALLOON_FILES = pool
    limiter = m.ZeroCommitRAMLimiter()
    try:
        lim_info = limiter.acquire(target_avail_phys_gib=10.0, flush_dip_avail_gib=3.0)
        results["qwen3_80b"]["head2head_10gib_ram"]["limiter"] = lim_info
        for mode_label, args, th in [
            ("STOCK_GPU_CPU_mmap", ["-ot", r"\.ffn_.*_exps\.=CPU", "--moe-ssd-mb", "0"], 8),
            ("MOE_SSD_HYBRID_8000MB", ["--moe-ssd-mb", "8000", "--moe-ssd-prefetch", "1", "--moe-ssd-stats"], 7),
            ("MOE_SSD_HYBRID_AUTO", ["--moe-ssd-mb", "auto", "--moe-ssd-prefetch", "1", "--moe-ssd-stats"], 7),
        ]:
            results["qwen3_80b"]["head2head_10gib_ram"][mode_label] = {}
            for ptag, ptxt in [("cohesive", c2.PROMPT_COHESIVE), ("multidomain", c2.PROMPT_MULTIDOMAIN)]:
                r = run_hybrid_completion(MODEL_80B, ptxt, f"80b_10G_{mode_label}_{ptag}", args, n_gen=256, threads=th)
                txt = r.pop("stdout_text")
                r["bit_exact_vs_hybrid_fullram_t7"] = (txt == ref80_t7[ptag])
                r["limiter_ws_after_gib"] = m.get_self_ws_gib()
                results["qwen3_80b"]["head2head_10gib_ram"][mode_label][ptag] = r
                dw = r["pure_decode_window"]
                print(
                    f"  [10G | {mode_label:21s} | {ptag:11s}] tg={r['timings'].get('tg_tok_s', 0):5.2f} tok/s ({r['timings'].get('tg_ms_per_tok', 0):5.1f} ms/tok) "
                    f"| TTFT={r['ttft_s']:5.2f}s | RAM_ws={r['peak_ws_gib']:5.2f}G | VRAM={r['vram_self_mib']} MiB "
                    f"| dec={dw['decode_mib_per_tok']:5.1f} MiB/tok | standby={dw['decode_max_standby_gib']}G | EXACT={r['bit_exact_vs_hybrid_fullram_t7']}",
                    flush=True,
                )
                for ml in r["moe_ssd_logs"]:
                    print(f"      {ml}", flush=True)
                save_json(results)
        lim_info["self_ws_after_all_runs_gib"] = m.get_self_ws_gib()
    finally:
        limiter.release()
        time.sleep(1.5)
        print(f"[limiter] Released! Restored mem: {m.get_mem_status()}", flush=True)
    save_json(results)

    # ==================== 4. BONUS: QWEN3.6-35B-A3B HYBRID (~3.0 GiB VRAM + 10 GiB RAM) ====================
    if MODEL_35B.exists():
        print("\n=== 4. QWEN3.6-35B-A3B HYBRID (~3.0 GiB VRAM + RAM + NVMe) ===", flush=True)
        ref35 = {}
        for ptag, ptxt in [("cohesive", c2.PROMPT_COHESIVE), ("multidomain", c2.PROMPT_MULTIDOMAIN)]:
            r = run_hybrid_completion(
                MODEL_35B, ptxt, f"35b_hybrid_fullram_t7_{ptag}",
                ["-ot", r"\.ffn_.*_exps\.=CPU", "--moe-ssd-mb", "0"], n_gen=256, threads=7,
            )
            ref35[ptag] = r.pop("stdout_text")
            results["qwen36_35b"]["full_ram"][ptag] = r
            print(
                f"  [35B Hybrid Full-RAM -t 7 | {ptag:11s}] tg={r['timings'].get('tg_tok_s', 0):5.2f} tok/s ({r['timings'].get('tg_ms_per_tok', 0):5.1f} ms/tok) "
                f"| TTFT={r['ttft_s']:5.2f}s | RAM_ws={r['peak_ws_gib']:5.2f}G | VRAM={r['vram_self_mib']} MiB",
                flush=True,
            )
        for label, args in [
            ("hybrid_8500MB_PF1", ["--moe-ssd-mb", "8500", "--moe-ssd-prefetch", "1", "--moe-ssd-stats"]),
            ("hybrid_4000MB_PF1", ["--moe-ssd-mb", "4000", "--moe-ssd-prefetch", "1", "--moe-ssd-stats"]),
        ]:
            results["qwen36_35b"]["direct_io_sweep"][label] = {}
            for ptag, ptxt in [("cohesive", c2.PROMPT_COHESIVE), ("multidomain", c2.PROMPT_MULTIDOMAIN)]:
                r = run_hybrid_completion(MODEL_35B, ptxt, f"35b_{label}_{ptag}", args, n_gen=256, threads=7)
                txt = r.pop("stdout_text")
                r["bit_exact_vs_hybrid_fullram_t7"] = (txt == ref35[ptag])
                results["qwen36_35b"]["direct_io_sweep"][label][ptag] = r
                dw = r["pure_decode_window"]
                print(
                    f"  [35B {label:18s} | {ptag:11s}] tg={r['timings'].get('tg_tok_s', 0):5.2f} tok/s ({r['timings'].get('tg_ms_per_tok', 0):5.1f} ms/tok) "
                    f"| TTFT={r['ttft_s']:5.2f}s | RAM_ws={r['peak_ws_gib']:5.2f}G | VRAM={r['vram_self_mib']} MiB "
                    f"| dec={dw['decode_mib_per_tok']:5.1f} MiB/tok | EXACT={r['bit_exact_vs_hybrid_fullram_t7']}",
                    flush=True,
                )
                for ml in r["moe_ssd_logs"]:
                    print(f"      {ml}", flush=True)
        save_json(results)

    print(f"\n[DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
