"""Stage 2 Part 2C (Variant 2): 100% Hardware Proof of the Windows mmap Cliff
at True 4-10% Expert Cache Ratios (= 40-80 GiB MoE on a 16 GB Windows PC).

Measures live llama.cpp (-lm mmap -nr -c 4096 -t 8, n=256) at:
  1) avail_phys = 5.2 GiB (~1.6 GiB expert cache = ~9% of routed experts -> equivalent to ~45-55 GiB MoE on 16 GB PC)
  2) avail_phys = 4.2 GiB (~0.6 GiB expert cache = ~3.5% of routed experts -> equivalent to ~80+ GiB MoE on 16 GB PC)
Across TWO prompts per regime:
  - Prompt A (cohesive single-topic, identical to Part 2B for exact apples-to-apples curve)
  - Prompt B (multi-domain switching: Rust systems code + Black-Scholes derivatives + Byzantine history + QEC)
Records exact PhysicalDisk(1 D: E:) DECODE-ONLY MiB/tok, GB/s, Standby GiB, TTFT, and limiter WorkingSetSize.
Zero private commit charge, zero SSD writes!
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_part2_mmap_16gb as m

os.environ["CUDA_VISIBLE_DEVICES"] = ""

OUT_JSON = Path(__file__).resolve().parent / "stage2_part2c_cliff_proof.json"

PROMPT_COHESIVE = (
    "Write a detailed technical explanation of how virtual memory, page tables, TLB caches, "
    "NVMe queues, and Mixture-of-Experts routing interact when running large neural networks "
    "on a CPU-only personal computer with 16 GB of RAM. Include concrete numbers and trade-offs:\n\n"
)

PROMPT_MULTIDOMAIN = (
    "Answer ALL FOUR unrelated sections in one compact response without skipping any:\n"
    "1) Write a zero-copy Rust function using std::io::IoSlice for scatter-gather file reads with aligned buffers.\n"
    "2) Derive the Vega and Gamma Greeks for a European call option under Black-Scholes with continuous dividend yield q.\n"
    "3) Explain how Emperor Heraclius reorganized the Byzantine Empire into themes during the Persian war of 602-628 AD.\n"
    "4) Describe how surface code stabilizer measurements detect X and Z Pauli errors in superconducting qubits.\n\n"
)


def build_large_readonly_pool(target_gib: float = 75.0) -> list[Path]:
    """Collect distinct large read-only files on D: (strictly excluding Qwen3.6!) up to target_gib."""
    roots = [
        Path(r"D:\Research\mneme"),
        Path(r"D:\Research\MemBit"),
        Path(r"D:\AI"),
        Path(r"D:\hf_cache\hub"),
        Path(r"D:\models"),
    ]
    cands: list[tuple[int, Path]] = []
    seen_real: set[str] = set()
    for root in roots:
        if not root.exists():
            continue
        for fp in root.rglob("*"):
            try:
                if not fp.is_file():
                    continue
                if "qwen3.6" in fp.name.lower() or "moe-ssd-cpu" in str(fp).lower():
                    continue
                sz = fp.stat().st_size
                if sz < 200 * 1024 * 1024:
                    continue
                real = str(fp.resolve()).lower()
                if real in seen_real:
                    continue
                seen_real.add(real)
                cands.append((sz, fp))
            except OSError:
                continue
    cands.sort(key=lambda x: x[0], reverse=True)
    chosen: list[Path] = []
    tot = 0
    for sz, fp in cands:
        chosen.append(fp)
        tot += sz
        if tot >= target_gib * 1024**3:
            break
    return chosen


def run_prompt_256(prompt: str, tag: str, n_gen: int = 256, threads: int = 8) -> dict:
    cmd = [
        str(m.LLAMA_COMP), "-m", str(m.MODEL_PATH),
        "-ngl", "0", "-t", str(threads), "-lm", "mmap", "-nr", "-no-cnv", "-c", "4096",
        "-n", str(n_gen), "--temp", "0", "--seed", "42",
        "-p", prompt, "--no-display-prompt",
    ]
    mon = m.DiskAndMemMonitor()
    mon.start()
    time.sleep(0.3)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900,
                          env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    wall_s = time.perf_counter() - t0
    disk_stats = mon.stop()

    timings = {}
    for line in proc.stderr.splitlines():
        if "load time" in line:
            timings["load_line"] = line.strip()
            try:
                timings["load_ms"] = round(float(line.split("=")[1].split("ms")[0].strip()), 1)
            except Exception:
                pass
        elif "prompt eval time" in line:
            timings["prompt_line"] = line.strip()
            try:
                timings["prompt_ms"] = round(float(line.split("=")[1].split("ms")[0].strip()), 1)
            except Exception:
                pass
        elif "eval time" in line and "prompt" not in line:
            timings["eval_line"] = line.strip()
            try:
                timings["eval_ms"] = round(float(line.split("=")[1].split("ms")[0].strip()), 1)
                inner = line.split("(")[1]
                timings["tg_ms_per_tok"] = round(float(inner.split("ms per token")[0].strip().split()[-1]), 2)
                timings["tg_tok_s"] = round(float(inner.split(",")[1].split("tokens per second")[0].strip()), 3)
            except Exception:
                pass
        elif "total time" in line:
            timings["total_line"] = line.strip()

    decode_start_s = int(round((timings.get("load_ms", 0.0) + timings.get("prompt_ms", 0.0)) / 1000.0)) + 1
    decode_samples = mon.samples[decode_start_s:] if decode_start_s < len(mon.samples) else []
    decode_read_gib = round(sum(s["read_bytes_s"] for s in decode_samples) / (1024**3), 3)
    decode_mib_per_tok = round((decode_read_gib * 1024.0) / max(1, n_gen), 1)
    decode_mean_gb_s = round(float(np.mean([s["read_bytes_s"] for s in decode_samples])) / 1e9, 3) if decode_samples else 0.0
    decode_max_standby = round(max([s["standby_mib"] for s in decode_samples]) / 1024.0, 2) if decode_samples else 0.0
    decode_min_avail = round(min([s["avail_mib"] for s in decode_samples]) / 1024.0, 2) if decode_samples else 0.0
    stall_ms = round(timings.get("tg_ms_per_tok", 0.0) - 86.66, 2)
    ms_per_mib = round(stall_ms / max(0.1, decode_mib_per_tok), 2)

    return {
        "prompt_tag": tag,
        "rc": proc.returncode,
        "wall_s": round(wall_s, 2),
        "n_gen": n_gen,
        "timings": timings,
        "stall_vs_ram_ms": stall_ms,
        "ms_per_mib_decoded": ms_per_mib,
        "physical_disk_D_total": disk_stats,
        "pure_decode_window": {
            "start_sec_idx": decode_start_s,
            "n_decode_samples": len(decode_samples),
            "decode_read_gib": decode_read_gib,
            "decode_mib_per_tok": decode_mib_per_tok,
            "decode_mean_gb_s": decode_mean_gb_s,
            "decode_max_standby_gib": decode_max_standby,
            "decode_min_avail_gib": decode_min_avail,
        },
        "gen_preview": proc.stdout.strip()[:140],
    }


def main():
    pool = build_large_readonly_pool(target_gib=78.0)
    m.BALLOON_FILES = pool
    pool_gib = sum(p.stat().st_size for p in pool) / 1024**3
    print(f"[setup] Found {len(pool)} unique read-only files totaling {pool_gib:.2f} GiB on D: (0 Qwen3.6 files)", flush=True)
    print(f"[setup] Start mem: {m.get_mem_status()}", flush=True)

    results = {"model_path": str(m.MODEL_PATH), "pool_gib": round(pool_gib, 2), "regimes": {}}

    # Test 5.2 GiB (~9% expert cache == 45-55 GiB MoE on 16GB PC) and 4.2 GiB (~3.5% cache == 80+ GiB MoE on 16GB PC)
    for label, target_avail_gib in [
        ("cliff_avail_5.2GiB_eq_48GiB_MoE_16GB", 5.2),
        ("cliff_avail_4.2GiB_eq_80GiB_MoE_16GB", 4.2),
    ]:
        print(f"\n==================== {label} ====================", flush=True)
        limiter = m.ZeroCommitRAMLimiter()
        try:
            lim_info = limiter.acquire(target_avail_phys_gib=target_avail_gib, flush_dip_avail_gib=2.6)
            runs = []
            for ptag, ptxt in [("cohesive_n256", PROMPT_COHESIVE), ("multidomain_n256", PROMPT_MULTIDOMAIN)]:
                r = run_prompt_256(ptxt, ptag, n_gen=256, threads=8)
                r["limiter_ws_after_gib"] = m.get_self_ws_gib()
                runs.append(r)
                t = r["timings"]
                dw = r["pure_decode_window"]
                ttft = round((t.get("load_ms", 0.0) + t.get("prompt_ms", 0.0)) / 1000.0, 1)
                print(
                    f"  [{ptag:16s}] tg={t.get('tg_tok_s'):5.2f} tok/s ({t.get('tg_ms_per_tok'):6.1f} ms/tok, stall=+{r['stall_vs_ram_ms']:5.1f} ms) "
                    f"| TTFT={ttft:4.1f}s | wall={r['wall_s']}s | total_D={r['physical_disk_D_total']['total_read_gib']:5.2f} GiB "
                    f"| DECODE: {dw['decode_read_gib']:5.2f} GiB ({dw['decode_mib_per_tok']:5.1f} MiB/tok @ {dw['decode_mean_gb_s']:.2f} GB/s, {r['ms_per_mib_decoded']:.2f} ms/MiB) "
                    f"| max_standby={dw['decode_max_standby_gib']}G | lim_ws={r['limiter_ws_after_gib']}G",
                    flush=True,
                )
            lim_info["self_ws_after_all_runs_gib"] = m.get_self_ws_gib()
            results["regimes"][label] = {
                "target_avail_gib": target_avail_gib,
                "limiter": lim_info,
                "runs": runs,
            }
        finally:
            limiter.release()
            time.sleep(1.5)
            print(f"[limiter] Released! Restored mem: {m.get_mem_status()}", flush=True)

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
