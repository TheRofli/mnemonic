"""Stage 2 Part 2B: Decisive Steady-State (n=256) 16 GB Windows llama.cpp -lm mmap -nr Benchmark.

Why this follow-up is critical:
- In Part 2A, Windows trimmed ~7.8 GiB of idle background pages during the first squeeze, allowing
  max_standby to drift up to 11.7-12.8 GiB (larger than a real 16 GB Windows 11 PC can give to Standby!),
  and n=64 was short enough to be heavily influenced by the 58-token prompt.
- Now that idle pages are already settled (~52 GiB avail), our zero-commit HARDWS_MIN limiter pins
  exact physical RAM caps (8.5 GiB, 6.5 GiB, 5.0 GiB available for llama.cpp + Standby combined)
  with ZERO drift, and runs a 256-token real-text generation while recording per-second PhysicalDisk(1 D: E:)
  counters so we can separate load+prompt I/O from pure steady-state decode I/O!
"""

from __future__ import annotations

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

OUT_JSON = Path(__file__).resolve().parent / "stage2_part2b_steadystate256.json"

# Add 2 more existing read-only files (~6.2 GiB) so we have ~52 GiB total available for 5.0 GiB cap
EXTRA_BALLOON_FILES = [
    Path(r"D:\hf_cache\hub\models--deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B\snapshots\ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b5609\model.safetensors"),
    Path(r"D:\hf_cache\hub\models--Qwen--Qwen2.5-1.5B\snapshots\8faed761d45a263340a0528343f099c05c9a4323\model.safetensors"),
    Path(r"D:\hf_cache\hub\models--Qwen--Qwen2.5-1.5B-Instruct\snapshots\989aa7980e4cf806f80c7fef2b1adb7bc71aa306\model.safetensors"),
    Path(r"D:\Research\mneme\research\effective-params-2026-11-03\data\tokens-all.u16"),
    Path(r"D:\hf_cache\hub\models--Systran--faster-whisper-large-v3\blobs\69f74147e3334731bc3a76048724833325d2ec74642fb52620eda4c961547c8e"),
]
# Dynamically append any existing >= 1 GiB files from D:\hf_cache or D:\Research\mneme if needed
for p in EXTRA_BALLOON_FILES:
    if p.exists() and p not in m.BALLOON_FILES:
        m.BALLOON_FILES.append(p)

# Also discover any other >= 1 GiB files in D:\hf_cache (read-only, non-Qwen3.6) as fallback
hf_dir = Path(r"D:\hf_cache\hub")
if hf_dir.exists():
    for fp in sorted(hf_dir.rglob("*"), key=lambda x: x.stat().st_size if x.is_file() else 0, reverse=True):
        if fp.is_file() and fp.stat().st_size >= 1024**3 and "Qwen3.6" not in fp.name and fp not in m.BALLOON_FILES:
            # Avoid symlink/blob duplicates by skipping snapshots if blobs already added? Keep snapshots only or blobs only
            if "blobs" in fp.parts:
                m.BALLOON_FILES.append(fp)
            if sum(f.stat().st_size for f in m.BALLOON_FILES if f.exists()) > 60 * 1024**3:
                break


def run_steady_256(n_gen: int = 256, threads: int = 8) -> dict:
    prompt = (
        "Write a detailed technical explanation of how virtual memory, page tables, TLB caches, "
        "NVMe queues, and Mixture-of-Experts routing interact when running large neural networks "
        "on a CPU-only personal computer with 16 GB of RAM. Include concrete numbers and trade-offs:\n\n"
    )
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
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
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

    # Estimate PURE DECODE physical disk reads by slicing samples after (load_ms + prompt_ms)!
    decode_start_s = int(round((timings.get("load_ms", 0.0) + timings.get("prompt_ms", 0.0)) / 1000.0)) + 1
    decode_samples = mon.samples[decode_start_s:] if decode_start_s < len(mon.samples) else []
    decode_read_gib = round(sum(s["read_bytes_s"] for s in decode_samples) / (1024**3), 3)
    decode_mib_per_tok = round((decode_read_gib * 1024.0) / max(1, n_gen), 1)
    decode_mean_gb_s = round(float(np.mean([s["read_bytes_s"] for s in decode_samples])) / 1e9, 3) if decode_samples else 0.0
    decode_max_standby = round(max([s["standby_mib"] for s in decode_samples]) / 1024.0, 2) if decode_samples else 0.0

    return {
        "rc": proc.returncode,
        "wall_s": round(wall_s, 2),
        "n_gen": n_gen,
        "timings": timings,
        "physical_disk_D_total": disk_stats,
        "pure_decode_window": {
            "start_sec_idx": decode_start_s,
            "n_decode_samples": len(decode_samples),
            "decode_read_gib": decode_read_gib,
            "decode_mib_per_tok": decode_mib_per_tok,
            "decode_mean_gb_s": decode_mean_gb_s,
            "decode_max_standby_gib": decode_max_standby,
        },
        "gen_preview": proc.stdout.strip()[:140],
    }


def main():
    avail_pool_gib = sum(f.stat().st_size for f in m.BALLOON_FILES if f.exists()) / 1024**3
    print(f"[setup] Read-only balloon file pool: {avail_pool_gib:.2f} GiB across {sum(f.exists() for f in m.BALLOON_FILES)} files", flush=True)
    print(f"[setup] Current mem: {m.get_mem_status()}", flush=True)

    results = {"model_path": str(m.MODEL_PATH), "regimes": {}}
    # Test clean 16GB PC (8.5 GiB free), realistic busy 16GB PC (6.5 GiB free), tight 16GB PC (5.0 GiB free)
    for label, target_avail_gib in [
        ("steady256_avail_8.5GiB_clean_16GB", 8.5),
        ("steady256_avail_6.5GiB_busy_16GB", 6.5),
        ("steady256_avail_5.0GiB_tight_16GB", 5.0),
    ]:
        print(f"\n==================== {label} ====================", flush=True)
        limiter = m.ZeroCommitRAMLimiter()
        try:
            lim_info = limiter.acquire(target_avail_phys_gib=target_avail_gib, flush_dip_avail_gib=3.0)
            # Run 2 back-to-back 256-token generations: rep1=cold, rep2=warm-within-cap!
            reps = []
            for rep in range(2):
                r = run_steady_256(n_gen=256, threads=8)
                r["limiter_ws_after_gib"] = m.get_self_ws_gib()
                reps.append(r)
                t = r["timings"]
                dw = r["pure_decode_window"]
                print(
                    f"  [n=256 rep={rep+1}/2] tg={t.get('tg_tok_s')} tok/s ({t.get('tg_ms_per_tok')} ms/tok) | "
                    f"wall={r['wall_s']}s | total_D={r['physical_disk_D_total']['total_read_gib']:.2f} GiB | "
                    f"DECODE-ONLY: {dw['decode_read_gib']:.2f} GiB ({dw['decode_mib_per_tok']:.1f} MiB/tok, {dw['decode_mean_gb_s']:.2f} GB/s) | "
                    f"max_standby={dw['decode_max_standby_gib']} GiB | limiter_ws={r['limiter_ws_after_gib']} GiB",
                    flush=True,
                )
            lim_info["self_ws_after_all_runs_gib"] = m.get_self_ws_gib()
            results["regimes"][label] = {
                "target_avail_gib": target_avail_gib,
                "limiter": lim_info,
                "reps_n256": reps,
            }
        finally:
            limiter.release()
            time.sleep(1.5)
            print(f"[limiter] Released! Restored mem: {m.get_mem_status()}", flush=True)

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
