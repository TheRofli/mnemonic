"""Phase C — Peer-Review-Grade Head-to-Head Competitor Benchmark Suite:
  mnemonic v6.0 (Win32 IOCP Direct I/O) vs Clean Stock llama.cpp (dd002b91 mmap) vs Swap-MoE (ek15072809/Swap-MoE)
  Compiled with the EXACT SAME portable LLVM 23.1.7 clang-cl + lld-link + GGML_OPENMP=ON + AVX2/FMA/F16C/BMI2/LLAMAFILE.

  Parts:
    1. Qwen4-35B-A3B under strict 6.5 GiB ZeroCommitRAMLimiter (Busy 16 GB Windows PC emulation):
       Pure I/O engine vs I/O engine (exact same UD-Q4_K_M file, NO-SPEC) + Full-stack mnemonic v6.0
    2. Qwen4-35B-A3B under strict 8.5 GiB ZeroCommitRAMLimiter (Clean 16 GB Windows PC emulation):
       Pure I/O engine vs I/O engine + Full-stack mnemonic v6.0 (V2a + E6 Turbo-8G)
    3. Swap-MoE --expert-fixation 2 & 4 real 4,096-token KLD quality audit vs mnemonic Dynamic Tail-Skip
    4. MiniCPM5-15B-A2.5B under strict 4.5 GiB ZeroCommitRAMLimiter (Stock mmap vs mnemonic v6.0 lossless & Tail-Skip)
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

STAGE2_DIR  = Path(r"D:\Research\moe-ssd-cpu\experiments\step07_stage2_local")
STAGE12_DIR = Path(r"D:\Research\moe-ssd-cpu\experiments\step12_qwen4_opt")
STAGE14_DIR = Path(r"D:\Research\moe-ssd-cpu\experiments\step14_qwen4_e5")
sys.path.insert(0, str(STAGE2_DIR))
sys.path.insert(0, str(STAGE12_DIR))
sys.path.insert(0, str(STAGE14_DIR))

import bench_part2_mmap_16gb as m
from bench_stage1_e1_e2_e4 import UIJitterMonitor, RE_TIMINGS
from bench_e5_kld import parse_kld_output

ROOT        = Path(r"D:\Research\moe-ssd-cpu")
CLI_MNEMO_O = ROOT / "third_party" / "llama.cpp" / "build-mnemo-clang" / "bin" / "llama-cli.exe"
CLI_MNEMO_N = ROOT / "third_party" / "llama.cpp" / "build-mnemo-noomp" / "bin" / "llama-cli.exe"
COMP_BIN    = Path(r"C:\Users\kanal\.gemini\antigravity\brain\589773fa-86eb-480a-9328-a43fb347d3ce\scratch\competitors\swap_moe_build\bin")
CLI_SWAPMOE = COMP_BIN / "llama-cli.exe"
PPL_SWAPMOE = COMP_BIN / "llama-perplexity.exe"

M_Q4_ORIG   = Path(r"D:\mnemonic-models\qwen4\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
M_Q4_V2A    = Path(r"D:\mnemonic-models\qwen4\qwen4_e5_v2a-00001-of-00002.gguf")
M_Q4_E6     = Path(r"D:\mnemonic-models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf")
D_Q4_65K    = Path(r"D:\mnemonic-models\qwen4\mtp-Qwen4-35B-A3B-Q4_0-65k.gguf")
M_MINICPM   = Path(r"D:\mnemonic-models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf")
CORPUS      = STAGE12_DIR / "eval_kld_corpus.txt"

OUT_DIR     = ROOT / "experiments" / "step20_v6_phase_c_h2h"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON    = OUT_DIR / "phase_c_h2h_results.json"

PROMPT_PROSE = (
    "Explain in detail how modern NVMe SSDs implement wear leveling, garbage collection, "
    "over-provisioning, and FTL mapping tables, and how random 4KB read latency differs from "
    "256KB sequential queue depth 8 throughput under heavy host memory pressure on Windows NTFS."
)

# Strictly independent read-only files (NEVER including hardlinked *-00002 splits!)
ALL_BALLOON_CANDIDATES = [
    Path(r"D:\mnemonic-models\qwen4\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"),
    Path(r"D:\mnemonic-models\qwen4\qwen4_e5_v2a-00001-of-00002.gguf"),
    Path(r"D:\mnemonic-models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf"),
    Path(r"D:\mnemonic-models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf"),
    Path(r"D:\AI\bonsai\models\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"),
    Path(r"D:\Research\MemBit\tmp\memblocks-verification-2026-09-05\ssd-growth\evidence-8841823.sqlite"),
    Path(r"D:\AI\.cache\pip\http-v2\7\e\1\f\1\7e1f188e64fb7608cc923b3597e1106e3e703d6f82ad80e38a5b5a40.body"),
    Path(r"D:\AI\.cache\pip\http-v2\9\f\1\e\8\9f1e89f741078e20895cb098f15f395d6095b5fbea7fa329e3b82e3f.body"),
    Path(r"D:\Research\MemBit\library\artifacts\code\2026\contextpilot-782cbb6611fb.zip"),
]

def set_balloon_excluding(exclude_model: Path) -> None:
    ex = exclude_model.resolve()
    m.BALLOON_FILES = [p for p in ALL_BALLOON_CANDIDATES if p.exists() and p.resolve() != ex]

def clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    prefixes = ("LLAMA_MOE_", "LLAMA_MNEME_", "OMP_", "KMP_")
    env = {k: v for k, v in os.environ.items() if not k.startswith(prefixes)}
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["LLAMA_MOE_SSD_STATS"] = "1"
    if extra:
        env.update(extra)
    return env

def run_cli_case(
    tag: str,
    cli: Path,
    model: Path,
    extra_args: list[str],
    threads: int,
    n_gen: int = 128,
    env_extra: dict[str, str] | None = None,
    timeout_s: int = 420,
) -> dict:
    cmd = [
        str(cli), "-m", str(model),
        "-ngl", "0", "-t", str(threads), "-td", str(threads),
        "--temp", "0", "--seed", "42",
        "-n", str(n_gen), "--single-turn", "--simple-io", "--show-timings",
        "-p", PROMPT_PROSE,
        *extra_args,
    ]
    env = clean_env(env_extra)
    mem_before = m.get_mem_status()
    ui = UIJitterMonitor()
    mon = m.DiskAndMemMonitor()
    mon.start()
    ui.start()
    time.sleep(0.15)

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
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
            if time.perf_counter() - t0 > timeout_s:
                proc.kill()
                raise TimeoutError(f"Timeout ({timeout_s}s) on {tag}")
            if h:
                pmc = m.PROCESS_MEMORY_COUNTERS_EX()
                pmc.cb = C.sizeof(pmc)
                if m.psapi.GetProcessMemoryInfo(h, C.byref(pmc), pmc.cb):
                    peak_ws = max(peak_ws, pmc.PeakWorkingSetSize)
                    peak_priv = max(peak_priv, pmc.PrivateUsage, pmc.PeakPagefileUsage)
            time.sleep(0.08)
        t_out.join(timeout=15)
        t_err.join(timeout=15)
    finally:
        if h:
            m.kernel32.CloseHandle(h)
        wall = time.perf_counter() - t0
        ui_stats = ui.stop()
        disk_stats = mon.stop()

    stdout = out_buf[0] if out_buf else ""
    stderr = err_buf[0] if err_buf else ""
    rc = proc.returncode
    combined = stdout + "\n" + stderr
    m_tim = RE_TIMINGS.search(combined)
    pp_tps = float(m_tim.group(1)) if m_tim else None
    tg_tps = float(m_tim.group(2)) if m_tim else None

    clean_out = RE_TIMINGS.sub("", stdout).strip()
    sha = hashlib.sha256(clean_out.encode("utf-8")).hexdigest()[:16] if rc == 0 else "ERR"

    m_st = re.search(r"\[moe-ssd STATS\].*?hit\+pf=([\d.]+)%.*?decode_wait=([\d.]+)", combined)
    swap_lines = [ln.strip() for ln in combined.splitlines() if "expert_stream" in ln or "expert streaming" in ln or "expert fixation" in ln or "expert prefetch" in ln]

    return {
        "tag": tag,
        "rc": rc,
        "avail_before_gib": mem_before["avail_phys_gib"],
        "mem_load_before_pct": mem_before["mem_load_pct"],
        "wall_s": round(wall, 2),
        "pp_tps": pp_tps,
        "tg_tps": tg_tps,
        "peak_ws_gib": round(peak_ws / (1024**3), 3),
        "peak_priv_gib": round(peak_priv / (1024**3), 3),
        "standby_peak_gib": round(float(disk_stats.get("max_standby_gib", 0.0)), 3) if isinstance(disk_stats, dict) else 0.0,
        "disk_read_total_gib": round(float(disk_stats.get("total_read_gib", 0.0)), 3) if isinstance(disk_stats, dict) else 0.0,
        "disk_read_peak_gbs": round(float(disk_stats.get("peak_read_gb_s", 0.0)), 3) if isinstance(disk_stats, dict) else 0.0,
        "mean_pages_in_s": round(float(disk_stats.get("mean_pages_in_s", 0.0)), 1) if isinstance(disk_stats, dict) else 0.0,
        "ui_p99_ms": ui_stats["p99_ms"],
        "ui_max_ms": ui_stats["max_ms"],
        "ui_drops_16ms": ui_stats["over_16ms"],
        "sha256_16": sha,
        "hit_pf_pct": float(m_st.group(1)) if m_st else None,
        "decode_wait_ms": float(m_st.group(2)) if m_st else None,
        "swap_log": swap_lines[:4],
        "err_tail": stderr[-400:] if rc != 0 else "",
    }

def run_under_limiter(target_avail_gib: float, exclude_model: Path, fn_cases: list[tuple]) -> list[dict]:
    """Acquires ZeroCommitRAMLimiter cleanly before each mmap/Swap-MoE run (flushing Standby!),
    while running Direct I/O runs first under the exact same physical RAM cap."""
    rows = []
    set_balloon_excluding(exclude_model)
    lim = m.ZeroCommitRAMLimiter()
    try:
        lim.acquire(target_avail_phys_gib=target_avail_gib, flush_dip_avail_gib=2.8)
        for idx, (tag, cli, model, args, threads, n_gen, env_x, is_mmap_mode) in enumerate(fn_cases):
            # Re-flush Standby before EVERY mmap/Swap-MoE competitor run so none gets warm cache from the previous competitor!
            if is_mmap_mode:
                lim.release()
                time.sleep(0.5)
                set_balloon_excluding(model)
                lim = m.ZeroCommitRAMLimiter()
                lim.acquire(target_avail_phys_gib=target_avail_gib, flush_dip_avail_gib=2.8)
            r = run_cli_case(tag, cli, model, args, threads=threads, n_gen=n_gen, env_extra=env_x)
            rows.append(r)
            print(
                f"  [{tag:34s}] rc={r['rc']} | tg={str(r['tg_tps']):>5s} t/s | pp={str(r['pp_tps']):>5s} | wall={r['wall_s']:5.1f}s | "
                f"ws={r['peak_ws_gib']:5.2f}G | stby={r['standby_peak_gib']:4.2f}G | disk={r['disk_read_total_gib']:5.2f}G | "
                f"ui_max={r['ui_max_ms']:5.1f}ms ({r['ui_drops_16ms']} dr) | sha={r['sha256_16']}",
                flush=True,
            )
    finally:
        lim.release()
        time.sleep(0.5)
    return rows

def run_swap_moe_kld() -> dict:
    """Measure real 4,096-token KLD of Swap-MoE --expert-fixation 2 and 4 vs exact Qwen4-UD-Q4_K_M."""
    kld_base = OUT_DIR / "q4_orig_swapmoe_base.kld"
    out = {"base": None, "variants": []}
    try:
        def _ppl(label: str, extra_args: list[str], build_base: bool) -> dict:
            cmd = [
                str(PPL_SWAPMOE), "-m", str(M_Q4_ORIG), "-f", str(CORPUS),
                "-ngl", "0", "-t", "6", "-c", "512", "--chunks", "8",
                "--kl-divergence-base", str(kld_base),
            ]
            if not build_base:
                cmd.append("--kl-divergence")
            cmd += extra_args
            t0 = time.perf_counter()
            p = subprocess.run(cmd, stdin=subprocess.DEVNULL, env=clean_env({"KMP_BLOCKTIME": "1"}), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=480)
            wall = round(time.perf_counter() - t0, 1)
            if p.returncode != 0:
                return {"label": label, "rc": p.returncode, "err": p.stderr[-600:]}
            parsed = parse_kld_output(p.stdout + "\n" + p.stderr)
            parsed["label"] = label
            parsed["wall_s"] = wall
            return parsed

        b = _ppl("q4_orig_ref", [], build_base=True)
        out["base"] = b
        print(f"  [KLD BASE] q4_orig_ref: PPL={b.get('ppl')} ({b.get('wall_s')}s)", flush=True)
        for cname, cargs in [
            ("swap_moe_fixation_2", ["--expert-streaming", "--expert-fixation", "2"]),
            ("swap_moe_fixation_4", ["--expert-streaming", "--expert-fixation", "4"]),
        ]:
            kr = _ppl(cname, cargs, build_base=False)
            out["variants"].append(kr)
            print(f"  [KLD] {cname:22s}: PPL={kr.get('ppl')} (dPPL={kr.get('ppl_rel_pct')}%) KLD={kr.get('mean_kld')} p99={kr.get('p99_kld')} Top1={kr.get('same_top1_pct')}% ({kr.get('wall_s')}s)", flush=True)
    finally:
        if kld_base.exists():
            kld_base.unlink()
            print("  [CLEANUP] Deleted q4_orig_swapmoe_base.kld", flush=True)
    return out

def save(data: dict) -> None:
    OUT_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

def main() -> None:
    results: dict = {
        "hardware": "AMD Ryzen 7 5800XT + Dual-Channel DDR4-3200 + Samsung 970 EVO Plus NVMe (Pure CPU, LLVM 23.1.7 clang-cl OpenMP)",
        "pr25294_code_audit": {
            "commit": "1248fd8 (ggml-org/llama.cpp PR #25294)",
            "windows_io_path": "src/llama-moe-stream.cpp:60-72 ignores O_DIRECT (GGML_UNUSED(direct)) and serializes QD=1 buffered fseek+fread under global static std::mutex io_mtx",
            "model_support": "Does not include qwen4exp or minicpm5_moe architectures yet",
        },
        "part1_qwen4_65g_limiter": [],
        "part2_qwen4_85g_limiter": [],
        "part3_swap_moe_fixation_kld": {},
        "part4_minicpm5_45g_limiter": [],
    }

    q4_env = {"KMP_BLOCKTIME": "1"}
    q4_args = ["-c", "4096", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0"]
    q4_mtp1 = ["-md", str(D_Q4_65K), "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"]

    print("\n================ PART 1: Qwen4-35B-A3B H2H @ 6.5 GiB Limiter (Busy 16 GB PC) ================", flush=True)
    p1_cases = [
        # Direct I/O FIRST (same original file, NO-SPEC, apples-to-apples!)
        ("mnemo_v6_orig_3200M_nospec",   CLI_MNEMO_O, M_Q4_ORIG, q4_args + ["-nr", "--moe-ssd-mb", "3200"], 5, 128, q4_env, False),
        ("mnemo_v6_v2a_3200M_mtp1",      CLI_MNEMO_O, M_Q4_V2A,  q4_args + ["--moe-ssd-mb", "3200"] + q4_mtp1, 5, 128, q4_env, False),
        ("mnemo_v6_v2a_3200M_mtp1_t088", CLI_MNEMO_O, M_Q4_V2A,  q4_args + ["--moe-ssd-mb", "3200"] + q4_mtp1, 5, 128, {**q4_env, "LLAMA_MOE_TAIL_TOPP": "0.88", "LLAMA_MOE_TAIL_MIN_K": "4"}, False),
        # mmap-based competitors (fresh Standby flush before each!)
        ("stock_dd002b9_mmap_nr",        CLI_SWAPMOE, M_Q4_ORIG, q4_args + ["-nr", "-lm", "mmap"], 5, 128, q4_env, True),
        ("swap_moe_stream_only",         CLI_SWAPMOE, M_Q4_ORIG, q4_args + ["-nr", "--expert-streaming"], 5, 128, q4_env, True),
        ("swap_moe_stream_prefetch",     CLI_SWAPMOE, M_Q4_ORIG, q4_args + ["-nr", "--expert-streaming", "--expert-prefetch"], 5, 128, q4_env, True),
        ("swap_moe_cache3200M_prefetch", CLI_SWAPMOE, M_Q4_ORIG, q4_args + ["-nr", "--expert-streaming", "--expert-prefetch", "--expert-cache-size", "3200"], 5, 128, q4_env, True),
        ("swap_moe_fix4_prefetch",       CLI_SWAPMOE, M_Q4_ORIG, q4_args + ["-nr", "--expert-streaming", "--expert-prefetch", "--expert-fixation", "4"], 5, 128, q4_env, True),
    ]
    results["part1_qwen4_65g_limiter"] = run_under_limiter(6.5, M_Q4_ORIG, p1_cases)
    save(results)

    print("\n================ PART 2: Qwen4-35B-A3B H2H @ 8.5 GiB Limiter (Clean 16 GB PC) ================", flush=True)
    p2_cases = [
        ("mnemo_v6_orig_4500M_nospec",   CLI_MNEMO_O, M_Q4_ORIG, q4_args + ["-nr", "--moe-ssd-mb", "4500"], 5, 128, q4_env, False),
        ("mnemo_v6_v2a_4250M_mtp1",      CLI_MNEMO_O, M_Q4_V2A,  q4_args + ["--moe-ssd-mb", "4250"] + q4_mtp1, 5, 128, q4_env, False),
        ("mnemo_v6_v2a_4250M_mtp1_t088", CLI_MNEMO_O, M_Q4_V2A,  q4_args + ["--moe-ssd-mb", "4250"] + q4_mtp1, 5, 128, {**q4_env, "LLAMA_MOE_TAIL_TOPP": "0.88", "LLAMA_MOE_TAIL_MIN_K": "4"}, False),
        ("mnemo_v6_e6_4450M_mtp1_t088",  CLI_MNEMO_O, M_Q4_E6,   q4_args + ["--moe-ssd-mb", "4450"] + q4_mtp1, 5, 128, {**q4_env, "LLAMA_MOE_TAIL_TOPP": "0.88", "LLAMA_MOE_TAIL_MIN_K": "4"}, False),
        ("stock_dd002b9_mmap_nr",        CLI_SWAPMOE, M_Q4_ORIG, q4_args + ["-nr", "-lm", "mmap"], 5, 128, q4_env, True),
        ("swap_moe_stream_prefetch",     CLI_SWAPMOE, M_Q4_ORIG, q4_args + ["-nr", "--expert-streaming", "--expert-prefetch"], 5, 128, q4_env, True),
        ("swap_moe_cache4500M_prefetch", CLI_SWAPMOE, M_Q4_ORIG, q4_args + ["-nr", "--expert-streaming", "--expert-prefetch", "--expert-cache-size", "4500"], 5, 128, q4_env, True),
        ("swap_moe_fix4_prefetch",       CLI_SWAPMOE, M_Q4_ORIG, q4_args + ["-nr", "--expert-streaming", "--expert-prefetch", "--expert-fixation", "4"], 5, 128, q4_env, True),
    ]
    results["part2_qwen4_85g_limiter"] = run_under_limiter(8.5, M_Q4_ORIG, p2_cases)
    save(results)

    print("\n================ PART 3: Swap-MoE --expert-fixation 4,096-tok KLD Audit ================", flush=True)
    results["part3_swap_moe_fixation_kld"] = run_swap_moe_kld()
    save(results)

    print("\n================ PART 4: MiniCPM5-15B-A2.5B H2H @ 4.5 GiB Limiter (Busy 16 GB PC) ================", flush=True)
    mc_args = ["-c", "2048", "-nr", "--prio", "-1", "--poll", "50"]
    p4_cases = [
        ("mnemo_v6_3100M_lossless",      CLI_MNEMO_N, M_MINICPM, mc_args + ["--moe-ssd-mb", "3100"], 4, 160, {}, False),
        ("mnemo_v6_3100M_tail_p085",     CLI_MNEMO_N, M_MINICPM, mc_args + ["--moe-ssd-mb", "3100"], 4, 160, {"LLAMA_MOE_TAIL_TOPP": "0.85", "LLAMA_MOE_TAIL_MIN_K": "8"}, False),
        ("stock_llama_mmap_nr",          CLI_MNEMO_N, M_MINICPM, mc_args + ["-lm", "mmap"],          4, 160, {}, True),
    ]
    results["part4_minicpm5_45g_limiter"] = run_under_limiter(4.5, M_MINICPM, p4_cases)
    save(results)

    print(f"\nALL_PHASE_C_H2H_COMPLETE -> {OUT_JSON}", flush=True)

if __name__ == "__main__":
    main()
