"""Phase B1 Complete Benchmark & Quality Audit Suite (mnemonic v6.0):
  Part 1: MiniCPM5-15B-A2.5B (E5 C2) — Bit-Exactness, 4,096-tok KLD (Static vs Dynamic Tail-Skip),
          Live Decode Speed + Peak WS + UI Jitter (Full-RAM, 4600 MiB, 3100 MiB), 4K Prefill QD=6.
  Part 2: Qwen4-35B-A3B (E5 V2a & E6 Q3_K + FR-Spec 65k MTP) — Bit-Exactness, 4,096-tok KLD
          (V2a vs Dynamic Tail-Skip vs E6 Q3_K), Live Speed + Stretch-to-20 tok/s Matrix (<= 8 GiB WS & Full-RAM),
          Hit-Rate-Gated Adaptive MTP on low-cache SSD, 4K Prefill QD=6.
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

STAGE2_DIR = Path(r"D:\Research\moe-ssd-cpu\experiments\step07_stage2_local")
STAGE12_DIR = Path(r"D:\Research\moe-ssd-cpu\experiments\step12_qwen4_opt")
STAGE14_DIR = Path(r"D:\Research\moe-ssd-cpu\experiments\step14_qwen4_e5")
sys.path.insert(0, str(STAGE2_DIR))
sys.path.insert(0, str(STAGE12_DIR))
sys.path.insert(0, str(STAGE14_DIR))

import bench_part2_mmap_16gb as m
from bench_stage1_e1_e2_e4 import UIJitterMonitor, RE_TIMINGS
from bench_e5_kld import parse_kld_output

ROOT = Path(r"D:\Research\moe-ssd-cpu")
CLI_OMP   = ROOT / "third_party" / "llama.cpp" / "build-mnemo-clang" / "bin" / "llama-cli.exe"
CLI_NOOMP = ROOT / "third_party" / "llama.cpp" / "build-mnemo-noomp" / "bin" / "llama-cli.exe"
PPL_NOOMP = ROOT / "third_party" / "llama.cpp" / "build-mnemo-noomp" / "bin" / "llama-perplexity.exe"

M_MINICPM = Path(r"D:\mnemonic-models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf")
M_Q4_V2A  = Path(r"D:\mnemonic-models\qwen4\qwen4_e5_v2a-00001-of-00002.gguf")
M_Q4_E6   = Path(r"D:\mnemonic-models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf")
D_Q4_65K  = Path(r"D:\mnemonic-models\qwen4\mtp-Qwen4-35B-A3B-Q4_0-65k.gguf")

CORPUS    = STAGE12_DIR / "eval_kld_corpus.txt"
OUT_DIR   = ROOT / "experiments" / "step17_v6_phase_b1"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON  = OUT_DIR / "phase_b1_complete_results.json"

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

def clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    prefixes = ("LLAMA_MOE_", "LLAMA_MNEME_", "OMP_", "KMP_")
    env = {k: v for k, v in os.environ.items() if not k.startswith(prefixes)}
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["LLAMA_MOE_SSD_STATS"] = "1"
    if extra:
        env.update(extra)
    return env

def run_cli_monitored(
    cli: Path,
    model: Path,
    extra_args: list[str],
    threads: int,
    n_gen: int = 192,
    prompt: str | None = None,
    prompt_file: Path | None = None,
    env_extra: dict[str, str] | None = None,
    timeout_s: int = 360,
) -> dict:
    cmd = [
        str(cli), "-m", str(model),
        "-ngl", "0", "-t", str(threads), "-td", str(threads),
        "--temp", "0", "--seed", "42",
        "-n", str(n_gen), "--single-turn", "--simple-io", "--show-timings",
        *extra_args,
    ]
    if prompt_file is not None:
        cmd += ["-f", str(prompt_file)]
    else:
        cmd += ["-p", prompt or PROMPTS["prose"]]

    env = clean_env(env_extra)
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
                raise TimeoutError(f"Timeout ({timeout_s}s) on {' '.join(cmd[:6])}")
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
    if proc.returncode != 0:
        raise RuntimeError(f"CLI failed rc={proc.returncode}:\n{stderr[-1500:]}\n{stdout[-800:]}")

    combined = stdout + "\n" + stderr
    m_tim = RE_TIMINGS.search(combined)
    pp_tps = float(m_tim.group(1)) if m_tim else None
    tg_tps = float(m_tim.group(2)) if m_tim else None

    m_ts = re.search(r"\[moe-tail-skip\].*?avg_k=([\d.]+)\s*/\s*(\d+)\s*\(pruned=([\d.]+)%", combined)
    m_st = re.search(r"\[moe-ssd STATS\].*?hit\+pf=([\d.]+)%.*?decode_SSD=([\d.]+).*?decode_wait=([\d.]+).*?prefill_SSD=([\d.]+)\s*GiB\s*\(wait=([\d.]+)\s*ms", combined)
    m_draft = re.search(r"drafted\s*=\s*(\d+).*?accepted\s*=\s*(\d+).*?\(([\d.]+)%\)", combined)
    m_amtp = re.search(r"\[adaptive-mtp\].*?gated=(\d+)/(\d+)", combined)

    # Extract pure generated text before "[ Prompt:" timing footer for clean bit-exact SHA-256
    clean_out = RE_TIMINGS.sub("", stdout).strip()
    sha = hashlib.sha256(clean_out.encode("utf-8")).hexdigest()[:16]

    return {
        "wall_s": round(wall, 2),
        "pp_tps": pp_tps,
        "tg_tps": tg_tps,
        "peak_ws_gib": round(peak_ws / (1024**3), 3),
        "peak_priv_gib": round(peak_priv / (1024**3), 3),
        "disk_read_total_gib": round(float(disk_stats.get("total_read_gib", 0.0)), 3) if isinstance(disk_stats, dict) else 0.0,
        "disk_read_peak_mbs": round(float(disk_stats.get("peak_read_mbs", disk_stats.get("max_read_mbs", 0.0))), 1) if isinstance(disk_stats, dict) else 0.0,
        "ui_p99_ms": ui_stats["p99_ms"],
        "ui_max_ms": ui_stats["max_ms"],
        "ui_drops_16ms": ui_stats["over_16ms"],
        "sha256_16": sha,
        "avg_k": float(m_ts.group(1)) if m_ts else None,
        "pruned_pct": float(m_ts.group(3)) if m_ts else None,
        "hit_pf_pct": float(m_st.group(1)) if m_st else None,
        "decode_ssd_mib_t": float(m_st.group(2)) if m_st else None,
        "decode_wait_ms": float(m_st.group(3)) if m_st else None,
        "prefill_ssd_gib": float(m_st.group(4)) if m_st else None,
        "prefill_wait_ms": float(m_st.group(5)) if m_st else None,
        "mtp_accept_pct": float(m_draft.group(3)) if m_draft else None,
        "adaptive_mtp_gated": f"{m_amtp.group(1)}/{m_amtp.group(2)}" if m_amtp else None,
    }

def run_kld(model: Path, kld_base: Path, label: str, extra_args=None, extra_env=None, build_base=False, nr=True) -> dict:
    cmd = [
        str(PPL_NOOMP), "-m", str(model), "-f", str(CORPUS),
        "-ngl", "0", "-t", "6", "-c", "512", "--chunks", "8",
    ]
    if nr:
        cmd.append("-nr")
    if build_base:
        cmd += ["--kl-divergence-base", str(kld_base)]
    else:
        cmd += ["--kl-divergence-base", str(kld_base), "--kl-divergence"]
    if extra_args:
        cmd += extra_args
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, env=clean_env(extra_env), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=420)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"llama-perplexity failed ({label}) rc={proc.returncode}:\n{proc.stderr[-1500:]}")
    txt = proc.stdout + "\n" + proc.stderr
    parsed = parse_kld_output(txt)
    m_ts = re.search(r"\[moe-tail-skip\].*?avg_k=([\d.]+)\s*/\s*(\d+)\s*\(pruned=([\d.]+)%", txt)
    parsed["label"] = label
    parsed["wall_s"] = round(wall, 1)
    parsed["avg_k"] = float(m_ts.group(1)) if m_ts else None
    parsed["pruned_pct"] = float(m_ts.group(3)) if m_ts else None
    return parsed

def save(results: dict) -> None:
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

def main() -> None:
    results: dict = {
        "hardware": "AMD Ryzen 7 5800XT + Dual-Channel DDR4-3200 + Samsung 970 EVO Plus NVMe (Pure CPU, CUDA_VISIBLE_DEVICES='')",
        "part1_minicpm5": {},
        "part2_qwen4": {},
    }

    # =========================================================================
    # PART 1: MiniCPM5-15B-A2.5B (E5 C2)
    # =========================================================================
    print("\n================ PART 1: MiniCPM5-15B-A2.5B (E5 C2) ================", flush=True)
    mc_base_args = ["-c", "2048", "-nr", "--prio", "-1", "--poll", "50"]

    print("[1.1] Bit-exactness (Full-RAM vs 4600 MiB SSD)...", flush=True)
    r_full = run_cli_monitored(CLI_NOOMP, M_MINICPM, mc_base_args, threads=4, n_gen=128)
    r_ssd  = run_cli_monitored(CLI_NOOMP, M_MINICPM, mc_base_args + ["--moe-ssd-mb", "4600"], threads=4, n_gen=128)
    mc_exact = (r_full["sha256_16"] == r_ssd["sha256_16"])
    print(f"  Full-RAM: {r_full['tg_tps']} tok/s ws={r_full['peak_ws_gib']}G sha={r_full['sha256_16']} | "
          f"SSD 4600M: {r_ssd['tg_tps']} tok/s ws={r_ssd['peak_ws_gib']}G sha={r_ssd['sha256_16']} | BIT-EXACT={mc_exact}", flush=True)
    results["part1_minicpm5"]["bit_exactness"] = {"full_ram": r_full, "ssd_4600": r_ssd, "match": mc_exact}
    save(results)

    print("[1.2] 4,096-tok KLD Audit (Static top-12 vs Dynamic Tail-Skip)...", flush=True)
    mc_kld_base = OUT_DIR / "minicpm5_c2_kld_base.kld"
    try:
        if not mc_kld_base.exists():
            b = run_kld(M_MINICPM, mc_kld_base, "ref_top16_c2", build_base=True, nr=True)
            results["part1_minicpm5"]["kld_base"] = b
        else:
            results["part1_minicpm5"]["kld_base"] = {"label": "ref_top16_c2", "ppl": 8.1154, "cached": True}

        mc_klds = []
        for cname, cargs, cenv in [
            ("static_top12_k2_16", ["--override-kv", "minicpm5_moe.expert_used_count=int:12"], {"LLAMA_MOE_NORM_K2": "16"}),
            ("tail_topp0.90_min8", [], {"LLAMA_MOE_TAIL_TOPP": "0.90", "LLAMA_MOE_TAIL_MIN_K": "8"}),
            ("tail_topp0.88_min8", [], {"LLAMA_MOE_TAIL_TOPP": "0.88", "LLAMA_MOE_TAIL_MIN_K": "8"}),
            ("tail_topp0.85_min8", [], {"LLAMA_MOE_TAIL_TOPP": "0.85", "LLAMA_MOE_TAIL_MIN_K": "8"}),
            ("tail_topp0.80_min8", [], {"LLAMA_MOE_TAIL_TOPP": "0.80", "LLAMA_MOE_TAIL_MIN_K": "8"}),
        ]:
            kr = run_kld(M_MINICPM, mc_kld_base, cname, cargs, cenv, build_base=False, nr=True)
            mc_klds.append(kr)
            print(f"  {cname:20s}: PPL={kr.get('ppl')} (dPPL={kr.get('ppl_rel_pct')}%) KLD={kr.get('mean_kld')} p99={kr.get('p99_kld')} Top1={kr.get('same_top1_pct')}% avg_k={kr.get('avg_k')}", flush=True)
        results["part1_minicpm5"]["kld_audit"] = mc_klds
        save(results)
    finally:
        if mc_kld_base.exists():
            mc_kld_base.unlink()
            print("  [CLEANUP] Deleted minicpm5_c2_kld_base.kld", flush=True)

    print("[1.3] Live Decode Speed Matrix (Full-RAM, 4600 MiB, 3100 MiB; Prose & Code)...", flush=True)
    mc_speed = []
    for tier, targs in [("full_ram", []), ("ssd_4600", ["--moe-ssd-mb", "4600"]), ("ssd_3100", ["--moe-ssd-mb", "3100"])]:
        for cname, cargs, cenv in [
            ("lossless_top16",     [], {}),
            ("static_top12_k2_16", ["--override-kv", "minicpm5_moe.expert_used_count=int:12"], {"LLAMA_MOE_NORM_K2": "16"}),
            ("tail_topp0.90_min8", [], {"LLAMA_MOE_TAIL_TOPP": "0.90", "LLAMA_MOE_TAIL_MIN_K": "8"}),
            ("tail_topp0.85_min8", [], {"LLAMA_MOE_TAIL_TOPP": "0.85", "LLAMA_MOE_TAIL_MIN_K": "8"}),
            ("tail_topp0.80_min8", [], {"LLAMA_MOE_TAIL_TOPP": "0.80", "LLAMA_MOE_TAIL_MIN_K": "8"}),
        ]:
            for pkey in ("prose", "code"):
                if pkey == "code" and cname not in ("lossless_top16", "static_top12_k2_16", "tail_topp0.85_min8"):
                    continue
                r = run_cli_monitored(CLI_NOOMP, M_MINICPM, mc_base_args + targs + cargs, threads=4, n_gen=192, prompt=PROMPTS[pkey], env_extra=cenv)
                row = {"tier": tier, "config": cname, "prompt": pkey, **r}
                mc_speed.append(row)
                print(f"  [{tier:8s}][{pkey:5s}] {cname:18s}: {r['tg_tps']:5.2f} tok/s | ws={r['peak_ws_gib']:.2f}G | ui_max={r['ui_max_ms']:4.1f}ms ({r['ui_drops_16ms']} drops) | avg_k={r['avg_k']} | hit+pf={r['hit_pf_pct']}% wait={r['decode_wait_ms']}ms", flush=True)
    results["part1_minicpm5"]["decode_speed"] = mc_speed
    save(results)

    print("[1.4] 4K Long-Prompt Prefill (3100 MiB SSD): QD=2 ub=512 vs QD=6 ub=512 vs QD=6 ub=2048...", flush=True)
    mc_prefill = []
    for pname, ub, qd in [("qd2_ub512_v54", 512, 2), ("qd6_ub512_v60", 512, 6), ("qd6_ub2048_v60", 2048, 6)]:
        r = run_cli_monitored(
            CLI_NOOMP, M_MINICPM,
            ["-c", "8192", "-nr", "--prio", "-1", "--poll", "50", "-b", str(ub), "-ub", str(ub), "--moe-ssd-mb", "3100"],
            threads=4, n_gen=16, prompt_file=CORPUS,
            env_extra={"LLAMA_MOE_SSD_PREFILL_QD": str(qd)},
        )
        row = {"config": pname, "ub": ub, "qd": qd, **r}
        mc_prefill.append(row)
        print(f"  {pname:16s}: pp={r['pp_tps']:6.2f} tok/s | wall={r['wall_s']:5.1f}s | prefill_SSD={r['prefill_ssd_gib']} GiB | wait={r['prefill_wait_ms']} ms | ui_drops={r['ui_drops_16ms']}", flush=True)
    results["part1_minicpm5"]["prefill_4k"] = mc_prefill
    save(results)

    # =========================================================================
    # PART 2: Qwen4-35B-A3B (E5 V2a & E6 Q3_K + FR-Spec 65k MTP)
    # =========================================================================
    print("\n================ PART 2: Qwen4-35B-A3B (E5 V2a & E6 Q3_K) ================", flush=True)
    q4_omp_env = {"KMP_BLOCKTIME": "1"}
    q4_base_args = ["-c", "4096", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0"]
    q4_mtp1 = ["-md", str(D_Q4_65K), "--draft-max", "1", "--draft-p-min", "0.0"]
    q4_mtp2 = ["-md", str(D_Q4_65K), "--draft-max", "2", "--draft-p-min", "0.5"]

    print("[2.1] Qwen4 V2a Bit-Exactness (Full-RAM vs 4250 MiB SSD, NO-SPEC)...", flush=True)
    qf = run_cli_monitored(CLI_OMP, M_Q4_V2A, q4_base_args, threads=5, n_gen=96, env_extra=q4_omp_env)
    qs = run_cli_monitored(CLI_OMP, M_Q4_V2A, q4_base_args + ["--moe-ssd-mb", "4250"], threads=5, n_gen=96, env_extra=q4_omp_env)
    q4_exact = (qf["sha256_16"] == qs["sha256_16"])
    print(f"  Full-RAM: {qf['tg_tps']} tok/s ws={qf['peak_ws_gib']}G sha={qf['sha256_16']} | "
          f"SSD 4250M: {qs['tg_tps']} tok/s ws={qs['peak_ws_gib']}G sha={qs['sha256_16']} | BIT-EXACT={q4_exact}", flush=True)
    results["part2_qwen4"]["bit_exactness"] = {"full_ram": qf, "ssd_4250": qs, "match": q4_exact}
    save(results)

    print("[2.2] Qwen4 4,096-tok KLD Audit (V2a Base vs Dynamic Tail-Skip vs E6 Q3_K)...", flush=True)
    q4_kld_base = OUT_DIR / "qwen4_v2a_kld_base.kld"
    try:
        qb = run_kld(M_Q4_V2A, q4_kld_base, "v2a_ref_top8", build_base=True, nr=False)
        print(f"  BASE v2a_ref_top8: PPL={qb.get('ppl')} ({qb['wall_s']}s)", flush=True)
        results["part2_qwen4"]["kld_base"] = qb

        q4_klds = []
        for cname, mpath, cargs, cenv in [
            ("v2a_static_top6_k2_8", M_Q4_V2A, ["--override-kv", "qwen4exp.expert_used_count=int:6"], {"LLAMA_MOE_NORM_K2": "8"}),
            ("v2a_tail_topp0.92_m4", M_Q4_V2A, [], {"LLAMA_MOE_TAIL_TOPP": "0.92", "LLAMA_MOE_TAIL_MIN_K": "4"}),
            ("v2a_tail_topp0.88_m4", M_Q4_V2A, [], {"LLAMA_MOE_TAIL_TOPP": "0.88", "LLAMA_MOE_TAIL_MIN_K": "4"}),
            ("v2a_tail_topp0.85_m4", M_Q4_V2A, [], {"LLAMA_MOE_TAIL_TOPP": "0.85", "LLAMA_MOE_TAIL_MIN_K": "4"}),
            ("v2a_tail_tau0.35_m4",  M_Q4_V2A, [], {"LLAMA_MOE_TAIL_TAU":  "0.35", "LLAMA_MOE_TAIL_MIN_K": "4"}),
            ("e6_q3k_top8",          M_Q4_E6,  [], {}),
            ("e6_q3k_static_top6",   M_Q4_E6,  ["--override-kv", "qwen4exp.expert_used_count=int:6"], {"LLAMA_MOE_NORM_K2": "8"}),
            ("e6_q3k_tail_topp0.88", M_Q4_E6,  [], {"LLAMA_MOE_TAIL_TOPP": "0.88", "LLAMA_MOE_TAIL_MIN_K": "4"}),
        ]:
            kr = run_kld(mpath, q4_kld_base, cname, cargs, cenv, build_base=False, nr=False)
            q4_klds.append(kr)
            print(f"  {cname:22s}: PPL={kr.get('ppl')} (dPPL={kr.get('ppl_rel_pct')}%) KLD={kr.get('mean_kld')} p99={kr.get('p99_kld')} Top1={kr.get('same_top1_pct')}% avg_k={kr.get('avg_k')} ({kr['wall_s']}s)", flush=True)
        results["part2_qwen4"]["kld_audit"] = q4_klds
        save(results)
    finally:
        if q4_kld_base.exists():
            q4_kld_base.unlink()
            print("  [CLEANUP] Deleted qwen4_v2a_kld_base.kld", flush=True)

    print("[2.3] Qwen4 Live Speed & Stretch-to-20 Matrix (FR-Spec 65k MTP, ompBT1 -t 5)...", flush=True)
    q4_speed = []
    q4_matrix = [
        # (tag, model, extra_args, env_extra, prompt_keys)
        ("v2a_full_top8_mtp1",         M_Q4_V2A, q4_mtp1, {}, ("prose", "code")),
        ("v2a_full_top8_mtp2",         M_Q4_V2A, q4_mtp2, {}, ("prose",)),
        ("v2a_full_static6_mtp1",      M_Q4_V2A, q4_mtp1 + ["--override-kv", "qwen4exp.expert_used_count=int:6"], {"LLAMA_MOE_NORM_K2": "8"}, ("prose",)),
        ("v2a_full_tail088_mtp1",      M_Q4_V2A, q4_mtp1, {"LLAMA_MOE_TAIL_TOPP": "0.88", "LLAMA_MOE_TAIL_MIN_K": "4"}, ("prose", "code")),
        ("v2a_8G_top8_mtp1",           M_Q4_V2A, q4_mtp1 + ["--moe-ssd-mb", "4250"], {}, ("prose", "code")),
        ("v2a_8G_static6_mtp1",        M_Q4_V2A, q4_mtp1 + ["--moe-ssd-mb", "4250", "--override-kv", "qwen4exp.expert_used_count=int:6"], {"LLAMA_MOE_NORM_K2": "8"}, ("prose", "code")),
        ("v2a_8G_tail088_mtp1",        M_Q4_V2A, q4_mtp1 + ["--moe-ssd-mb", "4250"], {"LLAMA_MOE_TAIL_TOPP": "0.88", "LLAMA_MOE_TAIL_MIN_K": "4"}, ("prose", "code")),
        ("v2a_8G_tail085_mtp1",        M_Q4_V2A, q4_mtp1 + ["--moe-ssd-mb", "4250"], {"LLAMA_MOE_TAIL_TOPP": "0.85", "LLAMA_MOE_TAIL_MIN_K": "4"}, ("prose",)),
        ("e6_q3k_full_top8_mtp1",      M_Q4_E6,  q4_mtp1, {}, ("prose", "code")),
        ("e6_q3k_full_top8_mtp2",      M_Q4_E6,  q4_mtp2, {}, ("prose",)),
        ("e6_q3k_full_tail088_mtp1",   M_Q4_E6,  q4_mtp1, {"LLAMA_MOE_TAIL_TOPP": "0.88", "LLAMA_MOE_TAIL_MIN_K": "4"}, ("prose", "code")),
        ("e6_q3k_full_tail085_mtp2",   M_Q4_E6,  q4_mtp2, {"LLAMA_MOE_TAIL_TOPP": "0.85", "LLAMA_MOE_TAIL_MIN_K": "4"}, ("prose",)),
        ("e6_q3k_8G_top8_mtp1",        M_Q4_E6,  q4_mtp1 + ["--moe-ssd-mb", "4450"], {}, ("prose", "code")),
        ("e6_q3k_8G_static6_mtp1",     M_Q4_E6,  q4_mtp1 + ["--moe-ssd-mb", "4450", "--override-kv", "qwen4exp.expert_used_count=int:6"], {"LLAMA_MOE_NORM_K2": "8"}, ("prose",)),
        ("e6_q3k_8G_tail088_mtp1",     M_Q4_E6,  q4_mtp1 + ["--moe-ssd-mb", "4450"], {"LLAMA_MOE_TAIL_TOPP": "0.88", "LLAMA_MOE_TAIL_MIN_K": "4"}, ("prose", "code")),
        ("e6_q3k_8G_tail085_mtp1",     M_Q4_E6,  q4_mtp1 + ["--moe-ssd-mb", "4450"], {"LLAMA_MOE_TAIL_TOPP": "0.85", "LLAMA_MOE_TAIL_MIN_K": "4"}, ("prose",)),
    ]
    for tag, mpath, eargs, eenv, pkeys in q4_matrix:
        env = {**q4_omp_env, **eenv}
        for pkey in pkeys:
            r = run_cli_monitored(CLI_OMP, mpath, q4_base_args + eargs, threads=5, n_gen=192, prompt=PROMPTS[pkey], env_extra=env)
            row = {"tag": tag, "prompt": pkey, **r}
            q4_speed.append(row)
            print(f"  [{tag:26s}][{pkey:5s}]: {r['tg_tps']:5.2f} tok/s | ws={r['peak_ws_gib']:.2f}G | ui_max={r['ui_max_ms']:4.1f}ms ({r['ui_drops_16ms']} dr) | avg_k={r['avg_k']} | hit+pf={r['hit_pf_pct']}% wait={r['decode_wait_ms']}ms", flush=True)
    results["part2_qwen4"]["decode_speed"] = q4_speed
    save(results)

    print("[2.4] Hit-Rate-Gated Adaptive MTP Test (Cold 2400 MiB SSD on Qwen4 V2a)...", flush=True)
    amtp_rows = []
    for tag, eargs, eenv in [
        ("cold2400_nospec",           ["--moe-ssd-mb", "2400"], {}),
        ("cold2400_mtp1_always_on",   ["--moe-ssd-mb", "2400"] + q4_mtp1, {}),
        ("cold2400_mtp1_adaptive070", ["--moe-ssd-mb", "2400"] + q4_mtp1, {"LLAMA_MOE_SSD_ADAPTIVE_MTP": "0.70"}),
        ("cold2400_mtp1_adaptive060", ["--moe-ssd-mb", "2400"] + q4_mtp1, {"LLAMA_MOE_SSD_ADAPTIVE_MTP": "0.60"}),
    ]:
        r = run_cli_monitored(CLI_OMP, M_Q4_V2A, q4_base_args + eargs, threads=5, n_gen=160, prompt=PROMPTS["prose"], env_extra={**q4_omp_env, **eenv})
        row = {"tag": tag, **r}
        amtp_rows.append(row)
        print(f"  {tag:28s}: {r['tg_tps']:5.2f} tok/s | ws={r['peak_ws_gib']:.2f}G | hit+pf={r['hit_pf_pct']}% | wait={r['decode_wait_ms']}ms | gated={r['adaptive_mtp_gated']}", flush=True)
    results["part2_qwen4"]["adaptive_mtp"] = amtp_rows
    save(results)

    print("[2.5] Qwen4 V2a 4K Long-Prompt Prefill (4250 MiB SSD): QD=2 ub=512 vs QD=6 ub=512 vs QD=6 ub=2048...", flush=True)
    q4_prefill = []
    for pname, ub, qd in [("qd2_ub512_v54", 512, 2), ("qd6_ub512_v60", 512, 6), ("qd6_ub2048_v60", 2048, 6)]:
        r = run_cli_monitored(
            CLI_OMP, M_Q4_V2A,
            ["-c", "8192", "-ctk", "q8_0", "-ctv", "q8_0", "-b", str(ub), "-ub", str(ub), "--moe-ssd-mb", "4250"],
            threads=5, n_gen=16, prompt_file=CORPUS,
            env_extra={**q4_omp_env, "LLAMA_MOE_SSD_PREFILL_QD": str(qd)},
            timeout_s=480,
        )
        row = {"config": pname, "ub": ub, "qd": qd, **r}
        q4_prefill.append(row)
        print(f"  {pname:16s}: pp={r['pp_tps']:6.2f} tok/s | wall={r['wall_s']:5.1f}s | prefill_SSD={r['prefill_ssd_gib']} GiB | wait={r['prefill_wait_ms']} ms | ui_drops={r['ui_drops_16ms']}", flush=True)
    results["part2_qwen4"]["prefill_4k"] = q4_prefill
    save(results)

    print(f"\nALL_PHASE_B1_COMPLETE -> {OUT_JSON}", flush=True)

if __name__ == "__main__":
    main()
