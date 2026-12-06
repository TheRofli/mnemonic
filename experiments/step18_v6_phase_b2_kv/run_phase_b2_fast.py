"""Phase B2 Fast Continuation (resumes phase_b2_live_kv_results.json, skips slow 20 tok/s stock_q8 at 32K/64K,
uses strict post-truncation NIAH answer verification and LLAMA_MNEME_KV_THREADS=6 for zero-lag UI):
  - MiniCPM5-15B-A2.5B: 16K (remaining), 32K (stock_fp16 vs mneme_fp16 vs mneme_q8 vs ssd4600+mneme_q8),
                        64K (stock_fp16 vs mneme_q8 vs ssd4600+mneme_q8)
  - Qwen4-35B-A3B Native QSA (4250 MiB MoE-SSD): 16K (stock_qsa_fp16 vs mneme_qsa_fp16 vs mneme_qsa_q8),
                                                  32K (stock_qsa_fp16 vs mneme_qsa_q8)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

OUT_DIR = Path(r"D:\Research\moe-ssd-cpu\experiments\step18_v6_phase_b2_kv")
sys.path.insert(0, str(OUT_DIR))
import run_phase_b2_live_kv as b2

def strict_extract_reply(stdout: str) -> str:
    idx = stdout.rfind(b2.ANSWER_MARKER)
    if idx >= 0:
        reply = stdout[idx + len(b2.ANSWER_MARKER):]
    elif "... (truncated)" in stdout:
        reply = stdout.rsplit("... (truncated)", 1)[-1]
    else:
        reply = stdout[-300:]
    reply = b2.RE_TIMINGS.sub("", reply).replace("Exiting...", "").strip()
    return reply

# Monkey-patch strict reply extractor
b2.extract_assistant_reply = strict_extract_reply

def main() -> None:
    p16k = OUT_DIR / "prompt_16k_cal.txt"
    p32k = OUT_DIR / "prompt_32k_cal.txt"
    p64k = OUT_DIR / "prompt_64k_cal.txt"

    if b2.OUT_JSON.exists():
        results = json.loads(b2.OUT_JSON.read_text(encoding="utf-8"))
    else:
        results = {
            "hardware": "AMD Ryzen 7 5800XT + Dual-Channel DDR4-3200 + Samsung 970 EVO Plus NVMe (Pure CPU)",
            "minicpm5_kv": [],
            "qwen4_qsa_kv": [],
        }

    done_mc = {r["tag"] for r in results.get("minicpm5_kv", [])}
    done_q4 = {r["tag"] for r in results.get("qwen4_qsa_kv", [])}

    kv_env_fp16 = {
        "LLAMA_MNEME_KV": "1",
        "LLAMA_MNEME_KV_DIR": str(b2.SLAB_DIR),
        "LLAMA_MNEME_KV_QUANT": "fp16",
        "LLAMA_MNEME_KV_RAM_FRAC": "0.20",
        "LLAMA_MNEME_KV_BUDGET": "0.125",
        "LLAMA_MNEME_KV_ALPHA": "0.25",
        "LLAMA_MNEME_KV_COFETCH": "1",
        "LLAMA_MNEME_KV_PREFETCH": "1",
        "LLAMA_MNEME_KV_THREADS": "6",
    }
    kv_env_q8 = {**kv_env_fp16, "LLAMA_MNEME_KV_QUANT": "q8_0"}

    print("\n================ PART A (cont): MiniCPM5-15B-A2.5B Live mneme-kv v2.0 ================", flush=True)
    mc_base = ["-nr", "--prio", "-1", "--poll", "50", "-b", "512", "-ub", "512", "--reasoning", "off"]
    mc_cases = [
        ("mc_16k_mneme_q8",         ["-c", "16384"],                                             p16k, 48, kv_env_q8),
        ("mc_32k_stock_fp16",       ["-c", "32768", "-fa", "on", "-ctk", "f16", "-ctv", "f16"], p32k, 48, {}),
        ("mc_32k_mneme_fp16",       ["-c", "32768"],                                             p32k, 48, kv_env_fp16),
        ("mc_32k_mneme_q8",         ["-c", "32768"],                                             p32k, 48, kv_env_q8),
        ("mc_32k_ssd4600_mneme_q8", ["-c", "32768", "--moe-ssd-mb", "4600"],                     p32k, 48, kv_env_q8),
        ("mc_64k_stock_fp16",       ["-c", "65536", "-fa", "on", "-ctk", "f16", "-ctv", "f16"], p64k, 32, {}),
        ("mc_64k_mneme_q8",         ["-c", "65536"],                                             p64k, 32, kv_env_q8),
        ("mc_64k_ssd4600_mneme_q8", ["-c", "65536", "--moe-ssd-mb", "4600"],                     p64k, 32, kv_env_q8),
    ]
    for tag, args, pf, ng, eenv in mc_cases:
        if tag in done_mc:
            print(f"  [SKIP DONE] {tag}", flush=True)
            continue
        r = b2.run_case(tag, b2.CLI_NOOMP, b2.M_MINICPM, mc_base + args, threads=4, prompt_file=pf, n_gen=ng, env_extra=eenv, timeout_s=1800)
        results["minicpm5_kv"].append(r)
        b2.save(results)
        print(
            f"  {tag:26s}: pp={r['pp_tps']:6.1f} | tg={r['tg_tps']:5.2f} tok/s | ws={r['peak_ws_gib']:5.2f}G | "
            f"hit={r['mneme_kv_ram_hit_pct']}% pf={r['mneme_kv_pf_rd']} sync={r['mneme_kv_sync_rd']} io={r['mneme_kv_io_wait_ms']}ms | "
            f"NIAH={'PASS' if r['needle_hit'] else 'MISS'} ({r['assistant_reply'][:40]}) | ui_dr={r['ui_drops_16ms']}",
            flush=True,
        )

    print("\n================ PART B: Qwen4-35B-A3B Native QSA mneme-kv v2.0 ================", flush=True)
    q4_omp     = {"KMP_BLOCKTIME": "1"}
    q4_kv_16fp = {**q4_omp, **kv_env_fp16, "LLAMA_MNEME_KV_RAM_FRAC": "0.25"}
    q4_kv_16q8 = {**q4_omp, **kv_env_q8,   "LLAMA_MNEME_KV_RAM_FRAC": "0.25"}
    q4_kv_32q8 = {**q4_omp, **kv_env_q8,   "LLAMA_MNEME_KV_RAM_FRAC": "0.20"}
    q4_base    = ["-b", "512", "-ub", "512", "--moe-ssd-mb", "4250", "--reasoning-budget", "0"]
    q4_cases = [
        ("q4_16k_stock_qsa_fp16", ["-c", "16384", "-fa", "on", "-ctk", "f16", "-ctv", "f16"], p16k, 32, q4_omp),
        ("q4_16k_mneme_qsa_fp16", ["-c", "16384"],                                            p16k, 32, q4_kv_16fp),
        ("q4_16k_mneme_qsa_q8",   ["-c", "16384"],                                            p16k, 32, q4_kv_16q8),
        ("q4_32k_stock_qsa_fp16", ["-c", "32768", "-fa", "on", "-ctk", "f16", "-ctv", "f16"], p32k, 32, q4_omp),
        ("q4_32k_mneme_qsa_q8",   ["-c", "32768"],                                            p32k, 32, q4_kv_32q8),
    ]
    for tag, args, pf, ng, eenv in q4_cases:
        if tag in done_q4:
            print(f"  [SKIP DONE] {tag}", flush=True)
            continue
        r = b2.run_case(tag, b2.CLI_OMP, b2.M_Q4_V2A, q4_base + args, threads=5, prompt_file=pf, n_gen=ng, env_extra=eenv, timeout_s=1800)
        results["qwen4_qsa_kv"].append(r)
        b2.save(results)
        print(
            f"  {tag:26s}: pp={r['pp_tps']:6.1f} | tg={r['tg_tps']:5.2f} tok/s | ws={r['peak_ws_gib']:5.2f}G | "
            f"hit={r['mneme_kv_ram_hit_pct']}% pf={r['mneme_kv_pf_rd']} sync={r['mneme_kv_sync_rd']} io={r['mneme_kv_io_wait_ms']}ms | "
            f"NIAH={'PASS' if r['needle_hit'] else 'MISS'} ({r['assistant_reply'][:40]}) | ui_dr={r['ui_drops_16ms']}",
            flush=True,
        )

    print(f"\nALL_PHASE_B2_FAST_COMPLETE -> {b2.OUT_JSON}", flush=True)

if __name__ == "__main__":
    main()
