"""Step 14 (Part 1) — E5 Surgical Dense Q8_0 Requantization KLD Sensitivity Matrix on Qwen4-35B-A3B.

Tests 6 surgical tensor-group requantization presets (keeping 100% of routed _exps,
token_embd, ffn_gate_inp, blk.40, and split-2 20B Engram byte-exact untouched) via
real `llama-perplexity --kl-divergence` (8 chunks x 512 = 4,096 tokens on mixed RU/EN/C++ corpus).

Disk hygiene:
  - Uses LLAMA_QUANT_NO_MMAP=1 (zero NTFS Standby pollution on original GGUF)
  - Uses LLAMA_QUANT_SKIP_UNCHANGED_SPLITS=1 + NTFS hardlink for split 2 (0 extra bytes!)
  - Overwrites a single working split-1 file in models/qwen4/E5_work/ between variants
  - Deletes temporary ~3.8 GiB .kld logits file in `finally:`
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

QUANT_EXE = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-noomp\bin\llama-quantize.exe")
PPL_EXE   = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-noomp\bin\llama-perplexity.exe")
ORIG_S1   = Path(r"D:\Research\moe-ssd-cpu\models\qwen4\UD-Q4_K_M\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
ORIG_S2   = Path(r"D:\Research\moe-ssd-cpu\models\qwen4\UD-Q4_K_M\Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf")
WORK_DIR    = Path(r"D:\Research\moe-ssd-cpu\models\qwen4\E5_work")
WORK_PREFIX = WORK_DIR / "qwen4_e5"
WORK_S1     = WORK_DIR / "qwen4_e5-00001-of-00002.gguf"
WORK_S2     = WORK_DIR / "qwen4_e5-00002-of-00002.gguf"

KLD_TEXT  = Path(r"D:\Research\moe-ssd-cpu\experiments\step12_qwen4_opt\eval_kld_corpus.txt")
OUT_DIR   = Path(__file__).resolve().parent
KLD_BASE  = OUT_DIR / "qwen4_e5_base.kld"
OUT_JSON  = OUT_DIR / "e5_kld_matrix.json"

BLK_0_39 = r"^blk\.([0-9]|[1-3][0-9])\."

VARIANTS: list[dict] = [
    {
        "id": "V1_qkv_gate_q4_0",
        "desc": "ONLY attn_qkv_gate -> Q4_0 (-360 MiB); tests linear-attn gate tolerance to Q4_0_8x8",
        "args": ["--tensor-type", rf"{BLK_0_39}attn_qkv_gate\.weight$=q4_0"],
    },
    {
        "id": "V2a_claude_safe_q4_k",
        "desc": "attn_qkv_gate + attn_q + ffn_*_shexp -> Q4_K, output -> Q6_K (keeps ssm_out, attn_output, hc_* at Q8_0)",
        "args": [
            "--output-tensor-type", "q6_k",
            "--tensor-type", rf"{BLK_0_39}(attn_qkv_gate|attn_q|ffn_(gate|up|down)_shexp)\.weight$=q4_k",
        ],
    },
    {
        "id": "V2b_all_safe_q4_k",
        "desc": "attn_qkv_gate + ssm_out + attn_q + attn_output + ffn_*_shexp -> Q4_K, output -> Q6_K (keeps hc_* at Q8_0)",
        "args": [
            "--output-tensor-type", "q6_k",
            "--tensor-type", rf"{BLK_0_39}(attn_qkv_gate|ssm_out|attn_q|attn_output|ffn_(gate|up|down)_shexp)\.weight$=q4_k",
        ],
    },
    {
        "id": "V3_all_safe_q4_0",
        "desc": "attn_qkv_gate + ssm_out + attn_q + attn_output + ffn_*_shexp -> Q4_0 (Q4_0_8x8), output -> Q6_K (keeps hc_* at Q8_0)",
        "args": [
            "--output-tensor-type", "q6_k",
            "--tensor-type", rf"{BLK_0_39}(attn_qkv_gate|ssm_out|attn_q|attn_output|ffn_(gate|up|down)_shexp)\.weight$=q4_0",
        ],
    },
    {
        "id": "V4_all_safe_q4_k_out_q4_k",
        "desc": "Same as V2b EXCEPT output.weight -> Q4_K (tests LM head Q6_K vs Q4_K, saves extra ~108 MiB)",
        "args": [
            "--output-tensor-type", "q4_k",
            "--tensor-type", rf"{BLK_0_39}(attn_qkv_gate|ssm_out|attn_q|attn_output|ffn_(gate|up|down)_shexp)\.weight$=q4_k",
        ],
    },
    {
        "id": "V5_plus_hc_q4_k",
        "desc": "Same as V2b PLUS hc_(attn|ffn)_(down_inject|up) -> Q4_K (tests Hyper-Connection sensitivity!)",
        "args": [
            "--output-tensor-type", "q6_k",
            "--tensor-type", rf"{BLK_0_39}(attn_qkv_gate|ssm_out|attn_q|attn_output|ffn_(gate|up|down)_shexp|hc_(attn|ffn)_(down_inject|up))\.weight$=q4_k",
        ],
    },
]


def ensure_split2_hardlink() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    if not WORK_S2.exists():
        os.link(ORIG_S2, WORK_S2)
        print(f"[LINK] Hardlinked split-2 -> {WORK_S2} (0 extra bytes)", flush=True)


def run_quantize(variant: dict) -> dict:
    if WORK_S1.exists():
        WORK_S1.unlink()
    cmd = [
        str(QUANT_EXE),
        "--allow-requantize",
        "--keep-split",
        *variant["args"],
        str(ORIG_S1),
        str(WORK_PREFIX),
        "COPY",
        "12",
    ]
    env = os.environ.copy()
    env["LLAMA_QUANT_NO_MMAP"] = "1"
    env["LLAMA_QUANT_SKIP_UNCHANGED_SPLITS"] = "1"
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    dt = time.perf_counter() - t0
    txt = p.stdout + "\n" + p.stderr
    org_mib = new_mib = 0.0
    m_org = re.search(r"model size\s*=\s*([\d.]+)\s*MiB", txt)
    m_new = re.search(r"quant size\s*=\s*([\d.]+)\s*MiB", txt)
    if m_org:
        org_mib = float(m_org.group(1))
    if m_new:
        new_mib = float(m_new.group(1))
    saved_mib = round(org_mib - new_mib, 2)
    n_conv = len(re.findall(r"converting to ", txt))
    s1_bytes = WORK_S1.stat().st_size if WORK_S1.exists() else 0
    print(
        f"[QUANT {variant['id']:26s}] rc={p.returncode} wall={dt:4.1f}s "
        f"converted={n_conv:3d} saved={saved_mib:6.2f} MiB (s1={s1_bytes/1024**3:.3f} GiB)",
        flush=True,
    )
    if p.returncode != 0 or not WORK_S1.exists():
        print(txt[-1500:], flush=True)
        raise RuntimeError(f"llama-quantize failed or missing {WORK_S1} for {variant['id']}")
    return {
        "rc": p.returncode,
        "wall_s": round(dt, 1),
        "n_converted": n_conv,
        "org_mib": org_mib,
        "new_mib": new_mib,
        "saved_mib": saved_mib,
        "split1_gib": round(s1_bytes / 1024**3, 3),
    }


def parse_kld_output(txt: str) -> dict:
    out: dict = {"lines": []}
    for line in txt.splitlines():
        s = line.strip()
        if any(k in s for k in ("Final estimate: PPL", "Mean PPL(", "Mean    KLD", "Mean KLD", "99.0%   KLD", "Same top p", "Median  KLD", "Maximum KLD", "Cor(ln(")):
            if not s.startswith("["):
                out["lines"].append(s)
    m_ppl_q = re.search(r"Mean PPL\(Q\)\s*:\s*([\d.]+)", txt)
    m_ppl_f = re.search(r"Final estimate:\s*PPL\s*=\s*([\d.]+)", txt)
    if m_ppl_q:
        out["ppl"] = float(m_ppl_q.group(1))
    elif m_ppl_f:
        out["ppl"] = float(m_ppl_f.group(1))
    m_ppl_b = re.search(r"Mean PPL\(base\)\s*:\s*([\d.]+)", txt)
    if m_ppl_b:
        out["ppl_base"] = float(m_ppl_b.group(1))
    m_ratio = re.search(r"Mean PPL\(Q\)/PPL\(base\)\s*:\s*([\d.]+)", txt)
    if m_ratio:
        out["ppl_rel_pct"] = round((float(m_ratio.group(1)) - 1.0) * 100.0, 3)
    m_mean = re.search(r"Mean\s+KLD:\s*([\d.]+)", txt)
    if m_mean:
        out["mean_kld"] = float(m_mean.group(1))
    m_p99 = re.search(r"99\.0%\s+KLD:\s*([\d.]+)", txt)
    if m_p99:
        out["p99_kld"] = float(m_p99.group(1))
    m_max = re.search(r"Maximum KLD:\s*([\d.]+)", txt)
    if m_max:
        out["max_kld"] = float(m_max.group(1))
    m_med = re.search(r"Median\s+KLD:\s*([\d.]+)", txt)
    if m_med:
        out["median_kld"] = float(m_med.group(1))
    m_top1 = re.search(r"Same top p:\s*([\d.]+)", txt)
    if m_top1:
        out["same_top1_pct"] = float(m_top1.group(1))
    return out


def run_kld(tag: str, model_path: Path, is_base: bool = False) -> dict:
    cmd = [
        str(PPL_EXE), "-m", str(model_path),
        "-ngl", "0", "-t", "8", "--prio", "-1", "--poll", "0",
        "-lm", "dio", "--moe-ssd-mb", "0",
        "-c", "512", "-b", "512", "-ub", "128",
        "-f", str(KLD_TEXT), "--chunks", "8",
        "--kl-divergence-base", str(KLD_BASE),
    ]
    if not is_base:
        cmd.append("--kl-divergence")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_MOE_", "OMP_", "KMP_"))}
    env["CUDA_VISIBLE_DEVICES"] = ""
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    dt = time.perf_counter() - t0
    txt = p.stdout + "\n" + p.stderr
    parsed = parse_kld_output(txt)
    parsed["tag"] = tag
    parsed["rc"] = p.returncode
    parsed["wall_s"] = round(dt, 1)
    print(
        f"[KLD   {tag:26s}] rc={p.returncode} wall={dt:5.1f}s "
        f"PPL={parsed.get('ppl')} meanKLD={parsed.get('mean_kld')} "
        f"p99={parsed.get('p99_kld')} sameTop1={parsed.get('same_top1_pct')}%",
        flush=True,
    )
    if p.returncode != 0:
        print(txt[-1500:], flush=True)
    return parsed


def save_json(data: dict) -> None:
    OUT_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    for p in (QUANT_EXE, PPL_EXE, ORIG_S1, ORIG_S2, KLD_TEXT):
        assert p.exists(), f"Missing required file: {p}"
    ensure_split2_hardlink()

    results: dict = {
        "note": "Step 14 E5 surgical dense Q8_0 requantization KLD matrix on Qwen4-35B-A3B-UD-Q4_K_M (4,096 tok RU/EN/C++ corpus).",
        "baseline": {},
        "variants": {},
    }

    try:
        if KLD_BASE.exists():
            KLD_BASE.unlink()
        print("=== 1. Saving original UD-Q4_K_M baseline logits (8 chunks x 512 = 4,096 tok) ===", flush=True)
        results["baseline"] = run_kld("orig_UD_Q4_K_M", ORIG_S1, is_base=True)
        save_json(results)
        base_ppl = results["baseline"].get("ppl", 0.0)

        print("\n=== 2. Running 6 surgical E5 variants (quantize -> KLD) ===", flush=True)
        for v in VARIANTS:
            q_info = run_quantize(v)
            k_info = run_kld(v["id"], WORK_S1, is_base=False)
            if base_ppl and k_info.get("ppl"):
                k_info["ppl_rel_pct"] = round((k_info["ppl"] / base_ppl - 1.0) * 100.0, 3)
            results["variants"][v["id"]] = {
                "desc": v["desc"],
                "args": v["args"],
                "quant": q_info,
                "kld": k_info,
            }
            save_json(results)

        print("\n=== E5 KLD SUMMARY TABLE ===", flush=True)
        print(f"{'Variant':26s} | {'Saved':>8s} | {'PPL':>7s} | {'dPPL%':>7s} | {'MeanKLD':>8s} | {'p99KLD':>7s} | {'Top1%':>6s}", flush=True)
        print("-" * 86, flush=True)
        print(f"{'orig_UD_Q4_K_M (base)':26s} | {'0.0 MiB':>8s} | {base_ppl:7.4f} | {'+0.000%':>7s} | {'0.0000':>8s} | {'0.000':>7s} | {'100.0%':>6s}", flush=True)
        for vid, entry in results["variants"].items():
            q = entry["quant"]
            k = entry["kld"]
            ppl = k.get("ppl", 0.0)
            dppl = k.get("ppl_rel_pct", 0.0)
            mk = k.get("mean_kld", 0.0)
            p99 = k.get("p99_kld", 0.0)
            t1 = k.get("same_top1_pct", 0.0)
            print(
                f"{vid:26s} | {q['saved_mib']:6.1f} M | {ppl:7.4f} | {dppl:+6.3f}% | {mk:8.5f} | {p99:7.4f} | {t1:5.2f}%",
                flush=True,
            )
    finally:
        if KLD_BASE.exists():
            KLD_BASE.unlink()
            print(f"[CLEANUP] Deleted temporary {KLD_BASE.name}", flush=True)

    print(f"\n[DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
