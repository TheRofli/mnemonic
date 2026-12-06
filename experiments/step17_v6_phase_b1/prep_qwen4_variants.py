"""Prepare Qwen4-35B-A3B optimized artifacts inside D:\mnemonic-models\qwen4:
  1. mtp-Qwen4-35B-A3B-Q4_0.gguf -> mtp-Qwen4-35B-A3B-Q4_0-65k.gguf (FR-Spec 65k d2t)
  2. qwen4_e5_v2a-00001-of-00002.gguf (+ 0-byte NTFS hardlink split-2) — proven E5 V2a (PPL -0.89%, KLD 0.041)
  3. qwen4_e6_q3k-00001-of-00002.gguf (+ 0-byte NTFS hardlink split-2) — E6 (V4 safe dense Q4_K + routed _exps -> Q3_K, keeping hc_* Q8_0!)
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\gguf-py")
import gguf

QUANT_EXE = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-noomp\bin\llama-quantize.exe")
QWEN_DIR  = Path(r"D:\mnemonic-models\qwen4")
ORIG_S1   = QWEN_DIR / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
ORIG_S2   = QWEN_DIR / "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
MTP_Q8    = QWEN_DIR / "mtp-Qwen4-35B-A3B-Q8_0.gguf"
MTP_Q4    = QWEN_DIR / "mtp-Qwen4-35B-A3B-Q4_0.gguf"
MTP_65K   = QWEN_DIR / "mtp-Qwen4-35B-A3B-Q4_0-65k.gguf"

BLK_0_39 = r"^blk\.([0-9]|[1-3][0-9])\."


def run_quant(args: list[str], src: Path, dst: Path, qmode: str, keep_split: bool = False) -> None:
    cmd = [str(QUANT_EXE), "--allow-requantize"]
    if keep_split:
        cmd.append("--keep-split")
    cmd += args + [str(src), str(dst), qmode, "12"]
    env = os.environ.copy()
    env["LLAMA_QUANT_NO_MMAP"] = "1"
    env["LLAMA_QUANT_SKIP_UNCHANGED_SPLITS"] = "1"
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    dt = time.perf_counter() - t0
    if p.returncode != 0:
        print(p.stdout[-1500:], p.stderr[-1500:], flush=True)
        raise RuntimeError(f"llama-quantize failed rc={p.returncode}")
    txt = p.stdout + "\n" + p.stderr
    m_org = re.search(r"model size\s*=\s*([\d.]+)\s*MiB", txt)
    m_new = re.search(r"quant size\s*=\s*([\d.]+)\s*MiB", txt)
    org_s = m_org.group(1) if m_org else "?"
    new_s = m_new.group(1) if m_new else "?"
    print(f"[QUANT] {dst.name}: {org_s} -> {new_s} MiB ({dt:.1f}s)", flush=True)


def build_frspec_65k() -> None:
    if MTP_65K.exists() and MTP_65K.stat().st_size > 700_000_000:
        print(f"[SKIP] {MTP_65K.name} already exists ({MTP_65K.stat().st_size/1024**2:.1f} MiB)", flush=True)
        return
    if not MTP_Q4.exists():
        run_quant([], MTP_Q8, MTP_Q4, "Q4_0", keep_split=False)

    # Reuse exact FR-Spec 65k d2t slicing logic from step12
    sys.path.insert(0, r"D:\Research\moe-ssd-cpu\experiments\step12_qwen4_opt")
    import build_frspec_65k_mtp as fr
    fr.SRC = MTP_Q4
    fr.DST = MTP_65K
    fr.main()


def ensure_split_variant(prefix_name: str, extra_args: list[str]) -> Path:
    s1 = QWEN_DIR / f"{prefix_name}-00001-of-00002.gguf"
    s2 = QWEN_DIR / f"{prefix_name}-00002-of-00002.gguf"
    if not s2.exists():
        os.link(ORIG_S2, s2)
        print(f"[LINK] Hardlinked split-2 -> {s2.name} (0 extra bytes)", flush=True)
    if s1.exists() and s1.stat().st_size > 10_000_000_000:
        print(f"[SKIP] {s1.name} already exists ({s1.stat().st_size/1024**3:.2f} GiB)", flush=True)
        return s1
    run_quant(extra_args, ORIG_S1, QWEN_DIR / prefix_name, "COPY", keep_split=True)
    assert s1.exists(), f"Missing {s1}"
    return s1


def main() -> None:
    assert ORIG_S1.exists() and ORIG_S2.exists() and MTP_Q8.exists(), "Missing Qwen4 downloads!"
    build_frspec_65k()

    # 1. E5 V2a (proven PPL -0.89%, KLD 0.041, -617 MiB)
    ensure_split_variant("qwen4_e5_v2a", [
        "--output-tensor-type", "q6_k",
        "--tensor-type", rf"{BLK_0_39}(attn_qkv_gate|attn_q|ffn_(gate|up|down)_shexp)\.weight$=q4_k",
    ])

    # 2. E6 Fast (safe V4 dense Q4_K keeping hc_* Q8_0 + routed _exps -> Q3_K -> huge active-bytes & SSD drop!)
    ensure_split_variant("qwen4_e6_q3k", [
        "--output-tensor-type", "q4_k",
        "--tensor-type", rf"{BLK_0_39}(attn_qkv_gate|ssm_out|attn_q|attn_output|ffn_(gate|up|down)_shexp)\.weight$=q4_k",
        "--tensor-type", rf"{BLK_0_39}ffn_(gate|up|down|gate_up)_exps\.weight$=q3_k",
    ])
    print("ALL_QWEN4_VARIANTS_READY", flush=True)


if __name__ == "__main__":
    main()
