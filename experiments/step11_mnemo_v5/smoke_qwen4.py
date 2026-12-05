"""Quick diagnostic smoke test for Qwen4-35B-A3B-UD-Q4_K_M (2-file split + embedded/external MTP) on mnemo v5 Clang 23.1.7."""
from __future__ import annotations

import hashlib
import os
import subprocess
import time
from pathlib import Path

CLI = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-clang\bin\llama-cli.exe")
M_MAIN = Path(r"D:\Research\moe-ssd-cpu\models\qwen4\UD-Q4_K_M\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
M_MTP = Path(r"D:\Research\moe-ssd-cpu\models\qwen4\MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf")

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


def strip_timings(txt: str) -> str:
    lines = [
        l for l in txt.splitlines()
        if not l.strip().startswith("[ Prompt:") and not l.strip().startswith("Exiting...")
    ]
    return "\n".join(lines).strip()


def run_one(tag: str, pkey: str, extra: list[str], n_gen: int = 128, th: int = 7) -> str:
    cmd = [
        str(CLI), "-m", str(M_MAIN),
        "-t", str(th), "-td", str(th),
        "-c", "4096", "--temp", "0", "--seed", "42",
        "-n", str(n_gen), "--single-turn", "--simple-io", "--show-timings",
        "-p", PROMPTS[pkey],
        *extra,
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_MOE_SSD_")}
    env["CUDA_VISIBLE_DEVICES"] = ""
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    dt = time.perf_counter() - t0
    clean = strip_timings(p.stdout)
    sha = hashlib.sha256(clean.encode("utf-8")).hexdigest()[:16]
    interesting = []
    for line in (p.stdout + "\n" + p.stderr).splitlines():
        s = line.strip()
        if any(k in s for k in ("Generation:", "[moe-ssd", "lazy read enabled", "draft", "error", "Error", "MTP", "accept")):
            interesting.append(s)
    print(f"\n[{tag}] rc={p.returncode} wall={dt:.1f}s sha={sha} len={len(clean)}", flush=True)
    for l in interesting[:12]:
        print(f"  {l}", flush=True)
    if p.returncode != 0:
        print("  STDERR TAIL:", "\n  ".join(p.stderr.splitlines()[-15:]), flush=True)
    return sha


def main() -> None:
    print("=== QWEN4-35B-A3B-UD-Q4_K_M DIAGNOSTIC SMOKE (n=128, -t 7) ===", flush=True)
    # Run mnemo Direct I/O FIRST (before any mmap touches 00001-of-00002.gguf!)
    s_m6_nospec = run_one("mnemo 6000MB NO-SPEC", "prose", ["--moe-ssd-mb", "6000", "--moe-ssd-stats"])
    s_m6_mtp3 = run_one("mnemo 6000MB EMBEDDED MTP n=3", "prose", ["--moe-ssd-mb", "6000", "--moe-ssd-stats", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"])
    s_m6_mtp4 = run_one("mnemo 6000MB EMBEDDED MTP n=4", "prose", ["--moe-ssd-mb", "6000", "--moe-ssd-stats", "--spec-type", "draft-mtp", "--spec-draft-n-max", "4"])
    s_m6_code_mtp = run_one("CODE mnemo 6000MB EMBEDDED MTP n=3", "code", ["--moe-ssd-mb", "6000", "--moe-ssd-stats", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"])
    # Full-RAM references using -lm dio (zero Windows Standby pollution on 00001!)
    s_ref = run_one("Full-RAM (-lm dio) NO-SPEC", "prose", ["-lm", "dio", "--moe-ssd-mb", "0"])
    s_mtp_emb = run_one("Full-RAM (-lm dio) EMBEDDED MTP n=3", "prose", ["-lm", "dio", "--moe-ssd-mb", "0", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"])
    s_mtp_ext = run_one("Full-RAM (-lm dio) EXT Q8_0 MTP n=3", "prose", ["-lm", "dio", "--moe-ssd-mb", "0", "-md", str(M_MTP), "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"])
    s_ref_code = run_one("CODE Full-RAM (-lm dio) NO-SPEC", "code", ["-lm", "dio", "--moe-ssd-mb", "0"])
    s_ref_code_mtp = run_one("CODE Full-RAM (-lm dio) EMBEDDED MTP n=3", "code", ["-lm", "dio", "--moe-ssd-mb", "0", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"])
    print("\n=== BIT-EXACT SUMMARY ===", flush=True)
    print(f"  PROSE NO-SPEC: Full-RAM={s_ref} vs mnemo6000={s_m6_nospec} -> EXACT={s_m6_nospec==s_ref}", flush=True)
    print(f"  PROSE MTP n=3: Full-RAM={s_mtp_emb} vs mnemo6000={s_m6_mtp3} -> EXACT={s_m6_mtp3==s_mtp_emb} (ext_mtp={s_mtp_ext})", flush=True)
    print(f"  CODE  MTP n=3: Full-RAM={s_ref_code_mtp} vs mnemo6000={s_m6_code_mtp} -> EXACT={s_m6_code_mtp==s_ref_code_mtp} (nospec={s_ref_code})", flush=True)


if __name__ == "__main__":
    main()
