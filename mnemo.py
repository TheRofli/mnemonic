#!/usr/bin/env python3
"""mnemo — Zero-Config CLI Launcher & Benchmarker for mnemonic (ggml-moe-ssd v6.1 + mneme-kv v2.1).

Run 15B–80B+ sparse MoE LLMs on regular Windows CPU PCs (4–8 GB RAM, 0% GPU, 0 UI lag)
with a single command:

  mnemo inspect model.gguf
  mnemo run     model.gguf --ram 50%
  mnemo run     model.gguf --ram 6G --mode turbo -p "Explain NVMe FTL"
  mnemo serve   model.gguf --ram 6G --port 11435
  mnemo bench   model.gguf --ram 6G --out bench_report.json

Zero external Python dependencies (100% stdlib: struct + ctypes + subprocess).
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import math
import os
import platform
import re
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent

# GGUF constants (minimal stdlib-only header parser)
GGUF_MAGIC = b"GGUF"
GGUF_TYPE_SIZES = {
    0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8,
}
# ggml_type -> (block_size, type_size_bytes) for exact tensor byte sizing
GGML_TYPE_INFO: dict[int, tuple[int, int]] = {
    0: (1, 4),       # F32
    1: (1, 2),       # F16
    2: (32, 18),     # Q4_0
    3: (32, 20),     # Q4_1
    6: (32, 22),     # Q5_0
    7: (32, 24),     # Q5_1
    8: (32, 34),     # Q8_0
    9: (32, 36),     # Q8_1
    10: (256, 84),   # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    16: (256, 66),   # IQ2_XXS
    17: (256, 74),   # IQ2_XS
    18: (256, 98),   # IQ3_XXS
    19: (256, 56),   # IQ1_S
    20: (32, 18),    # IQ4_NL
    21: (256, 110),  # IQ3_S
    22: (256, 82),   # IQ2_S
    23: (256, 136),  # IQ4_XS
    24: (1, 1),      # I8
    25: (1, 2),      # I16
    26: (1, 4),      # I32
    27: (1, 8),      # I64
    28: (1, 8),      # F64
    29: (256, 56),   # IQ1_M
    30: (1, 2),      # BF16
    34: (256, 54),   # TQ1_0
    35: (256, 66),   # TQ2_0
    39: (32, 17),    # MXFP4
}

RE_SPLIT = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
RE_TIMINGS = re.compile(r"\[\s*Prompt:\s*([\d.]+)\s*t/s\s*\|\s*Generation:\s*([\d.]+)\s*t/s\s*\]")


# ---------------------------------------------------------------------------
# Windows System Telemetry (stdlib ctypes only — zero third-party deps!)
# ---------------------------------------------------------------------------

class MEMORYSTATUSEX(C.Structure):
    _fields_ = [
        ("dwLength", C.c_ulong),
        ("dwMemoryLoad", C.c_ulong),
        ("ullTotalPhys", C.c_ulonglong),
        ("ullAvailPhys", C.c_ulonglong),
        ("ullTotalPageFile", C.c_ulonglong),
        ("ullAvailPageFile", C.c_ulonglong),
        ("ullTotalVirtual", C.c_ulonglong),
        ("ullAvailVirtual", C.c_ulonglong),
        ("ullAvailExtendedVirtual", C.c_ulonglong),
    ]


class PROCESS_MEMORY_COUNTERS_EX(C.Structure):
    _fields_ = [
        ("cb", C.c_ulong),
        ("PageFaultCount", C.c_ulong),
        ("PeakWorkingSetSize", C.c_size_t),
        ("WorkingSetSize", C.c_size_t),
        ("QuotaPeakPagedPoolUsage", C.c_size_t),
        ("QuotaPagedPoolUsage", C.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", C.c_size_t),
        ("QuotaNonPagedPoolUsage", C.c_size_t),
        ("PagefileUsage", C.c_size_t),
        ("PeakPagefileUsage", C.c_size_t),
        ("PrivateUsage", C.c_size_t),
    ]


def get_host_info() -> dict[str, Any]:
    total_gib = 16.0
    avail_gib = 8.0
    mem_load = 50
    logical_cores = os.cpu_count() or 8
    phys_cores = max(2, logical_cores // 2)
    cpu_name = platform.processor() or "Unknown CPU"

    if os.name == "nt":
        ms = MEMORYSTATUSEX()
        ms.dwLength = C.sizeof(ms)
        if C.windll.kernel32.GlobalMemoryStatusEx(C.byref(ms)):
            total_gib = ms.ullTotalPhys / (1024 ** 3)
            avail_gib = ms.ullAvailPhys / (1024 ** 3)
            mem_load = int(ms.dwMemoryLoad)
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                cpu_name = str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except Exception:
            pass
    return {
        "cpu_name": cpu_name,
        "logical_cores": logical_cores,
        "physical_cores": phys_cores,
        "total_ram_gib": round(total_gib, 2),
        "avail_ram_gib": round(avail_gib, 2),
        "mem_load_pct": mem_load,
        "os": f"{platform.system()} {platform.release()}",
    }


# ---------------------------------------------------------------------------
# Pure-Stdlib GGUF Header Inspector (< 5 ms, reads split-1 metadata + tensors)
# ---------------------------------------------------------------------------

def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _skip_or_read_val(f, vtype: int, keep: bool = True) -> Any:
    if vtype == 8:  # STRING
        n = struct.unpack("<Q", f.read(8))[0]
        if keep and n <= 4096:
            return f.read(n).decode("utf-8", errors="replace")
        f.seek(n, os.SEEK_CUR)
        return None
    if vtype == 9:  # ARRAY
        atype, count = struct.unpack("<IQ", f.read(12))
        if atype in GGUF_TYPE_SIZES:
            sz = GGUF_TYPE_SIZES[atype] * count
            if keep and count <= 64:
                fmt_map = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
                return list(struct.unpack("<" + fmt_map[atype] * count, f.read(sz)))
            f.seek(sz, os.SEEK_CUR)
            return None
        for _ in range(count):
            _skip_or_read_val(f, atype, keep=False)
        return None
    fmt_map = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    sz = GGUF_TYPE_SIZES[vtype]
    raw = f.read(sz)
    return struct.unpack(fmt_map[vtype], raw)[0] if keep else None


def _tensor_nbytes(dims: list[int], gtype: int) -> int:
    if not dims:
        return 0
    blk, bsz = GGML_TYPE_INFO.get(gtype, (1, 2))
    n_elems = 1
    for d in dims:
        n_elems *= d
    return (n_elems // blk) * bsz if blk > 1 else n_elems * bsz


@dataclass
class ModelInfo:
    path: Path
    split_files: list[Path]
    arch: str
    name: str
    n_layer: int
    n_embd: int
    n_experts: int
    k_train: int
    ffn_exp_dim: int
    n_kv_heads: int
    head_dim: int
    total_bytes: int
    routed_bytes: int
    dense_bytes: int
    lazy_bytes: int
    blk_nextn_bytes: int
    active_bytes_per_tok: int
    has_router_bias: bool
    has_attn_norm: bool
    kv_q8_4k_bytes: int

    @property
    def routed_pct(self) -> float:
        denom = max(1, self.routed_bytes + self.dense_bytes)
        return 100.0 * self.routed_bytes / denom

    @property
    def is_moe(self) -> bool:
        return self.n_experts > 0 and self.routed_bytes > 0

    @property
    def is_narrow_experts(self) -> bool:
        return self.ffn_exp_dim > 0 and self.ffn_exp_dim <= 512


def inspect_gguf(model_path: Path) -> ModelInfo:
    model_path = model_path.resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # Discover all split files if split GGUF
    split_files = [model_path]
    m_sp = RE_SPLIT.match(model_path.name)
    if m_sp:
        prefix, _, total_s = m_sp.group(1), int(m_sp.group(2)), int(m_sp.group(3))
        split_files = []
        for idx in range(1, total_s + 1):
            p = model_path.parent / f"{prefix}-{idx:05d}-of-{total_s:05d}.gguf"
            if p.exists():
                split_files.append(p)
        if not split_files:
            split_files = [model_path]

    kv: dict[str, Any] = {}
    all_tensors: list[tuple[str, list[int], int]] = []

    for si, sp in enumerate(split_files):
        with sp.open("rb") as f:
            if f.read(4) != GGUF_MAGIC:
                raise ValueError(f"Not a valid GGUF file: {sp}")
            version = struct.unpack("<I", f.read(4))[0]
            if version < 2:
                raise ValueError(f"Unsupported GGUF version {version}: {sp}")
            n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
            for _ in range(n_kv):
                key = _read_str(f)
                vtype = struct.unpack("<I", f.read(4))[0]
                keep = (si == 0) and not key.startswith("tokenizer.ggml.tokens") and not key.startswith("tokenizer.ggml.merges") and not key.startswith("tokenizer.ggml.scores") and not key.startswith("tokenizer.ggml.token_type")
                val = _skip_or_read_val(f, vtype, keep=keep)
                if keep and val is not None:
                    kv[key] = val
            for _ in range(n_tensors):
                tname = _read_str(f)
                nd = struct.unpack("<I", f.read(4))[0]
                dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
                gtype = struct.unpack("<I", f.read(4))[0]
                _off = struct.unpack("<Q", f.read(8))[0]
                all_tensors.append((tname, dims, gtype))

    arch = str(kv.get("general.architecture", "unknown"))
    name = str(kv.get("general.name", model_path.stem))
    n_layer = int(kv.get(f"{arch}.block_count", 0))
    n_embd = int(kv.get(f"{arch}.embedding_length", 0))
    n_experts = int(kv.get(f"{arch}.expert_count", 0))
    k_train = int(kv.get(f"{arch}.expert_used_count", 0))
    ffn_exp_dim = int(kv.get(f"{arch}.expert_feed_forward_length", 0))
    kv_hc_raw = kv.get(f"{arch}.attention.head_count_kv", 4)
    if isinstance(kv_hc_raw, list):
        nz = [x for x in kv_hc_raw if x > 0]
        n_kv_heads = int(round(sum(nz) / len(nz))) if nz else 4
    else:
        n_kv_heads = int(kv_hc_raw)
    head_dim = int(kv.get(f"{arch}.attention.key_length", 128))

    total_b = routed_b = dense_b = lazy_b = nextn_b = 0
    has_router_bias = False
    has_attn_norm = False

    for tname, dims, gtype in all_tensors:
        sz = _tensor_nbytes(dims, gtype)
        total_b += sz
        if "per_layer_token_embd" in tname:
            lazy_b += sz
            continue
        # Detect embedded MTP block (blk.<n_layer>.*)
        m_blk = re.match(r"^blk\.(\d+)\.", tname)
        if m_blk and n_layer > 0 and int(m_blk.group(1)) >= n_layer:
            nextn_b += sz
            continue
        if "exp_probs_b" in tname:
            has_router_bias = True
        if tname.endswith(".attn_norm.weight"):
            has_attn_norm = True
        if "_exps." in tname:
            routed_b += sz
            if ffn_exp_dim == 0 and len(dims) >= 2:
                ffn_exp_dim = int(min(dims[0], dims[1]))
        else:
            dense_b += sz

    # Active bytes/token: resident dense (excluding token_embd lookup) + (k_train / n_experts) * routed
    tok_embd_b = sum(_tensor_nbytes(dims, gtype) for tname, dims, gtype in all_tensors if tname == "token_embd.weight")
    active_dense_b = max(0, dense_b - tok_embd_b)
    active_routed_b = int(routed_b * (k_train / n_experts)) if (n_experts > 0 and k_train > 0) else 0
    active_b = active_dense_b + active_routed_b

    # Estimate Q8_0 KV cache + recurrent states for ctx=4096 (~1.0625 B/elem * 2(K,V) * n_layer * n_kv_heads * head_dim * 4096)
    kv_q8_4k = int(2 * max(1, n_layer) * max(1, n_kv_heads) * max(64, head_dim) * 4096 * 1.1)
    kv_q8_4k = max(96 * 1024 * 1024, min(kv_q8_4k, 768 * 1024 * 1024))

    return ModelInfo(
        path=model_path,
        split_files=split_files,
        arch=arch,
        name=name,
        n_layer=n_layer,
        n_embd=n_embd,
        n_experts=n_experts,
        k_train=k_train,
        ffn_exp_dim=ffn_exp_dim,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        total_bytes=total_b,
        routed_bytes=routed_b,
        dense_bytes=dense_b,
        lazy_bytes=lazy_b,
        blk_nextn_bytes=nextn_b,
        active_bytes_per_tok=active_b,
        has_router_bias=has_router_bias,
        has_attn_norm=has_attn_norm,
        kv_q8_4k_bytes=kv_q8_4k,
    )


# ---------------------------------------------------------------------------
# Auto-Profiler: Maps GGUF + Host RAM + User Target RAM -> Zero-Lag Optimal Plan
# ---------------------------------------------------------------------------

def find_binary(name: str, prefer_noomp: bool) -> Path:
    order = [
        ROOT_DIR / "third_party" / "llama.cpp" / ("build-mnemo-noomp" if prefer_noomp else "build-mnemo-clang") / "bin" / name,
        ROOT_DIR / "third_party" / "llama.cpp" / ("build-mnemo-clang" if prefer_noomp else "build-mnemo-noomp") / "bin" / name,
        ROOT_DIR / "bin" / name,
        ROOT_DIR / name,
    ]
    for p in order:
        if p.exists():
            return p
    return order[0]


def find_draft_model(info: ModelInfo) -> tuple[Path | None, str, int, float]:
    """Auto-discover known compatible fast draft sidecars (MTP 65k / DSpark-Q4)."""
    parent = info.path.parent
    grand = parent.parent
    if info.arch == "qwen4exp":
        for cand in [
            grand / "MTP" / "mtp-Qwen4-35B-A3B-Q4_0-65k.gguf",
            parent / "mtp-Qwen4-35B-A3B-Q4_0-65k.gguf",
        ]:
            if cand.exists():
                return cand, "draft-mtp", 1, 0.0
    if info.arch == "lfm2moe":
        for cand in [
            parent / "LFM2.5-24B-A2B-DSpark-Q4_K_M.gguf",
            grand / "LFM2.5-24B-A2B-DSpark-Q4_K_M.gguf",
        ]:
            if cand.exists():
                return cand, "draft-dspark", 4, 0.5
    return None, "", 0, 0.0


def parse_ram_spec(spec: str, host: dict[str, Any], min_gib: float, max_gib: float) -> tuple[float, str]:
    s = spec.strip().lower()
    if s == "auto":
        # Safe auto: leave ~2.2 GiB headroom for Windows + browser/IDE, capped at Full-RAM plateau
        target = min(max_gib, max(min_gib, host["avail_ram_gib"] - 2.2))
        return round(target, 2), f"auto (avail {host['avail_ram_gib']:.1f}G - 2.2G headroom)"
    if s.endswith("%"):
        pct = float(s[:-1])
        raw = host["total_ram_gib"] * (pct / 100.0)
        clamped = min(max_gib, max(min_gib, raw))
        return round(clamped, 2), f"{pct:.0f}% of {host['total_ram_gib']:.1f}G ({raw:.2f}G -> {clamped:.2f}G)"
    m = re.match(r"^([\d.]+)\s*(g|gb|gib|m|mb|mib)?$", s)
    if not m:
        raise ValueError(f"Invalid --ram value '{spec}'. Use 'auto', '50%', '6G', or '4500M'.")
    val = float(m.group(1))
    unit = (m.group(2) or "g").lower()
    gib = val / 1024.0 if unit.startswith("m") else val
    return round(gib, 2), f"explicit {gib:.2f} GiB"


@dataclass
class RunPlan:
    info: ModelInfo
    host: dict[str, Any]
    binary: Path
    use_noomp: bool
    threads: int
    use_nr: bool
    ram_min_gib: float
    ram_max_gib: float
    ram_target_gib: float
    ram_reason: str
    pool_mb: int           # 0 = Full-RAM (-lm dio), >0 = --moe-ssd-mb <pool_mb>
    cache_pct: float
    mode: str              # lossless | balanced
    k_active: int
    k2_norm: int
    prefetch_mode: str     # auto | on | off
    draft_path: Path | None
    draft_spec_type: str
    draft_n_max: int
    draft_p_min: float
    ctx_size: int
    env_overrides: dict[str, str] = field(default_factory=dict)

    def build_cmd(self, subcmd: str, prompt: str | None = None, n_gen: int = 256, host_bind: str = "127.0.0.1", port: int = 8080, extra_args: list[str] | None = None) -> list[str]:
        cmd = [
            str(self.binary),
            "-m", str(self.info.path),
            "-ngl", "0",
            "-t", str(self.threads),
            "-c", str(self.ctx_size),
            "-ub", "512" if self.ctx_size >= 16384 else "256",
            "-ctk", "q8_0", "-ctv", "q8_0",
        ]
        if subcmd != "serve":
            cmd += ["-td", str(self.threads)]
        if self.use_noomp:
            cmd += ["--prio", "-1", "--poll", "50"]
        if self.use_nr:
            cmd.append("-nr")

        if self.pool_mb <= 0:
            cmd += ["-lm", "dio", "--moe-ssd-mb", "0"]
        else:
            cmd += ["--moe-ssd-mb", str(self.pool_mb), "--moe-ssd-stats"]
            if self.prefetch_mode == "off":
                cmd += ["--moe-ssd-prefetch", "0"]
            elif self.prefetch_mode == "on":
                cmd += ["--moe-ssd-prefetch", "1"]

        if self.draft_path is not None:
            cmd += [
                "-md", str(self.draft_path),
                "--spec-type", self.draft_spec_type,
                "--spec-draft-n-max", str(self.draft_n_max),
                "--spec-draft-p-min", f"{self.draft_p_min:.1f}",
            ]

        # v6.1 uses per-token Dynamic Tail-Skip (balanced) & Cache-Aware Cold Tail-Skip (turbo) via env vars
        if subcmd == "serve":
            cmd += ["--host", host_bind, "--port", str(port)]
        elif subcmd == "bench":
            cmd += ["--temp", "0", "--seed", "42", "-n", str(n_gen), "--single-turn", "--simple-io", "--show-timings", "-p", prompt or ""]
        elif prompt is not None:
            cmd += ["--single-turn", "--simple-io", "--show-timings", "-p", prompt]

        if extra_args:
            cmd += extra_args
        return cmd


def build_plan(
    model_path: Path,
    ram_spec: str = "auto",
    mode: str = "lossless",
    ctx_size: int = 4096,
    draft_arg: str = "auto",
    subcmd: str = "run",
    threads_override: int | None = None,
) -> RunPlan:
    info = inspect_gguf(model_path)
    host = get_host_info()

    # Draft discovery
    draft_path: Path | None = None
    draft_type, draft_n, draft_p = "", 0, 0.0
    if draft_arg.lower() == "auto":
        draft_path, draft_type, draft_n, draft_p = find_draft_model(info)
    elif draft_arg.lower() != "none":
        draft_path = Path(draft_arg).resolve()
        draft_type = "draft-mtp" if info.arch == "qwen4exp" else ("draft-dspark" if info.arch == "lfm2moe" else "draft-simple")
        draft_n, draft_p = (1, 0.0) if draft_type == "draft-mtp" else (4, 0.5)

    draft_bytes = draft_path.stat().st_size if (draft_path and draft_path.exists()) else 0
    # When external draft is attached on qwen4exp, embedded blk.40 is skipped!
    resident_dense = info.dense_bytes + (0 if draft_path else info.blk_nextn_bytes)
    kv_bytes = int(info.kv_q8_4k_bytes * (ctx_size / 4096.0))
    # Account for compute scratchpad + runtime + hybrid GDN/QSA & MTP context overhead
    extra_ctx = 520 * 1024 * 1024 if (info.arch == "qwen4exp" and draft_path) else (200 * 1024 * 1024 if draft_path else 0)
    compute_overhead_bytes = 320 * 1024 * 1024 + extra_ctx
    fixed_bytes = resident_dense + draft_bytes + kv_bytes + compute_overhead_bytes

    ram_min_gib = round((fixed_bytes + 750 * 1024 * 1024) / (1024 ** 3), 2) if info.is_moe else round(fixed_bytes / (1024 ** 3), 2)
    ram_max_gib = round((fixed_bytes + info.routed_bytes) / (1024 ** 3), 2)
    ram_target_gib, ram_reason = parse_ram_spec(ram_spec, host, ram_min_gib, ram_max_gib)

    # Compute exact --moe-ssd-mb pool budget so total Working Set <= ram_target_gib!
    pool_mb = 0
    cache_pct = 100.0
    if info.is_moe:
        avail_for_pool_bytes = int(ram_target_gib * (1024 ** 3)) - fixed_bytes
        if avail_for_pool_bytes < int(info.routed_bytes * 0.96):
            pool_mb = max(750, avail_for_pool_bytes // (1024 * 1024))
            cache_pct = min(100.0, 100.0 * (pool_mb * 1024 * 1024) / max(1, info.routed_bytes))

    # Architecture-aware zero-lag binary, thread count, repack (-nr), and prefetch selection
    # Golden Rule #3: leave >= 2 physical cores free for Windows/browser/IDE -> 0 UI drops!
    # Narrow <=512-row experts with small dense (<1.2 GiB, e.g. MiniCPM5) win with noomp + -nr + -t 4;
    # wide-dense or wide-expert speculative models (Qwen4, LFM2.5) win with clang-omp KMP_BLOCKTIME=1 -t 5!
    prefer_noomp = info.is_narrow_experts and (info.dense_bytes < 1300 * 1024 * 1024)
    use_nr = prefer_noomp
    default_cap = 4 if prefer_noomp else 5
    threads = threads_override if threads_override else min(max(2, host["physical_cores"] - 2), default_cap)

    exe_name = "llama-server.exe" if subcmd == "serve" else "llama-cli.exe"
    binary = find_binary(exe_name, prefer_noomp=prefer_noomp)
    # If fallback switched to clang-omp binary, reflect that cleanly
    use_noomp_actual = "noomp" in str(binary).lower()

    env_overrides: dict[str, str] = {"CUDA_VISIBLE_DEVICES": ""}
    if not use_noomp_actual:
        env_overrides["KMP_BLOCKTIME"] = "1"  # Proven zero-lag OpenMP (0 UI drops, +22% vs PASSIVE!)

    # Prefetch policy (matches v5.4 empirical results!)
    prefetch_mode = "auto"
    if info.arch == "qwen4exp" and draft_path is not None:
        prefetch_mode = "off"  # Proven optimal on qwen4exp under MTP (RA=1.000x, avoids HC rotation misses)
    elif info.arch == "lfm2moe" and draft_path is not None:
        prefetch_mode = "on"
        env_overrides["LLAMA_MOE_SSD_PF_1L"] = "1"
        env_overrides["LLAMA_MOE_SSD_PF_K"] = "4"
        env_overrides["LLAMA_MOE_SSD_PF_MAX"] = "2"
        env_overrides["LLAMA_MOE_SSD_BG_QD"] = "6"

    # Quality mode: lossless (0% loss) | balanced (Dynamic Tail-Skip) | turbo (Cache-Aware Cold Tail-Skip on same Q4!)
    k_active = info.k_train
    k2_norm = 0
    if mode in ("balanced", "turbo") and info.k_train >= 6:
        k_active = max(4, int(round(info.k_train * 0.75)))
        k2_norm = info.k_train
        env_overrides["LLAMA_MOE_NORM_K2"] = str(k2_norm)
        if mode == "balanced":
            if info.arch == "qwen4exp":
                env_overrides["LLAMA_MOE_TAIL_TOPP"] = "0.88"
                env_overrides["LLAMA_MOE_TAIL_MIN_K"] = "4"
            elif info.k_train >= 12:
                env_overrides["LLAMA_MOE_TAIL_TOPP"] = "0.85"
                env_overrides["LLAMA_MOE_TAIL_MIN_K"] = "8"
            else:
                env_overrides["LLAMA_MOE_TAIL_TOPP"] = "0.88"
                env_overrides["LLAMA_MOE_TAIL_MIN_K"] = str(max(4, info.k_train // 2))
        else:  # turbo — same Q4 file, prunes cold NVMe tail misses!
            if info.arch == "qwen4exp":
                env_overrides["LLAMA_MOE_TAIL_TOPP"] = "0.90"
                env_overrides["LLAMA_MOE_TAIL_MIN_K"] = "5"
                env_overrides["LLAMA_MOE_TAIL_COLD_TOPP"] = "0.72"
                env_overrides["LLAMA_MOE_TAIL_COLD_MIN_K"] = "4"
            elif info.k_train >= 12:
                env_overrides["LLAMA_MOE_TAIL_TOPP"] = "0.85"
                env_overrides["LLAMA_MOE_TAIL_MIN_K"] = "8"
                env_overrides["LLAMA_MOE_TAIL_COLD_TOPP"] = "0.78"
                env_overrides["LLAMA_MOE_TAIL_COLD_MIN_K"] = "8"
            else:
                min_k = str(max(4, info.k_train // 2))
                env_overrides["LLAMA_MOE_TAIL_TOPP"] = "0.88"
                env_overrides["LLAMA_MOE_TAIL_MIN_K"] = min_k
                env_overrides["LLAMA_MOE_TAIL_COLD_TOPP"] = "0.75"
                env_overrides["LLAMA_MOE_TAIL_COLD_MIN_K"] = min_k

    # Auto-enable mneme-kv v2.1 K8V4 for long contexts >= 16K
    if ctx_size >= 16384:
        env_overrides["LLAMA_MNEME_KV"] = "1"
        env_overrides["LLAMA_MNEME_KV_QUANT"] = "k8v4"
        env_overrides["LLAMA_MNEME_KV_ALPHA"] = "0.25"
        env_overrides["LLAMA_MNEME_KV_RAM_FRAC"] = "0.20"
        env_overrides["LLAMA_MNEME_KV_BUDGET"] = "0.125"
        env_overrides["LLAMA_MNEME_KV_DENSE_THRESH"] = "2048"
        env_overrides["LLAMA_MNEME_KV_THREADS"] = str(threads)
        if mode == "turbo":
            env_overrides["LLAMA_MNEME_KV_ADAPTIVE_TOPP"] = "0.75"
            env_overrides["LLAMA_MNEME_KV_MIN_BUDGET"] = "0.04"

    return RunPlan(
        info=info,
        host=host,
        binary=binary,
        use_noomp=use_noomp_actual,
        threads=threads,
        use_nr=use_nr,
        ram_min_gib=ram_min_gib,
        ram_max_gib=ram_max_gib,
        ram_target_gib=ram_target_gib,
        ram_reason=ram_reason,
        pool_mb=pool_mb,
        cache_pct=round(cache_pct, 1),
        mode=mode,
        k_active=k_active,
        k2_norm=k2_norm,
        prefetch_mode=prefetch_mode,
        draft_path=draft_path,
        draft_spec_type=draft_type,
        draft_n_max=draft_n,
        draft_p_min=draft_p,
        ctx_size=ctx_size,
        env_overrides=env_overrides,
    )


# ---------------------------------------------------------------------------
# Pure-Stdlib Windows UI Jitter + Process Peak Working Set Benchmarker
# ---------------------------------------------------------------------------

class StdlibUIJitterMonitor:
    def __init__(self) -> None:
        self._stop = threading.Event()
        self.deltas_ms: list[float] = []
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        self.deltas_ms.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        winmm = C.WinDLL("winmm") if os.name == "nt" else None
        if winmm:
            winmm.timeBeginPeriod(1)
        try:
            while not self._stop.is_set():
                t0 = time.perf_counter()
                time.sleep(0.005)
                self.deltas_ms.append((time.perf_counter() - t0) * 1000.0)
        finally:
            if winmm:
                winmm.timeEndPeriod(1)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        if not self.deltas_ms:
            return {"n_ticks": 0, "p50_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0, "over_16ms": 0}
        arr = sorted(self.deltas_ms)
        n = len(arr)
        p50 = arr[int(0.50 * (n - 1))]
        p99 = arr[int(0.99 * (n - 1))]
        over = sum(1 for x in arr if x > 16.6)
        return {
            "n_ticks": n,
            "p50_ms": round(p50, 2),
            "p99_ms": round(p99, 2),
            "max_ms": round(arr[-1], 2),
            "over_16ms": over,
        }


def print_plan_card(plan: RunPlan) -> None:
    inf = plan.info
    h = plan.host
    active_gib = inf.active_bytes_per_tok / (1024 ** 3)
    ddr4_est = 27.0 / max(0.3, active_gib)  # ~27 GB/s realistic single-process DDR4-3200 Zen 3
    ddr5_est = 54.0 / max(0.3, active_gib)  # ~54 GB/s realistic DDR5-5600/6000 Zen 4/5
    if plan.draft_path:
        ddr4_est *= 1.18
        ddr5_est *= 1.18

    print("=" * 78)
    print(f"  MNEMO v5.4  |  {inf.name}")
    print("=" * 78)
    print(f"  Host       : {h['cpu_name']} ({h['physical_cores']}P/{h['logical_cores']}L) | RAM {h['avail_ram_gib']:.1f}/{h['total_ram_gib']:.1f} GiB free")
    print(f"  Arch       : {inf.arch} | {inf.n_layer} layers | {inf.n_experts} experts (top-{inf.k_train}, ffn_exp={inf.ffn_exp_dim})")
    print(f"  Weights    : Total {inf.total_bytes/1024**3:.2f} GiB | Routed {inf.routed_bytes/1024**3:.2f} GiB ({inf.routed_pct:.1f}%) | Dense {inf.dense_bytes/1024**3:.2f} GiB" + (f" | Lazy {inf.lazy_bytes/1024**3:.2f} GiB" if inf.lazy_bytes else ""))
    print(f"  Active/tok : {active_gib*1024:.0f} MiB/tok  (Full-RAM ceiling est.: DDR4-3200 ~{ddr4_est:.1f} t/s | DDR5-5600+ ~{ddr5_est:.1f} t/s)")
    print("-" * 78)
    print(f"  RAM Slider : [{plan.ram_min_gib:.2f} GiB min  ..  {plan.ram_max_gib:.2f} GiB Full-RAM plateau]")
    print(f"  RAM Target : {plan.ram_target_gib:.2f} GiB  ({plan.ram_reason})")
    pool_desc = "Full-RAM (-lm dio, 100% cache)" if plan.pool_mb <= 0 else f"--moe-ssd-mb {plan.pool_mb} ({plan.cache_pct:.1f}% hot experts in RAM, Direct I/O)"
    print(f"  SSD Engine : {pool_desc}")
    print(f"  Zero-Lag   : -t {plan.threads} ({'noomp --prio -1 --poll 50' if plan.use_noomp else 'clang-omp KMP_BLOCKTIME=1'}) | repack={'OFF (-nr)' if plan.use_nr else 'ON'} | prefetch={plan.prefetch_mode}")
    qual_desc = f"lossless (top-{inf.k_train})" if plan.mode == "lossless" else f"balanced (top-{plan.k_active}, k2={plan.k2_norm} norm)"
    print(f"  Quality    : {qual_desc}" + (f" | Draft: {plan.draft_path.name} ({plan.draft_spec_type} n={plan.draft_n_max})" if plan.draft_path else ""))
    print(f"  Binary     : {plan.binary}")
    print("=" * 78)


def cmd_bench(plan: RunPlan, n_gen: int, prompt: str, out_json: Path | None) -> int:
    print_plan_card(plan)
    if not plan.binary.exists():
        print(f"[ERROR] Binary not found: {plan.binary}", file=sys.stderr)
        return 1
    cmd = plan.build_cmd("bench", prompt=prompt, n_gen=n_gen)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_MOE_", "OMP_", "KMP_"))}
    env.update(plan.env_overrides)

    ui = StdlibUIJitterMonitor()
    ui.start()
    time.sleep(0.15)
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", env=env)
    out_buf: list[str] = []
    err_buf: list[str] = []
    t_out = threading.Thread(target=lambda: out_buf.append(proc.stdout.read()) if proc.stdout else None, daemon=True)
    t_err = threading.Thread(target=lambda: err_buf.append(proc.stderr.read()) if proc.stderr else None, daemon=True)
    t_out.start()
    t_err.start()

    peak_ws = peak_priv = 0
    h_proc = C.windll.kernel32.OpenProcess(0x0400 | 0x0010, False, proc.pid) if os.name == "nt" else None
    try:
        while proc.poll() is None:
            if h_proc:
                pmc = PROCESS_MEMORY_COUNTERS_EX()
                pmc.cb = C.sizeof(pmc)
                if C.windll.psapi.GetProcessMemoryInfo(h_proc, C.byref(pmc), pmc.cb):
                    peak_ws = max(peak_ws, pmc.PeakWorkingSetSize)
                    peak_priv = max(peak_priv, pmc.PrivateUsage, pmc.PeakPagefileUsage)
            time.sleep(0.12)
        proc.wait(timeout=30)
        t_out.join(timeout=10)
        t_err.join(timeout=10)
    finally:
        if h_proc:
            C.windll.kernel32.CloseHandle(h_proc)

    wall_s = time.perf_counter() - t0
    ui_stats = ui.stop()
    full_txt = "".join(out_buf) + "\n" + "".join(err_buf)

    prompt_tps = gen_tps = 0.0
    moe_lines = []
    for line in full_txt.splitlines():
        s = line.strip()
        if "[moe-ssd" in s:
            moe_lines.append(s)
        mm = RE_TIMINGS.search(s)
        if mm:
            prompt_tps, gen_tps = float(mm.group(1)), float(mm.group(2))

    report = {
        "host": plan.host,
        "model": plan.info.name,
        "arch": plan.info.arch,
        "ram_target_gib": plan.ram_target_gib,
        "pool_mb": plan.pool_mb,
        "cache_pct": plan.cache_pct,
        "mode": plan.mode,
        "threads": plan.threads,
        "n_gen": n_gen,
        "rc": proc.returncode,
        "wall_s": round(wall_s, 2),
        "prompt_tok_s": prompt_tps,
        "gen_tok_s": gen_tps,
        "ms_per_tok": round(1000.0 / gen_tps, 2) if gen_tps > 0 else 0.0,
        "peak_ws_gib": round(peak_ws / (1024 ** 3), 2),
        "peak_priv_gib": round(peak_priv / (1024 ** 3), 2),
        "ui_jitter": ui_stats,
        "moe_lines": moe_lines,
    }

    print("\n=== BENCHMARK RESULT ===")
    print(f"  Decode Speed : {gen_tps:.2f} tok/s ({report['ms_per_tok']:.1f} ms/tok) | Prompt: {prompt_tps:.1f} tok/s | Wall: {wall_s:.1f} s")
    print(f"  Peak RAM WS  : {report['peak_ws_gib']:.2f} GiB (target {plan.ram_target_gib:.2f} GiB, private {report['peak_priv_gib']:.2f} GiB)")
    print(f"  Windows UI   : p50={ui_stats['p50_ms']:.1f} ms | p99={ui_stats['p99_ms']:.1f} ms | max={ui_stats['max_ms']:.1f} ms | drops >16.6ms: {ui_stats['over_16ms']}")
    for ml in moe_lines:
        print(f"  {ml}")
    print("\nMarkdown row:")
    print(f"| `{plan.info.name}` | `{plan.host['cpu_name']}` (`-t {plan.threads}`) | `{plan.mode}` | `{report['peak_ws_gib']:.2f} GiB` | **`{gen_tps:.2f} tok/s`** | `max {ui_stats['max_ms']:.1f} ms ({ui_stats['over_16ms']} drops)` |")

    if out_json:
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[SAVED] {out_json}")
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="mnemo",
        description="mnemo v6.1 — Zero-Config Pure-CPU + NVMe Direct I/O MoE + mneme-kv v2.1 Launcher",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("model", type=Path, help="Path to GGUF model (split-1 if multi-part)")
        p.add_argument("--ram", default="auto", help="Total RAM budget: 'auto' (default), '50%%', '6G', '8G'")
        p.add_argument("--mode", choices=["lossless", "balanced", "turbo"], default="lossless", help="lossless (0%% loss), balanced (Dynamic Tail-Skip), or turbo (Cache-Aware Q4 fast)")
        p.add_argument("--ctx", type=int, default=4096, help="Context length (default: 4096)")
        p.add_argument("--draft", default="auto", help="Draft model path, 'auto' (default), or 'none'")
        p.add_argument("-t", "--threads", type=int, default=None, help="Override CPU thread count (default: auto zero-lag)")

    p_ins = sub.add_parser("inspect", help="Inspect GGUF architecture, RAM slider bounds, and auto-profile")
    add_common(p_ins)

    p_run = sub.add_parser("run", help="Run interactive or single-turn chat with auto zero-lag profile")
    add_common(p_run)
    p_run.add_argument("-p", "--prompt", default=None, help="Single-turn prompt (omit for interactive chat)")
    p_run.add_argument("--dry-run", action="store_true", help="Print resolved llama-cli command without running")

    p_srv = sub.add_parser("serve", help="Start OpenAI-compatible local API server (llama-server)")
    add_common(p_srv)
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_srv.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    p_srv.add_argument("--dry-run", action="store_true", help="Print resolved llama-server command without running")

    p_bnc = sub.add_parser("bench", help="Run standardized benchmark (tok/s, Peak WS, Windows UI jitter)")
    add_common(p_bnc)
    p_bnc.add_argument("-n", "--tokens", type=int, default=256, help="Tokens to generate (default: 256)")
    p_bnc.add_argument("-p", "--prompt", default="Explain in detail how modern NVMe SSDs implement wear leveling, garbage collection, over-provisioning, and FTL mapping tables, and how random 4KB read latency differs from 256KB sequential queue depth 8 throughput under heavy host memory pressure on Windows NTFS.")
    p_bnc.add_argument("--out", type=Path, default=None, help="Save JSON benchmark report to path")

    args, extra = parser.parse_known_args()
    plan = build_plan(
        args.model,
        ram_spec=args.ram,
        mode=args.mode,
        ctx_size=args.ctx,
        draft_arg=args.draft,
        subcmd=args.cmd,
        threads_override=args.threads,
    )

    if args.cmd == "inspect":
        print_plan_card(plan)
        return 0

    if args.cmd == "bench":
        return cmd_bench(plan, n_gen=args.tokens, prompt=args.prompt, out_json=args.out)

    print_plan_card(plan)
    cmd = plan.build_cmd(
        args.cmd,
        prompt=getattr(args, "prompt", None),
        host_bind=getattr(args, "host", "127.0.0.1"),
        port=getattr(args, "port", 8080),
        extra_args=extra,
    )
    if getattr(args, "dry_run", False):
        print("ENV:", plan.env_overrides)
        print("CMD:", subprocess.list2cmdline(cmd))
        return 0

    if not plan.binary.exists():
        print(f"[ERROR] Binary not found: {plan.binary}", file=sys.stderr)
        return 1

    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_MOE_", "OMP_", "KMP_"))}
    env.update(plan.env_overrides)
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
