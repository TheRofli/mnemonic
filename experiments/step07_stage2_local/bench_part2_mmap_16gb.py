"""Stage 2 Part 2: Safe, Honest '16 GB Windows PC' llama.cpp --mmap Baseline on 80 GB Host.

Follows ssd-inference-benchmark/SKILL.md:
- ZERO private commit charge & ZERO SSD writes: maps existing large read-only files on D:
  (strictly excluding Qwen3.6 GGUF!) via MapViewOfFile(FILE_MAP_READ) and pins our process
  Working Set with SetProcessWorkingSetSizeEx(QUOTA_LIMITS_HARDWS_MIN_ENABLE) using
  SeIncreaseWorkingSetPrivilege.
  -> Keeps avail_commit_gib ~25 GiB untouched (ZERO risk to user's open apps or 5 GB pagefile.sys!).
  -> Naturally evicts old Standby List copies of the 20.61 GiB Qwen3.6 GGUF before cold runs!
- Verifies our balloon WorkingSetSize BEFORE & AFTER every run via GetProcessMemoryInfo.
- Samples Windows Performance Counters (\PhysicalDisk(1 D: E:)\Disk Read Bytes/sec,
  \PhysicalDisk(1 D: E:)\Disk Reads/sec, \Memory\Available MBytes,
  \Memory\Standby Cache Normal Priority Bytes, \Memory\Pages Input/sec) via typeperf every 1s
  to PROVE real physical NVMe reads vs OS RAM cache hits!
- Also measures Full-RAM Peak Private Bytes of --repack 1 vs --repack 0 (safe, zero OOM risk)
  to show why default --repack 1 cannot fit in 16 GB RAM and why -lm mmap -nr (--repack 0)
  is the fair, honest 16 GB Windows baseline.
"""

from __future__ import annotations

import ctypes as C
from ctypes import wintypes as W
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""

MODEL_PATH = Path(r"D:\Research\moe-ssd-cpu\models\Qwen3.6-35B-A3B-UD-Q4_K_M.gguf")
LLAMA_BENCH = Path(r"D:\RETAKE\Tools\llama-cpu\llama-bench.exe")
LLAMA_COMP = Path(r"D:\RETAKE\Tools\llama-cpu\llama-completion.exe")
OUT_JSON = Path(__file__).resolve().parent / "stage2_part2_mmap16gb.json"

# Existing read-only files on D: (strictly NOT Qwen3.6!) totaling ~45.8 GiB
BALLOON_FILES = [
    Path(r"D:\Research\mneme\research\effective-params-2026-11-03\runs\CORE+B2B-blr0.03-s20261103\ckpt-bank.pt"),
    Path(r"D:\AI\bonsai\models\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"),
    Path(r"D:\Research\mneme\research\effective-params-2026-11-03\runs\CORE+B512M-blr0.03-s20261103\ckpt-bank.pt"),
    Path(r"D:\Research\MemBit\tmp\memblocks-verification-2026-09-05\ssd-growth\evidence-8841823.sqlite"),
    Path(r"D:\Research\mneme\models\LFM3-1.7B\model.safetensors"),
    Path(r"D:\Research\mneme\models\LFM3-1.7B-Base\model.safetensors"),
]


class MEMORYSTATUSEX(C.Structure):
    _fields_ = [
        ("dwLength", W.DWORD),
        ("dwMemoryLoad", W.DWORD),
        ("ullTotalPhys", C.c_uint64),
        ("ullAvailPhys", C.c_uint64),
        ("ullTotalPageFile", C.c_uint64),
        ("ullAvailPageFile", C.c_uint64),
        ("ullTotalVirtual", C.c_uint64),
        ("ullAvailVirtual", C.c_uint64),
        ("ullAvailExtendedVirtual", C.c_uint64),
    ]


class PROCESS_MEMORY_COUNTERS_EX(C.Structure):
    _fields_ = [
        ("cb", W.DWORD),
        ("PageFaultCount", W.DWORD),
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


class LUID(C.Structure):
    _fields_ = [("LowPart", W.DWORD), ("HighPart", W.LONG)]


class LUID_AND_ATTRIBUTES(C.Structure):
    _fields_ = [("Luid", LUID), ("Attributes", W.DWORD)]


class TOKEN_PRIVILEGES(C.Structure):
    _fields_ = [("PrivilegeCount", W.DWORD), ("Privileges", LUID_AND_ATTRIBUTES * 1)]


kernel32 = C.WinDLL("kernel32", use_last_error=True)
advapi32 = C.WinDLL("advapi32", use_last_error=True)
psapi = C.WinDLL("psapi", use_last_error=True)

kernel32.GetCurrentProcess.restype = W.HANDLE
kernel32.GlobalMemoryStatusEx.argtypes = [C.POINTER(MEMORYSTATUSEX)]
kernel32.GlobalMemoryStatusEx.restype = W.BOOL
kernel32.SetProcessWorkingSetSizeEx.argtypes = [W.HANDLE, C.c_size_t, C.c_size_t, W.DWORD]
kernel32.SetProcessWorkingSetSizeEx.restype = W.BOOL
kernel32.CreateFileW.argtypes = [W.LPCWSTR, W.DWORD, W.DWORD, C.c_void_p, W.DWORD, W.DWORD, W.HANDLE]
kernel32.CreateFileW.restype = W.HANDLE
kernel32.CreateFileMappingW.argtypes = [W.HANDLE, C.c_void_p, W.DWORD, W.DWORD, W.DWORD, W.LPCWSTR]
kernel32.CreateFileMappingW.restype = W.HANDLE
kernel32.MapViewOfFile.argtypes = [W.HANDLE, W.DWORD, W.DWORD, W.DWORD, C.c_size_t]
kernel32.MapViewOfFile.restype = C.c_void_p
kernel32.UnmapViewOfFile.argtypes = [C.c_void_p]
kernel32.UnmapViewOfFile.restype = W.BOOL
kernel32.CloseHandle.argtypes = [W.HANDLE]
kernel32.OpenProcess.argtypes = [W.DWORD, W.BOOL, W.DWORD]
kernel32.OpenProcess.restype = W.HANDLE

advapi32.OpenProcessToken.argtypes = [W.HANDLE, W.DWORD, C.POINTER(W.HANDLE)]
advapi32.OpenProcessToken.restype = W.BOOL
advapi32.LookupPrivilegeValueW.argtypes = [W.LPCWSTR, W.LPCWSTR, C.POINTER(LUID)]
advapi32.LookupPrivilegeValueW.restype = W.BOOL
advapi32.AdjustTokenPrivileges.argtypes = [W.HANDLE, W.BOOL, C.POINTER(TOKEN_PRIVILEGES), W.DWORD, C.c_void_p, C.c_void_p]
advapi32.AdjustTokenPrivileges.restype = W.BOOL

psapi.GetProcessMemoryInfo.argtypes = [W.HANDLE, C.POINTER(PROCESS_MEMORY_COUNTERS_EX), W.DWORD]
psapi.GetProcessMemoryInfo.restype = W.BOOL


def get_mem_status() -> dict:
    st = MEMORYSTATUSEX()
    st.dwLength = C.sizeof(st)
    assert kernel32.GlobalMemoryStatusEx(C.byref(st))
    G = 1024**3
    return {
        "total_phys_gib": round(st.ullTotalPhys / G, 2),
        "avail_phys_gib": round(st.ullAvailPhys / G, 2),
        "total_commit_gib": round(st.ullTotalPageFile / G, 2),
        "avail_commit_gib": round(st.ullAvailPageFile / G, 2),
        "mem_load_pct": int(st.dwMemoryLoad),
    }


def get_self_ws_gib() -> float:
    pmc = PROCESS_MEMORY_COUNTERS_EX()
    pmc.cb = C.sizeof(pmc)
    assert psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), C.byref(pmc), pmc.cb)
    return round(pmc.WorkingSetSize / (1024**3), 2)


def enable_privilege(name: str) -> bool:
    hProc = kernel32.GetCurrentProcess()
    hTok = W.HANDLE()
    if not advapi32.OpenProcessToken(hProc, 0x0028, C.byref(hTok)):
        return False
    try:
        luid = LUID()
        if not advapi32.LookupPrivilegeValueW(None, name, C.byref(luid)):
            return False
        tp = TOKEN_PRIVILEGES(1, (LUID_AND_ATTRIBUTES(luid, 2),))
        ok = advapi32.AdjustTokenPrivileges(hTok, False, C.byref(tp), 0, None, None)
        return bool(ok) and C.get_last_error() == 0
    finally:
        kernel32.CloseHandle(hTok)


class ZeroCommitRAMLimiter:
    """Pins existing read-only files in our process Working Set with HARDWS_MIN.
    Zero private commit charge, zero SSD writes, 100% kernel-enforced physical RAM cap!
    """

    def __init__(self):
        self.handles: list[tuple[W.HANDLE, W.HANDLE]] = []
        self.views: list[tuple[int, int]] = []  # (ptr, size_bytes)
        self.total_mapped_bytes = 0
        self.priv_ok = enable_privilege("SeIncreaseWorkingSetPrivilege")

    def acquire(self, target_avail_phys_gib: float, flush_dip_avail_gib: float = 3.5) -> dict:
        before = get_mem_status()
        print(f"[limiter] Before: {before} (SeIncreaseWorkingSetPrivilege={self.priv_ok})", flush=True)
        need_hold_gib = max(0.0, before["avail_phys_gib"] - target_avail_phys_gib)
        need_flush_gib = max(need_hold_gib, before["avail_phys_gib"] - flush_dip_avail_gib)

        # First set a large HARDWS_MIN covering target hold (+0.5 GiB headroom for Python)
        min_ws = int((need_hold_gib + 0.5) * 1024**3)
        max_ws = int((need_flush_gib + 2.5) * 1024**3)
        ok_ws = kernel32.SetProcessWorkingSetSizeEx(
            kernel32.GetCurrentProcess(), min_ws, max_ws, 0x1 | 0x8  # HARDWS_MIN_ENABLE | HARDWS_MAX_DISABLE
        )
        ws_err = C.get_last_error()
        print(f"[limiter] SetProcessWorkingSetSizeEx(min={min_ws/1024**3:.1f}G, max={max_ws/1024**3:.1f}G) ok={ok_ws} err={ws_err}", flush=True)

        slice_bytes = 256 * 1024 * 1024  # 256 MiB (multiple of 64 KiB granularity)
        checksum = 0
        for fp in BALLOON_FILES:
            if not fp.exists():
                continue
            fsize = fp.stat().st_size
            hFile = kernel32.CreateFileW(str(fp), 0x80000000, 7, None, 3, 0x08000000, None)  # SEQUENTIAL_SCAN
            if hFile == C.c_void_p(-1).value:
                continue
            hMap = kernel32.CreateFileMappingW(hFile, None, 0x02, 0, 0, None)  # PAGE_READONLY
            if not hMap:
                kernel32.CloseHandle(hFile)
                continue
            self.handles.append((hFile, hMap))

            off = 0
            while off < fsize:
                st = get_mem_status()
                if st["avail_phys_gib"] <= flush_dip_avail_gib + 0.25:
                    break
                sz = min(slice_bytes, fsize - off)
                # Align sz down to 4K if needed (last slice can be exact)
                ptr = kernel32.MapViewOfFile(hMap, 0x04, (off >> 32) & 0xFFFFFFFF, off & 0xFFFFFFFF, sz)
                if not ptr:
                    break
                # Touch every 4 KiB page via C-speed NumPy stride view!
                arr = np.ctypeslib.as_array((C.c_ubyte * sz).from_address(ptr))
                checksum += int(arr[::4096].sum())
                self.views.append((ptr, sz))
                self.total_mapped_bytes += sz
                off += sz
                if len(self.views) % 24 == 0:
                    cur = get_mem_status()
                    print(
                        f"  [limiter] mapped={self.total_mapped_bytes/1024**3:.2f} GiB | self_ws={get_self_ws_gib():.2f} GiB "
                        f"| avail_phys={cur['avail_phys_gib']:.2f} GiB | avail_commit={cur['avail_commit_gib']:.2f} GiB",
                        flush=True,
                    )
            if get_mem_status()["avail_phys_gib"] <= flush_dip_avail_gib + 0.25:
                break

        at_dip = get_mem_status()
        print(f"[limiter] Standby-flush dip reached: avail_phys={at_dip['avail_phys_gib']} GiB, self_ws={get_self_ws_gib()} GiB (chk={checksum & 0xFFFF})", flush=True)

        # Now release excess tail views until avail_phys_gib >= target_avail_phys_gib - 0.15
        while self.views and get_mem_status()["avail_phys_gib"] < target_avail_phys_gib - 0.15:
            ptr, sz = self.views.pop()
            kernel32.UnmapViewOfFile(ptr)
            self.total_mapped_bytes -= sz

        # Tighten HARDWS_MIN to exact current working set so Windows refuses to trim our limiter!
        cur_ws_bytes = int((get_self_ws_gib() + 0.1) * 1024**3)
        ok_ws2 = kernel32.SetProcessWorkingSetSizeEx(
            kernel32.GetCurrentProcess(), cur_ws_bytes, cur_ws_bytes + 2 * 1024**3, 0x1 | 0x8
        )
        after = get_mem_status()
        ws_after = get_self_ws_gib()
        print(f"[limiter] Settled (HARDWS_MIN ok={ok_ws2}): mapped={self.total_mapped_bytes/1024**3:.2f} GiB, self_ws={ws_after:.2f} GiB, mem={after}", flush=True)
        return {
            "before": before,
            "at_standby_flush_dip": at_dip,
            "after": after,
            "mapped_gib": round(self.total_mapped_bytes / 1024**3, 2),
            "self_ws_before_runs_gib": ws_after,
            "hardws_min_ok": bool(ok_ws2),
        }

    def release(self):
        # Relax HARDWS_MIN back to normal first
        kernel32.SetProcessWorkingSetSizeEx(
            kernel32.GetCurrentProcess(), 64 * 1024**2, 512 * 1024**2, 0x2 | 0x8  # HARDWS_MIN_DISABLE
        )
        for ptr, _ in self.views:
            kernel32.UnmapViewOfFile(ptr)
        self.views.clear()
        for hFile, hMap in self.handles:
            kernel32.CloseHandle(hMap)
            kernel32.CloseHandle(hFile)
        self.handles.clear()
        self.total_mapped_bytes = 0


class DiskAndMemMonitor:
    """Samples exact Windows Performance Counters for PhysicalDisk(1 D: E:) and Memory via typeperf."""

    def __init__(self):
        self.samples: list[dict] = []
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    def start(self):
        self.samples = []
        cmd = [
            "typeperf", "-si", "1",
            r"\PhysicalDisk(1 D: E:)\Disk Read Bytes/sec",
            r"\PhysicalDisk(1 D: E:)\Disk Reads/sec",
            r"\Memory\Available MBytes",
            r"\Memory\Standby Cache Normal Priority Bytes",
            r"\Memory\Pages Input/sec",
        ]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

        def reader():
            assert self._proc and self._proc.stdout
            for line in self._proc.stdout:
                line = line.strip()
                if not line.startswith('"') or "PDH-CSV" in line:
                    continue
                parts = [p.strip('"') for p in line.split(",")]
                if len(parts) >= 6:
                    try:
                        self.samples.append({
                            "ts": parts[0],
                            "read_bytes_s": float(parts[1]),
                            "read_iops": float(parts[2]),
                            "avail_mib": float(parts[3]),
                            "standby_mib": float(parts[4]) / (1024**2),
                            "pages_in_s": float(parts[5]),
                        })
                    except ValueError:
                        pass

        self._thread = threading.Thread(target=reader, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
        if self._thread:
            self._thread.join(timeout=3)
        if not self.samples:
            return {"n_samples": 0, "total_read_gib": 0.0, "peak_read_gb_s": 0.0, "mean_read_gb_s": 0.0}
        rb = [s["read_bytes_s"] for s in self.samples]
        iops = [s["read_iops"] for s in self.samples]
        av = [s["avail_mib"] for s in self.samples]
        sb = [s["standby_mib"] for s in self.samples]
        pi = [s["pages_in_s"] for s in self.samples]
        return {
            "n_samples": len(self.samples),
            "total_read_gib": round(sum(rb) / (1024**3), 3),
            "peak_read_gb_s": round(max(rb) / 1e9, 3),
            "mean_read_gb_s": round(float(np.mean(rb)) / 1e9, 3),
            "mean_iops": round(float(np.mean(iops)), 1),
            "min_avail_gib": round(min(av) / 1024.0, 2),
            "max_avail_gib": round(max(av) / 1024.0, 2),
            "mean_standby_gib": round(float(np.mean(sb)) / 1024.0, 2),
            "max_standby_gib": round(max(sb) / 1024.0, 2),
            "mean_pages_in_s": round(float(np.mean(pi)), 1),
        }


def measure_process_peak_ram(cmd: list[str], timeout_s: int = 120) -> dict:
    """Spawn cmd and sample PeakWorkingSetSize & PeakPrivateUsage every 0.1s while running."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    h = kernel32.OpenProcess(0x0400 | 0x0010, False, proc.pid)  # QUERY_INFORMATION | VM_READ
    peak_ws = 0
    peak_priv = 0
    t0 = time.perf_counter()
    try:
        while proc.poll() is None:
            if h:
                pmc = PROCESS_MEMORY_COUNTERS_EX()
                pmc.cb = C.sizeof(pmc)
                if psapi.GetProcessMemoryInfo(h, C.byref(pmc), pmc.cb):
                    peak_ws = max(peak_ws, pmc.PeakWorkingSetSize)
                    peak_priv = max(peak_priv, pmc.PrivateUsage, pmc.PeakPagefileUsage)
            if time.perf_counter() - t0 > timeout_s:
                proc.kill()
                break
            time.sleep(0.1)
        out, err = proc.communicate(timeout=10)
    finally:
        if h:
            kernel32.CloseHandle(h)
    return {
        "rc": proc.returncode,
        "wall_s": round(time.perf_counter() - t0, 2),
        "peak_ws_gib": round(peak_ws / 1024**3, 2),
        "peak_private_commit_gib": round(peak_priv / 1024**3, 2),
        "stderr_perf": [l.strip() for l in err.splitlines() if "common_perf_print" in l],
    }


def run_single_completion_timed(n_gen: int = 64, threads: int = 8, no_repack: bool = True) -> dict:
    prompt = (
        "Explain carefully how a computer operating system manages virtual memory, page faults, "
        "and NVMe SSD caches when running a large sparse Mixture-of-Experts neural network on a 16 GB PC. "
        "Cover TLB misses, standby lists, queue depth, and prefetching in detail:\n\n"
    )
    cmd = [
        str(LLAMA_COMP), "-m", str(MODEL_PATH),
        "-ngl", "0", "-t", str(threads), "-lm", "mmap", "-no-cnv", "-c", "4096",
        "-n", str(n_gen), "--temp", "0", "--seed", "42",
        "-p", prompt, "--no-display-prompt",
    ]
    if no_repack:
        cmd.append("-nr")
    mon = DiskAndMemMonitor()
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
        elif "eval time" in line and "prompt" not in line:
            timings["eval_line"] = line.strip()
            try:
                inner = line.split("(")[1]
                ms_tok = float(inner.split("ms per token")[0].strip().split()[-1])
                tok_s = float(inner.split(",")[1].split("tokens per second")[0].strip())
                timings["tg_ms_per_tok"] = round(ms_tok, 2)
                timings["tg_tok_s"] = round(tok_s, 3)
            except Exception:
                pass
        elif "total time" in line:
            timings["total_line"] = line.strip()

    mib_per_tok_total = round((disk_stats["total_read_gib"] * 1024.0) / max(1, n_gen), 1)
    return {
        "rc": proc.returncode,
        "wall_s": round(wall_s, 2),
        "n_gen": n_gen,
        "no_repack": no_repack,
        "timings": timings,
        "physical_disk_D": disk_stats,
        "disk_mib_per_gen_tok_incl_load": mib_per_tok_total,
        "gen_preview": proc.stdout.strip()[:120],
    }


def run_llama_bench_monitored(n_gen: int = 64, n_prompt: int = 0, reps: int = 3, threads: int = 8, repack: int = 0) -> dict:
    cmd = [
        str(LLAMA_BENCH), "-m", str(MODEL_PATH),
        "-ngl", "0", "-t", str(threads), "-lm", "mmap", "--repack", str(repack),
        "-p", str(n_prompt), "-n", str(n_gen), "-r", str(reps), "-o", "json",
    ]
    mon = DiskAndMemMonitor()
    mon.start()
    time.sleep(0.3)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900,
                          env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    wall_s = time.perf_counter() - t0
    disk_stats = mon.stop()
    parsed = {}
    if proc.returncode == 0 and proc.stdout.strip():
        for row in json.loads(proc.stdout):
            key = f"pp{row['n_prompt']}" if row["n_prompt"] > 0 else f"tg{row['n_gen']}"
            parsed[key] = {
                "avg_ts": round(float(row["avg_ts"]), 3),
                "stddev_ts": round(float(row["stddev_ts"]), 3),
                "ms_per_tok": round(1000.0 / max(1e-6, float(row["avg_ts"])), 2),
                "samples_ts": [round(float(x), 3) for x in row.get("samples_ts", [])],
            }
    return {
        "rc": proc.returncode,
        "wall_s": round(wall_s, 2),
        "repack": repack,
        "bench": parsed,
        "physical_disk_D": disk_stats,
        "disk_mib_per_gen_tok_3reps": round((disk_stats["total_read_gib"] * 1024.0) / max(1, n_gen * reps), 1),
        "stderr_tail": proc.stderr[-300:] if proc.returncode != 0 else "",
    }


def main():
    assert MODEL_PATH.exists(), f"Missing {MODEL_PATH}"
    results = {"model_path": str(MODEL_PATH), "repack_ram_audit": {}, "regimes": {}}

    # Step 0: Measure Full-RAM Peak Private Commit of --repack 1 vs --repack 0 (safe on 80 GB host!)
    print("=== 0. FULL-RAM PEAK PRIVATE MEMORY AUDIT: --repack 1 (default) vs --repack 0 (-nr) ===", flush=True)
    for label, extra in [("default_repack1", []), ("no_repack0", ["-nr"])]:
        cmd = [
            str(LLAMA_COMP), "-m", str(MODEL_PATH),
            "-ngl", "0", "-t", "8", "-lm", "mmap", "-no-cnv", "-c", "4096",
            "-n", "16", "--temp", "0", "--seed", "42", "-p", "The capital of France is", "--no-display-prompt",
        ] + extra
        r = measure_process_peak_ram(cmd)
        results["repack_ram_audit"][label] = r
        print(f"  [{label:16s}] peak_ws={r['peak_ws_gib']:5.2f} GiB | peak_private_commit={r['peak_private_commit_gib']:5.2f} GiB | wall={r['wall_s']}s", flush=True)

    # Step 1 & 2: Honest 16 GB Windows PC simulation via Zero-Commit HARDWS_MIN limiter!
    for label, target_avail_gib in [
        ("ram_limited_10.5GiB_avail_16GB_PC", 10.5),
        ("ram_limited_8.0GiB_avail_16GB_PC_busy", 8.0),
    ]:
        print(f"\n==================== {label} ====================", flush=True)
        limiter = ZeroCommitRAMLimiter()
        try:
            lim_info = limiter.acquire(target_avail_phys_gib=target_avail_gib, flush_dip_avail_gib=3.5)

            comp_runs = []
            for rep in range(3):
                r = run_single_completion_timed(n_gen=64, threads=8, no_repack=True)
                r["limiter_ws_after_gib"] = get_self_ws_gib()
                comp_runs.append(r)
                tgs = r["timings"].get("tg_tok_s", None)
                ms = r["timings"].get("tg_ms_per_tok", None)
                dgb = r["physical_disk_D"]["total_read_gib"]
                print(
                    f"  [comp -nr rep={rep+1}/3] tg={tgs} tok/s ({ms} ms/tok) | wall={r['wall_s']}s "
                    f"| PhysDisk D: read={dgb:.2f} GiB (peak {r['physical_disk_D']['peak_read_gb_s']:.2f} GB/s, mean {r['physical_disk_D']['mean_read_gb_s']:.2f} GB/s) "
                    f"| min_avail={r['physical_disk_D'].get('min_avail_gib')} GiB | max_standby={r['physical_disk_D'].get('max_standby_gib')} GiB "
                    f"| limiter_ws={r['limiter_ws_after_gib']} GiB",
                    flush=True,
                )

            print(f"  [bench] Running llama-bench -lm mmap --repack 0 -p 0 -n 64 -r 3 under {label}...", flush=True)
            lb = run_llama_bench_monitored(n_gen=64, n_prompt=0, reps=3, threads=8, repack=0)
            lb["limiter_ws_after_gib"] = get_self_ws_gib()
            if "tg64" in lb["bench"]:
                tg = lb["bench"]["tg64"]
                print(
                    f"  [bench tg64 x3] avg={tg['avg_ts']:.2f} tok/s ({tg['ms_per_tok']:.1f} ms/tok), samples={tg['samples_ts']} "
                    f"| PhysDisk D: total={lb['physical_disk_D']['total_read_gib']:.2f} GiB ({lb['disk_mib_per_gen_tok_3reps']} MiB/tok), "
                    f"mean={lb['physical_disk_D']['mean_read_gb_s']:.2f} GB/s | limiter_ws={lb['limiter_ws_after_gib']} GiB",
                    flush=True,
                )

            lim_info["self_ws_after_all_runs_gib"] = get_self_ws_gib()
            results["regimes"][label] = {
                "cache_mode": (
                    f"ram-limited zero-commit HARDWS_MIN (limiter held {lim_info['self_ws_before_runs_gib']}->{lim_info['self_ws_after_all_runs_gib']} GiB "
                    f"-> avail_phys={lim_info['after']['avail_phys_gib']} GiB, Windows mmap --repack 0)"
                ),
                "limiter": lim_info,
                "completion_3reps_n64_nr": comp_runs,
                "llama_bench_tg64_3reps_nr": lb,
            }
        finally:
            limiter.release()
            time.sleep(1.5)
            print(f"[limiter] Released! Restored mem: {get_mem_status()}", flush=True)

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
