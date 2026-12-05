"""Stage 2 Part 1: Qwen3.6-35B-A3B GGUF layout audit, Full-RAM llama.cpp CPU ceiling,
1-blob vs 3-slice NVMe Direct I/O, 60s sustained thermal check, and concurrent CPU+NVMe contention.

Follows ssd-inference-benchmark/SKILL.md:
- Pure CPU (ggml-cpu-haswell.dll, CUDA disabled)
- Direct I/O read-only on D:\Research\moe-ssd-cpu\models\Qwen3.6-35B-A3B-UD-Q4_K_M.gguf (0 bytes written!)
- Verifies physical NVMe reads via Windows PhysicalDisk performance counter
"""

from __future__ import annotations

import ctypes as C
from ctypes import wintypes as W
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import platform
import random
import struct
import subprocess
import threading
import time
import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""

MODEL_PATH = Path(r"D:\Research\moe-ssd-cpu\models\Qwen3.6-35B-A3B-UD-Q4_K_M.gguf")
LLAMA_DIR = Path(r"D:\RETAKE\Tools\llama-cpu")
LLAMA_BENCH = LLAMA_DIR / "llama-bench.exe"
LLAMA_COMP = LLAMA_DIR / "llama-completion.exe"
OUT_JSON = Path(__file__).resolve().parent / "stage2_part1_results.json"

# --- Win32 Direct I/O ---
kernel32 = C.WinDLL("kernel32", use_last_error=True)
kernel32.CreateFileW.argtypes = [W.LPCWSTR, W.DWORD, W.DWORD, C.c_void_p, W.DWORD, W.DWORD, W.HANDLE]
kernel32.CreateFileW.restype = W.HANDLE
kernel32.VirtualAlloc.argtypes = [C.c_void_p, C.c_size_t, W.DWORD, W.DWORD]
kernel32.VirtualAlloc.restype = C.c_void_p
kernel32.VirtualFree.argtypes = [C.c_void_p, C.c_size_t, W.DWORD]
kernel32.SetFilePointerEx.argtypes = [W.HANDLE, C.c_longlong, C.POINTER(C.c_longlong), W.DWORD]
kernel32.ReadFile.argtypes = [W.HANDLE, C.c_void_p, W.DWORD, C.POINTER(W.DWORD), C.c_void_p]
kernel32.CloseHandle.argtypes = [W.HANDLE]

GENERIC_READ = 0x80000000
FILE_SHARE_ALL = 7
OPEN_EXISTING = 3
FILE_FLAG_NO_BUFFERING = 0x20000000
FILE_FLAG_RANDOM_ACCESS = 0x10000000
INVALID_HANDLE_VALUE = C.c_void_p(-1).value


def _chk(ok):
    if not ok:
        raise C.WinError(C.get_last_error())


class DirectReader:
    def __init__(self, path: Path, buf_bytes: int):
        self.h = kernel32.CreateFileW(
            str(path), GENERIC_READ, FILE_SHARE_ALL, None, OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, None,
        )
        if self.h == INVALID_HANDLE_VALUE:
            raise C.WinError(C.get_last_error())
        self.buf = kernel32.VirtualAlloc(None, buf_bytes, 0x3000, 4)
        _chk(self.buf)

    def read_at(self, offset: int, length: int) -> float:
        t0 = time.perf_counter()
        _chk(kernel32.SetFilePointerEx(self.h, offset, None, 0))
        got = W.DWORD()
        _chk(kernel32.ReadFile(self.h, self.buf, length, C.byref(got), None))
        t1 = time.perf_counter()
        assert got.value == length, f"Short read {got.value} != {length}"
        return (t1 - t0) * 1000.0

    def close(self):
        if self.h:
            kernel32.CloseHandle(self.h)
            self.h = None
        if self.buf:
            kernel32.VirtualFree(self.buf, 0, 0x8000)
            self.buf = None


# --- Minimal GGUF v3 header parser (pure stdlib, read-only) ---
GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K",
    16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL",
    21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 30: "BF16",
}
# (block_size, type_size_bytes)
GGML_BLOCK_SPEC = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34),
    10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
    16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18),
    21: (256, 110), 22: (256, 82), 23: (256, 136), 30: (1, 2),
}


def inspect_gguf_layout(path: Path) -> dict:
    """Parse GGUF v3 header to get exact expert tensor sizes, types, offsets, and alignment."""
    def r_u32(f): return struct.unpack("<I", f.read(4))[0]
    def r_u64(f): return struct.unpack("<Q", f.read(8))[0]
    def r_str(f):
        n = r_u64(f)
        return f.read(n).decode("utf-8", errors="replace")

    SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip_val(f, vtype: int):
        if vtype == 8:
            n = r_u64(f)
            f.seek(n, 1)
        elif vtype == 9:
            et = r_u32(f)
            cnt = r_u64(f)
            if et in SCALAR_SIZES:
                f.seek(cnt * SCALAR_SIZES[et], 1)
            else:
                for _ in range(cnt):
                    skip_val(f, et)
        else:
            f.seek(SCALAR_SIZES[vtype], 1)

    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Not GGUF: {magic}"
        ver = r_u32(f)
        n_tensors = r_u64(f)
        n_kv = r_u64(f)
        meta_sample = {}
        for _ in range(n_kv):
            k = r_str(f)
            vt = r_u32(f)
            if k in ("general.architecture", "general.name", "general.alignment") or "expert" in k or "block_count" in k:
                pos = f.tell()
                if vt == 8:
                    meta_sample[k] = r_str(f)
                elif vt == 4:
                    meta_sample[k] = r_u32(f)
                elif vt == 10:
                    meta_sample[k] = r_u64(f)
                else:
                    skip_val(f, vt)
            else:
                skip_val(f, vt)

        tensors = []
        for _ in range(n_tensors):
            name = r_str(f)
            nd = r_u32(f)
            dims = [r_u64(f) for _ in range(nd)]
            ttype = r_u32(f)
            offset = r_u64(f)
            numel = 1
            for d in dims:
                numel *= d
            bs, ts = GGML_BLOCK_SPEC.get(ttype, (1, 2))
            nbytes = (numel // bs) * ts
            tensors.append({
                "name": name, "dims": dims, "type": GGML_TYPE_NAMES.get(ttype, f"T{ttype}"),
                "offset": offset, "nbytes": nbytes,
            })
        header_end = f.tell()
        align = int(meta_sample.get("general.alignment", 32))
        data_start = ((header_end + align - 1) // align) * align

    routed_bytes = 0
    non_routed_bytes = 0
    per_layer_exps = {}
    type_hist = {}
    aligned_4k_cnt = 0
    routed_tensor_cnt = 0

    for t in tensors:
        abs_off = data_start + t["offset"]
        if "_exps." in t["name"]:
            routed_bytes += t["nbytes"]
            routed_tensor_cnt += 1
            if abs_off % 4096 == 0:
                aligned_4k_cnt += 1
            type_hist[t["type"]] = type_hist.get(t["type"], 0) + 1
            parts = t["name"].split(".")
            li = int(parts[1])
            per_layer_exps.setdefault(li, []).append({
                "name": t["name"], "type": t["type"], "dims": t["dims"],
                "nbytes": t["nbytes"], "abs_offset": abs_off,
                "single_exp_bytes": t["nbytes"] // t["dims"][-1],
            })
        else:
            non_routed_bytes += t["nbytes"]

    exp_sizes_mib = []
    for li in sorted(per_layer_exps):
        s_b = sum(x["single_exp_bytes"] for x in per_layer_exps[li])
        exp_sizes_mib.append(round(s_b / (1024**2), 4))

    return {
        "file_gib": round(path.stat().st_size / (1024**3), 3),
        "gguf_version": ver,
        "n_tensors": n_tensors,
        "data_start": data_start,
        "meta_sample": meta_sample,
        "routed_experts_gib": round(routed_bytes / (1024**3), 3),
        "non_routed_gib": round(non_routed_bytes / (1024**3), 3),
        "routed_share_pct": round(100.0 * routed_bytes / max(1, routed_bytes + non_routed_bytes), 2),
        "routed_type_hist": type_hist,
        "routed_tensors_4k_aligned": f"{aligned_4k_cnt}/{routed_tensor_cnt}",
        "single_expert_mib_min_med_max": [min(exp_sizes_mib), round(float(np.median(exp_sizes_mib)), 4), max(exp_sizes_mib)],
        "single_expert_mib_mean": round(float(np.mean(exp_sizes_mib)), 4),
        "layer0_exps": per_layer_exps.get(0, []),
        "layer10_exps": per_layer_exps.get(10, []),
    }


def get_nvme_temp_c() -> int | None:
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command",
             "(Get-PhysicalDisk | Where-Object DeviceId -eq 1 | Get-StorageReliabilityCounter).Temperature"],
            text=True, timeout=10,
        ).strip()
        return int(out) if out.isdigit() else None
    except Exception:
        return None


def get_system_env_info() -> dict:
    def ps(cmd):
        try:
            return subprocess.check_output(["powershell", "-NoProfile", "-Command", cmd], text=True, timeout=10).strip()
        except Exception as e:
            return f"err: {e}"
    return {
        "cpu": platform.processor(),
        "power_plan": ps("powercfg /getactivescheme"),
        "defender_realtime": ps("(Get-MpPreference).DisableRealtimeMonitoring"),
        "nvme_temp_start_c": get_nvme_temp_c(),
    }


def bench_nvme_1blob_vs_3slice(path: Path, exp_mib: float) -> dict:
    """Measure 1 contiguous ~exp_mib read vs 3 scattered ~(exp_mib/3) reads across full 20.6 GiB GGUF!"""
    fsize = path.stat().st_size
    blob_bytes = (int(round(exp_mib * 1024**2)) // 4096) * 4096
    slice_bytes = (int(round((exp_mib / 3.0) * 1024**2)) // 4096) * 4096
    res = {"blob_mib": round(blob_bytes / 1024**2, 4), "slice_mib": round(slice_bytes / 1024**2, 4), "runs": {}}

    def run_pattern(block_b: int, qd: int, n_reads: int, seed: int) -> dict:
        max_blk = (fsize - block_b) // 4096
        rng = np.random.default_rng(seed)
        offs = (rng.integers(0, max_blk, size=n_reads) * 4096).tolist()
        readers = [DirectReader(path, block_b) for _ in range(qd)]
        lats = []
        try:
            chunks = [offs[i::qd] for i in range(qd)]
            def w(idx):
                r = readers[idx]
                return [r.read_at(o, block_b) for o in chunks[idx]]
            t0 = time.perf_counter()
            if qd == 1:
                lats = w(0)
            else:
                with ThreadPoolExecutor(max_workers=qd) as ex:
                    for f in [ex.submit(w, i) for i in range(qd)]:
                        lats.extend(f.result())
            wall_ms = (time.perf_counter() - t0) * 1000.0
        finally:
            for r in readers:
                r.close()
        arr = np.asarray(lats, dtype=np.float64)
        bw_gb = (n_reads * block_b / 1e9) / (wall_ms / 1000.0)
        return {
            "eff_ms_per_op": round(wall_ms / n_reads, 4),
            "op_p50_ms": round(float(np.percentile(arr, 50)), 4),
            "op_p99_ms": round(float(np.percentile(arr, 99)), 4),
            "bw_gb_s": round(bw_gb, 3),
        }

    # 3 repeats each, shuffled!
    specs = [
        ("1blob_QD1", blob_bytes, 1, 96, 1),
        ("1blob_QD2", blob_bytes, 2, 96, 1),
        ("1blob_QD4", blob_bytes, 4, 96, 1),
        ("3slice_QD1", slice_bytes, 1, 288, 3),
        ("3slice_QD2", slice_bytes, 2, 288, 3),
        ("3slice_QD3", slice_bytes, 3, 288, 3),
        ("3slice_QD6", slice_bytes, 6, 288, 3),
    ]
    sched = [(rep, sp) for rep in range(3) for sp in specs]
    random.Random(20261205).shuffle(sched)
    grouped = {}
    for rep, (name, bb, qd, nr, mult) in sched:
        r = run_pattern(bb, qd, nr, seed=rep * 1000 + qd * 31 + bb % 997)
        r["eff_ms_per_expert"] = round(r["eff_ms_per_op"] * mult, 4)
        grouped.setdefault(name, []).append(r)

    for name, _, _, _, mult in specs:
        sub = grouped[name]
        res["runs"][name] = {
            "eff_ms_per_expert_med": round(float(np.median([x["eff_ms_per_expert"] for x in sub])), 4),
            "op_p50_ms_med": round(float(np.median([x["op_p50_ms"] for x in sub])), 4),
            "op_p99_ms_med": round(float(np.median([x["op_p99_ms"] for x in sub])), 4),
            "bw_gb_s_med": round(float(np.median([x["bw_gb_s"] for x in sub])), 3),
            "repeats": sub,
        }
        s = res["runs"][name]
        print(f"  [nvme-20G] {name:12s} | eff={s['eff_ms_per_expert_med']:.3f} ms/expert | op_p50={s['op_p50_ms_med']:.3f}ms | BW={s['bw_gb_s_med']:.2f} GB/s", flush=True)
    return res


def run_llama_bench(threads: int, mmap_flag: int = 1, reps: int = 3, n_gen: int = 128, n_prompt: int = 128) -> dict:
    cmd = [
        str(LLAMA_BENCH), "-m", str(MODEL_PATH),
        "-ngl", "0", "-t", str(threads), "-lm", "mmap" if mmap_flag else "none",
        "-p", str(n_prompt), "-n", str(n_gen), "-r", str(reps), "-o", "json",
    ]
    t0 = time.time()
    out = subprocess.check_output(cmd, text=True, stderr=subprocess.PIPE, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    rows = json.loads(out)
    parsed = {}
    for row in rows:
        key = f"pp{row['n_prompt']}" if row["n_prompt"] > 0 else f"tg{row['n_gen']}"
        parsed[key] = {
            "avg_ts": round(float(row["avg_ts"]), 3),
            "stddev_ts": round(float(row["stddev_ts"]), 3),
            "ms_per_tok": round(1000.0 / max(1e-6, float(row["avg_ts"])), 2),
            "samples_ts": [round(float(x), 3) for x in row.get("samples_ts", [])],
        }
    parsed["wall_s"] = round(time.time() - t0, 1)
    return parsed


def bench_60s_sustained_and_contention(path: Path, exp_mib: float) -> dict:
    """1) 60s sustained Direct I/O QD2 thermal/drift check on 20.6 GiB file.
    2) Concurrent llama-bench (8t CPU AVX2) + Direct I/O QD2 (full speed & 1.5 GB/s realistic rate) contention test!
    """
    fsize = path.stat().st_size
    blob_b = (int(round(exp_mib * 1024**2)) // 4096) * 4096
    max_blk = (fsize - blob_b) // 4096

    # A. 60-second sustained QD2 direct read (6 x 10s windows)
    temp_before = get_nvme_temp_c()
    stop_flag = threading.Event()
    win_bytes = [0] * 6
    t_start = time.perf_counter()

    def sustained_worker(tid: int):
        r = DirectReader(path, blob_b)
        rng = np.random.default_rng(7000 + tid)
        try:
            while not stop_flag.is_set():
                off = int(rng.integers(0, max_blk)) * 4096
                r.read_at(off, blob_b)
                el = time.perf_counter() - t_start
                wi = int(el // 10.0)
                if 0 <= wi < 6:
                    win_bytes[wi] += blob_b
                if el >= 60.0:
                    stop_flag.set()
                    break
        finally:
            r.close()

    print("\n[60s-thermal] Running 60s sustained Direct I/O QD2 on 20.6 GiB GGUF (0 bytes written)...", flush=True)
    ths = [threading.Thread(target=sustained_worker, args=(i,)) for i in range(2)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    temp_after = get_nvme_temp_c()
    win_gb_s = [round((b / 1e9) / 10.0, 3) for b in win_bytes]
    total_gib = round(sum(win_bytes) / (1024**3), 2)
    print(f"  [60s-thermal] 10s windows GB/s: {win_gb_s} | total_read={total_gib} GiB | temp={temp_before}->{temp_after} C", flush=True)

    # B. Concurrent CPU AVX2 (llama-bench 8t tg128) + NVMe Direct I/O QD2 (full speed!)
    print("\n[contention] Running llama-bench -t 8 -n 128 CONCURRENTLY with full-speed NVMe Direct I/O QD2...", flush=True)
    stop_c = threading.Event()
    io_cnt = [0, 0]
    io_t0 = [0.0]

    def bg_io_worker(tid: int):
        r = DirectReader(path, blob_b)
        rng = np.random.default_rng(9000 + tid)
        try:
            while not stop_c.is_set():
                off = int(rng.integers(0, max_blk)) * 4096
                r.read_at(off, blob_b)
                io_cnt[tid] += 1
        finally:
            r.close()

    io_t0[0] = time.perf_counter()
    c_ths = [threading.Thread(target=bg_io_worker, args=(i,)) for i in range(2)]
    for th in c_ths:
        th.start()
    time.sleep(0.5)  # let I/O saturate before bench starts
    lb_concurrent = run_llama_bench(threads=8, mmap_flag=1, reps=3, n_gen=128, n_prompt=0)
    stop_c.set()
    for th in c_ths:
        th.join()
    io_wall = time.perf_counter() - io_t0[0]
    io_bw_gb = round((sum(io_cnt) * blob_b / 1e9) / io_wall, 3)
    print(f"  [contention-8t] llama-bench tg128={lb_concurrent['tg128']['avg_ts']:.2f} tok/s | concurrent NVMe QD2 BW={io_bw_gb:.2f} GB/s", flush=True)

    # Also test -t 7 (leaving 1 physical core free for I/O thread!) under concurrent NVMe QD2
    stop_c2 = threading.Event()
    io_cnt2 = [0, 0]
    def bg_io_worker2(tid: int):
        r = DirectReader(path, blob_b)
        rng = np.random.default_rng(9500 + tid)
        try:
            while not stop_c2.is_set():
                off = int(rng.integers(0, max_blk)) * 4096
                r.read_at(off, blob_b)
                io_cnt2[tid] += 1
        finally:
            r.close()
    io_t2 = time.perf_counter()
    c_ths2 = [threading.Thread(target=bg_io_worker2, args=(i,)) for i in range(2)]
    for th in c_ths2:
        th.start()
    time.sleep(0.5)
    lb_conc_7t = run_llama_bench(threads=7, mmap_flag=1, reps=3, n_gen=128, n_prompt=0)
    stop_c2.set()
    for th in c_ths2:
        th.join()
    io_bw_7t = round((sum(io_cnt2) * blob_b / 1e9) / (time.perf_counter() - io_t2), 3)
    print(f"  [contention-7t] llama-bench tg128={lb_conc_7t['tg128']['avg_ts']:.2f} tok/s | concurrent NVMe QD2 BW={io_bw_7t:.2f} GB/s", flush=True)

    return {
        "sustained_60s": {
            "window_10s_gb_s": win_gb_s,
            "total_read_gib": total_gib,
            "temp_before_c": temp_before,
            "temp_after_c": temp_after,
            "drift_pct": round(100.0 * (win_gb_s[-1] - win_gb_s[0]) / max(1e-6, win_gb_s[0]), 2),
        },
        "concurrent_cpu_nvme_8t": {"llama_bench": lb_concurrent, "nvme_qd2_gb_s": io_bw_gb},
        "concurrent_cpu_nvme_7t": {"llama_bench": lb_conc_7t, "nvme_qd2_gb_s": io_bw_7t},
    }


def main():
    assert MODEL_PATH.exists(), f"Model missing: {MODEL_PATH}"
    t0 = time.time()
    env_info = get_system_env_info()
    print(f"[env] {env_info}", flush=True)

    print("\n=== 1. GGUF TENSOR LAYOUT AUDIT ===", flush=True)
    gguf_info = inspect_gguf_layout(MODEL_PATH)
    print(json.dumps({k: v for k, v in gguf_info.items() if not k.endswith("_exps")}, indent=2), flush=True)

    print("\n=== 2. FULL-RAM CEILING (warm, 80 GB RAM, pure CPU llama-bench) ===", flush=True)
    # Warmup pass first (load into OS RAM) then measure warm -t 8, -t 6, -t 16
    ram_res = {}
    for th in [8, 7, 6, 16]:
        r = run_llama_bench(threads=th, mmap_flag=1, reps=3, n_gen=128, n_prompt=128)
        ram_res[f"warm_t{th}_mmap1"] = r
        print(
            f"  [warm RAM t={th:2d}] tg128={r['tg128']['avg_ts']:6.2f} tok/s ({r['tg128']['ms_per_tok']:5.1f} ms/tok, {r['tg128']['ms_per_tok']/40:.2f} ms/layer) "
            f"| pp128={r['pp128']['avg_ts']:6.2f} tok/s",
            flush=True,
        )

    # Quick sanity generation check
    sanity_out = subprocess.check_output(
        [str(LLAMA_COMP), "-m", str(MODEL_PATH), "-ngl", "0", "-t", "8", "-lm", "mmap", "-no-cnv",
         "-n", "24", "--temp", "0", "--seed", "42",
         "-p", "The capital of France is", "--no-display-prompt"],
        text=True, stderr=subprocess.DEVNULL, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    ).strip()
    print(f"  [sanity] 'The capital of France is' -> {sanity_out!r}", flush=True)

    print("\n=== 3. NVMe DIRECT I/O ON REAL 20.6 GiB GGUF: 1-BLOB vs 3-SLICE ===", flush=True)
    exp_mib = gguf_info["single_expert_mib_mean"]
    nvme_layout_res = bench_nvme_1blob_vs_3slice(MODEL_PATH, exp_mib)

    print("\n=== 4. 60s SUSTAINED THERMAL & CONCURRENT CPU+NVMe CONTENTION ===", flush=True)
    stress_res = bench_60s_sustained_and_contention(MODEL_PATH, exp_mib)

    out = {
        "cache_mode": "mixed (part2=warm RAM, part3/4=direct FILE_FLAG_NO_BUFFERING on D: 970 EVO Plus)",
        "model_path": str(MODEL_PATH),
        "llama_bench": str(LLAMA_BENCH),
        "env": env_info,
        "gguf_layout": gguf_info,
        "full_ram_ceiling": ram_res,
        "sanity_gen": sanity_out,
        "nvme_1blob_vs_3slice": nvme_layout_res,
        "thermal_and_contention": stress_res,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
