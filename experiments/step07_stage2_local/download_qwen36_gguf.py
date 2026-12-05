"""Download unsloth/Qwen3.6-35B-A3B-GGUF -> Qwen3.6-35B-A3B-UD-Q4_K_M.gguf strictly to D: (zero writes on C:)."""
from __future__ import annotations

import os
from pathlib import Path
import time
import urllib.request

DST_DIR = Path(r"D:\Research\moe-ssd-cpu\models")
DST_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = DST_DIR / ".hf_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(CACHE_DIR)
os.environ["HF_HUB_CACHE"] = str(CACHE_DIR)
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

REPO = "unsloth/Qwen3.6-35B-A3B-GGUF"
FILENAME = "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
DST_FILE = DST_DIR / FILENAME
URL = f"https://huggingface.co/{REPO}/resolve/main/{FILENAME}"


def download_resumable():
    t0 = time.time()
    try:
        from huggingface_hub import hf_hub_download
        print(f"[dl] Using huggingface_hub -> {DST_DIR}", flush=True)
        p = hf_hub_download(
            repo_id=REPO,
            filename=FILENAME,
            local_dir=str(DST_DIR),
            cache_dir=str(CACHE_DIR),
        )
        sz = Path(p).stat().st_size
        print(f"[DONE] {p} ({sz/1e9:.2f} GB) in {time.time()-t0:.1f}s", flush=True)
        return
    except ImportError:
        pass

    # Fallback: clean resumable streamed HTTP download directly to D:
    part = DST_FILE.with_suffix(".gguf.part")
    existing = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(URL, headers={"User-Agent": "moe-ssd-cpu/1.0"})
    if existing > 0:
        req.add_header("Range", f"bytes={existing}-")
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length", "0")) + existing
        print(f"[dl] Streaming {URL} -> {DST_FILE} (resume={existing/1e9:.2f}/{total/1e9:.2f} GB)", flush=True)
        mode = "ab" if existing > 0 and resp.status == 206 else "wb"
        got = existing if mode == "ab" else 0
        last_log = time.time()
        with open(part, mode) as f:
            while True:
                chunk = resp.read(4 * 1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                now = time.time()
                if now - last_log >= 15.0:
                    mb_s = (got - existing) / 1e6 / max(1e-3, now - t0)
                    pct = 100.0 * got / max(1, total)
                    eta = (total - got) / 1e6 / max(0.1, mb_s)
                    print(f"  {got/1e9:.2f}/{total/1e9:.2f} GB ({pct:.1f}%) | {mb_s:.1f} MB/s | ETA {eta:.0f}s", flush=True)
                    last_log = now
    part.rename(DST_FILE)
    print(f"[DONE] {DST_FILE} ({DST_FILE.stat().st_size/1e9:.2f} GB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    if DST_FILE.exists() and DST_FILE.stat().st_size > 20e9:
        print(f"[SKIP] Already exists: {DST_FILE} ({DST_FILE.stat().st_size/1e9:.2f} GB)")
    else:
        download_resumable()
