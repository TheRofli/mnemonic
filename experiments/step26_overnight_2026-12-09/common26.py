"""Shared helpers for step26 (server lifecycle, http, corpus)."""
import json, os, subprocess, time, urllib.request, sys
from pathlib import Path
ROOT = Path(r"D:\Research\moe-ssd-cpu")
OUT = ROOT / "experiments" / "step26_overnight_2026-12-09"
BIN = ROOT / "third_party" / "llama.cpp"
SRV = {"noomp": BIN / "build-mnemo-noomp" / "bin" / "llama-server.exe",
       "clang": BIN / "build-mnemo-clang" / "bin" / "llama-server.exe",
       "step26": BIN / "build-step26" / "bin" / "llama-server.exe"}
MODEL_MC = Path(r"D:\mnemonic-models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf")
SLOTS = Path(r"D:\mnemonic-models\_step26_slots"); SLOTS.mkdir(parents=True, exist_ok=True)

def post(port, path, payload, timeout=3600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def get(port, path, timeout=30):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
        return json.loads(r.read().decode())

class Server:
    def __init__(self, args, port, env_extra=None, build="noomp", log=None, model=MODEL_MC):
        self.port = port
        env = os.environ.copy(); env["CUDA_VISIBLE_DEVICES"] = ""
        for k in list(env):
            if k.startswith("LLAMA_MNEME_KV") or k.startswith("LLAMA_MOE_"): del env[k]
        env.update(env_extra or {})
        cmd = [str(SRV[build]), "-m", str(model), "-ngl", "0", "-np", "1", "--no-webui",
               "--host", "127.0.0.1", "--port", str(port)] + list(args)
        self.cmd = cmd
        self.logf = open(log or (OUT / f"_srv_{port}.log"), "w", encoding="utf-8", errors="replace")
        self.t0 = time.perf_counter()
        self.p = subprocess.Popen(cmd, env=env, stdout=self.logf, stderr=subprocess.STDOUT)
        self.ready_s = self.wait()
    def wait(self, timeout=300):
        while time.perf_counter() - self.t0 < timeout:
            if self.p.poll() is not None: raise RuntimeError(f"server exited rc={self.p.returncode}: {self.cmd}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200: return round(time.perf_counter() - self.t0, 2)
            except Exception: time.sleep(0.25)
        raise TimeoutError("health timeout")
    def close(self):
        self.p.terminate()
        try: self.p.wait(timeout=15)
        except Exception: self.p.kill()
        self.logf.close()
    def __enter__(self): return self
    def __exit__(self, *a): self.close()

def corpus_text():
    sys.path.insert(0, str(ROOT / "experiments" / "step24_v41_scientific_audit"))
    import bench_deep_kld_audit as B
    return B.build_non_repetitive_corpus()

def append_jsonl(path, obj):
    with open(path, "a", encoding="utf-8") as f: f.write(json.dumps(obj, ensure_ascii=False) + "\n")
