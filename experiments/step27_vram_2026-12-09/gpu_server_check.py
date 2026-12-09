"""step27 phase-1: the GPU paths inside llama-server, as the app will launch it (clang + OpenMP + Vulkan build).
Each scenario: start server, VRAM at idle, request (~2K-token prompt, 48 new tokens, temp 0, no prompt cache), and for the
gate scenario POST /mnemo/gpu off -> VRAM -> request on CPU -> on -> VRAM -> request. Output: gpu_server_check.jsonl."""
import json, os, subprocess, sys, threading, time, urllib.request
from pathlib import Path
from gpu_bench import MODELS
from gpu_extra import MKV_BAL
SERVER = r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-clang-vulkan\bin\llama-server.exe"
OUT = Path(__file__).parent; JL = OUT / "gpu_server_check.jsonl"
PORT = 18093
BASE_ENV = {"KMP_BLOCKTIME": "1", "LLAMA_MOE_KQ256": "1"}
APP_ARGS = ["-t", "4", "-tb", "8", "-c", "8192", "-b", "2048", "--prio", "-1", "-np", "1", "--no-webui",
            "--host", "127.0.0.1", "--port", str(PORT), "--spec-type", "ngram-mod"]
def text(seed):
    words = ("the engine streams expert weights through a small slice of video memory while the processor keeps the "
             "attention cache in system memory and the router picks sixteen experts for every token of the prompt").split()
    out, i = [], seed
    while len(out) < 1500:
        out.append(words[i % len(words)]); i = (i * 7 + 3) % 9973
        if i % 17 == 0: out.append(str(i))
    return "Summarise the following notes in one sentence.\n" + " ".join(out) + "\nSummary:"
def http(path, body=None, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())
def vram_now(pid):
    q = f"(Get-Counter '\\GPU Process Memory(pid_{pid}*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | Measure-Object CookedValue -Sum | ForEach-Object Sum"
    r = subprocess.run(["powershell", "-NoProfile", "-Command", q], capture_output=True, text=True)
    try: return round(float(r.stdout.strip() or 0) / 2**20, 1)
    except ValueError: return None
def request(seed):
    t0 = time.time()
    j = http("/completion", {"prompt": text(seed), "n_predict": 48, "temperature": 0, "cache_prompt": False, "seed": 1})
    tm = j.get("timings", {})
    return {"prompt_n": tm.get("prompt_n"), "prompt_tps": round(tm.get("prompt_per_second", 0), 1),
            "gen_tps": round(tm.get("predicted_per_second", 0), 2), "wall_s": round(time.time() - t0, 1), "text": j.get("content", "")[:90]}
def copy_request():
    src = " ".join(f"item_{i:03d} = value_{(i * 37) % 101:03d};" for i in range(120))
    t0 = time.time()
    j = http("/completion", {"prompt": "Copy the following text exactly.\n" + src + "\nCopy:\n" + src[:60], "n_predict": 160,
                             "temperature": 0, "cache_prompt": False})
    tm = j.get("timings", {})
    return {"gen_tps": round(tm.get("predicted_per_second", 0), 2), "draft_n": tm.get("draft_n"), "draft_accepted": tm.get("draft_n_accepted"),
            "wall_s": round(time.time() - t0, 1), "text": j.get("content", "")[:90]}
def scenario(name, model, extra, env, gate_test=False, copy_test=False):
    e = dict(os.environ); e.update(BASE_ENV); e.update(env)
    log = open(OUT / f"_server_{name}.log", "w", encoding="utf-8")
    p = subprocess.Popen([SERVER, "-m", MODELS[model]] + APP_ARGS + extra, stdout=log, stderr=subprocess.STDOUT, env=e)
    res = {"name": name, "model": model, "args": " ".join(extra), "env_keys": sorted(env)}
    try:
        t0 = time.time()
        while True:
            try:
                if http("/health", timeout=5).get("status") == "ok": break
            except Exception: pass
            if p.poll() is not None: raise RuntimeError(f"server exited rc={p.returncode}")
            if time.time() - t0 > 400: raise RuntimeError("server not ready")
            time.sleep(1)
        res["load_s"] = round(time.time() - t0, 1); time.sleep(2)
        res["vram_idle"] = vram_now(p.pid)
        res["req1"] = request(11); res["vram_after_req1"] = vram_now(p.pid)
        if gate_test:
            res["gate_off"] = http("/mnemo/gpu", {"enabled": False}); time.sleep(2); res["vram_gate_off"] = vram_now(p.pid)
            res["req2_gate_off"] = request(11); res["vram_after_req2"] = vram_now(p.pid)
            res["gate_on"] = http("/mnemo/gpu", {"enabled": True}); time.sleep(2); res["vram_gate_on"] = vram_now(p.pid)
            res["req3"] = request(11); res["gate_state"] = http("/mnemo/gpu", {})
        if copy_test:
            res["copy"] = copy_request()
        res["rc"] = 0
    except Exception as ex:
        res["rc"] = 1; res["error"] = repr(ex)
    finally:
        p.terminate()
        try: p.wait(30)
        except Exception: p.kill()
        log.close()
    with open(JL, "a", encoding="utf-8") as f: f.write(json.dumps(res, ensure_ascii=False) + "\n")
    print(json.dumps(res, ensure_ascii=False), flush=True)
if __name__ == "__main__":
    NEW = {"LLAMA_N_OUTPUTS_MAX": "80"}
    sel = sys.argv[1].split(",") if len(sys.argv) > 1 else ["S0", "S1", "S2", "S3", "S4"]
    if "S0" in sel: scenario("S0_cpu_mkv", "MiniCPM5", ["--device", "none", "-ngl", "0", "-ub", "512"], MKV_BAL)
    if "S1" in sel: scenario("S1_stream_mkv_ub512_gate", "MiniCPM5", ["-ngl", "0", "-ub", "512"], {**MKV_BAL, **NEW}, gate_test=True)
    if "S2" in sel: scenario("S2_ssd_cpu", "MiniCPM5", ["--device", "none", "-ngl", "0", "-ub", "512", "--moe-ssd-mb", "3000"], MKV_BAL)
    if "S3" in sel: scenario("S3_ssd_stream", "MiniCPM5", ["-ngl", "0", "-ub", "512", "--moe-ssd-mb", "3000"], {**MKV_BAL, **NEW})
    if "S4" in sel: scenario("S4_dense_gpu", "MiniCPM5", ["-ngl", "99", "-ot", "exps=CPU", "-fa", "on", "-ub", "512"], NEW, gate_test=True)
    # CPU path with the output cap: smaller CPU compute buffer; ngram-mod drafts (up to 64) must still verify (copy task)
    if "S5" in sel: scenario("S5_cpu_mkv_outcap_copy", "MiniCPM5", ["--device", "none", "-ngl", "0", "-ub", "512"], {**MKV_BAL, **NEW}, copy_test=True)
    if "S6" in sel: scenario("S6_qwen4_cpu_outcap_copy", "Qwen4", ["--device", "none", "-ngl", "0", "-ub", "2048", "-fa", "on"], NEW, copy_test=True)
    print("DONE", flush=True)
