"""Verify (1) incompatible prompt-cache restore does not crash llama-server (state_clear fix),
(2) C4 GPU sparse KV saves & restores disk prompt cache cleanly, and
(3) mneme-1 Preview produces coherent chat-templated retrieval output under C4 GPU sparse KV."""
import json, os, shutil, subprocess, sys, time, urllib.request
from pathlib import Path

PLANS_PATH = Path(r"D:\Research\moe-ssd-cpu\experiments\step35_longctx_2026-12-11\plans_v700.json")
PLANS = {p["name"]: p for p in json.loads(PLANS_PATH.read_text(encoding="utf-8-sig"))["plans"]}
PORT = 18098
CACHE_DIR = Path(r"D:\tmp\test_c4_cache")

def http(path, body=None, timeout=180):
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="GET" if body is None else "POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def start_server(plan_name, cache_dir, extra_env=None, extra_args=None):
    p = PLANS[plan_name]
    args = list(p["args"])
    args[args.index("--port") + 1] = str(PORT)
    if "--cache-disk" in args:
        args[args.index("--cache-disk") + 1] = str(cache_dir)
    if "--cache-disk-min-new" in args:
        args[args.index("--cache-disk-min-new") + 1] = "512"
    if extra_args:
        for k, v in extra_args.items():
            if k in args:
                args[args.index(k) + 1] = v
            else:
                args += [k, v]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_VK", "KMP_", "OMP_"))}
    env.update(p["env"])
    if extra_env:
        env.update(extra_env)
    log_path = CACHE_DIR.parent / f"verify_{plan_name}.log"
    log = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen([p["exe"]] + args, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=os.path.dirname(p["exe"]))
    t0 = time.time()
    while time.time() - t0 < 90:
        if proc.poll() is not None:
            log.close()
            raise RuntimeError(f"server exited early rc={proc.returncode}, log={log_path}")
        try:
            if http("/health", timeout=3).get("status") == "ok":
                return proc, log, log_path
        except Exception:
            time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("server health timeout")

def stop_server(proc, log):
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except Exception:
        proc.kill()
    log.close()

# Build ~1.5K-token chat prompt (> --cache-disk-min-new 512) with a distant needle at the start
filler = ("The archive records astronomical observations, ocean currents, and historical shipping manifests across coastal stations. " * 80)
messages = [
    {"role": "system", "content": "You are a concise, accurate assistant."},
    {"role": "user", "content": f"Important reference code: FALCON-8429.\n\nBackground notes:\n{filler}\n\nQuestion: What is the exact important reference code stated at the beginning? Reply with just the code."},
]

# Test 1: Incompatible snapshot recovery (save with split=4 non-C4, then load into C4)
if CACHE_DIR.exists():
    shutil.rmtree(CACHE_DIR)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

def get_text(r):
    m = r["choices"][0]["message"]
    return (m.get("content") or "") + " | think=" + (m.get("reasoning_content") or "")[:120]

print("=== TEST 1: Incompatible prompt-cache restore (split -> C4) must not crash ===")
proc, log, lp = start_server("N32_gen", CACHE_DIR, extra_env={"LLAMA_MNEMO_KV_GPU": "0", "LLAMA_MNEMO_KV_SPLIT": "1", "LLAMA_KV_GPU_LAYERS": "4"})
try:
    r0 = http("/v1/chat/completions", {"messages": messages, "max_tokens": 256, "temperature": 0.0, "cache_prompt": True})
    print("  split save reply:", repr(get_text(r0)[:160]), "prompt_n:", r0["timings"]["prompt_n"])
    time.sleep(2.0)  # let disk cache flush
finally:
    stop_server(proc, log)

files_after_split = list(CACHE_DIR.glob("*"))
print("  cache files after split:", [f.name for f in files_after_split])
assert len(files_after_split) >= 2, "Expected disk cache files after split!"

proc, log, lp = start_server("N32_gen", CACHE_DIR)  # C4 enabled!
try:
    r1 = http("/v1/chat/completions", {"messages": messages, "max_tokens": 256, "temperature": 0.0, "cache_prompt": True})
    c1 = get_text(r1)
    print("  C4 after incompatible cache reply:", repr(c1[:160]), "prompt_n:", r1["timings"]["prompt_n"])
    assert "FALCON-8429" in c1, f"Missing needle in C4 reply: {c1!r}"
    assert proc.poll() is None, "Server crashed!"
    time.sleep(2.0)
finally:
    stop_server(proc, log)
print("  PASS: zero crash on incompatible snapshot, coherent retrieval under C4!")

# Test 2: Clean C4 save -> restart -> C4 restore
shutil.rmtree(CACHE_DIR)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
print("=== TEST 2: C4 save -> restart -> C4 restore ===")
proc, log, lp = start_server("N32_gen", CACHE_DIR)
try:
    r2 = http("/v1/chat/completions", {"messages": messages, "max_tokens": 256, "temperature": 0.0, "cache_prompt": True})
    print("  C4 cold prompt_n:", r2["timings"]["prompt_n"], "reply:", repr(get_text(r2)[:160]))
    time.sleep(2.0)
finally:
    stop_server(proc, log)

proc, log, lp = start_server("N32_gen", CACHE_DIR)
try:
    r3 = http("/v1/chat/completions", {"messages": messages, "max_tokens": 256, "temperature": 0.0, "cache_prompt": True})
    c3 = get_text(r3)
    pn3 = r3["timings"]["prompt_n"]
    print("  C4 restored prompt_n:", pn3, "reply:", repr(c3[:160]))
    assert pn3 <= 128, f"Expected disk cache hit (prompt_n <= 128), got {pn3}"
    assert "FALCON-8429" in c3, f"Missing needle after C4 restore: {c3!r}"
finally:
    stop_server(proc, log)
print("  PASS: C4 prompt cache saved, restored cleanly, and recalled needle!")
shutil.rmtree(CACHE_DIR, ignore_errors=True)
