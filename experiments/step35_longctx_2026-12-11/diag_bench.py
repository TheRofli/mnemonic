"""v6.9.0 README numbers. Decode and prompt speed of llama-server launched exactly as the v6.9 app plans it (plans_v690.json),
one arm at a time, on a filled context:
  short : the app's default 4K context, four different 2,048-token prompts (cache_prompt off), mean of runs 2-4.
  32K / 128K : the 32K / 128K plan; one prompt fills the context (ctx - 1024 tokens of Wikipedia text), then three more
               chat turns append a new question to the conversation (the server reuses the filled prefix). Decode = mean of
               turns 2-4 (160 tokens each, at the full depth); prompt speed = the fill.
Text: wiki_demo.txt, as token ids from the server's own tokenizer. temp 0, ignore_eos, 160 new tokens.
Kept from the app plan: threads, batch sizes, GPU placement, mnemo-kv settings, Qwen4's built-in MTP drafts, --cache-ram.
Removed: --cache-disk* (so no turn is restored from or written to the user's prompt caches) and MiniCPM5's n-gram drafts
(they only speed up answers that repeat the prompt; earlier README numbers were measured without them).
Recorded per run: VRAM (dedicated, perf counter), peak working set / peak commit of the server, PhysicalDrive1 (D:, the
weights) read bytes from IOCTL_DISK_PERFORMANCE (expert streaming is FILE_FLAG_NO_BUFFERING, i.e. direct, uncached).
Usage: python models_bench.py <arm,arm,...>   arm = <plan base>@<depth>, e.g. M_ssd@short, Q_max@128"""
import ctypes, json, os, subprocess, sys, time, urllib.request
from ctypes import wintypes
from pathlib import Path

OUT = Path(__file__).parent
PLANS = {p["name"]: p for p in json.load(open(OUT.parent / "step34_v690_2026-12-11" / "plans_v690.json", encoding="utf-8-sig"))["plans"]}
if os.environ.get("MB_PLANS"): PLANS.update({p["name"]: p for p in json.load(open(os.environ["MB_PLANS"], encoding="utf-8-sig"))["plans"]})
RESULTS = OUT / os.environ.get("MB_OUT", "models_v690.jsonl")
PORT = 18097
TEXT = Path(r"D:\Research\MemBit\library\artifacts\code\2026\posttraining\opd-mechanism\LlamaFactory\data\wiki_demo.txt"
            ).read_text(encoding="utf-8", errors="replace")
QUESTIONS = [
    "\n\nSummarize the text above in detail for a new reader:\n",
    "\n\nWhat are the three most important facts in the text above? Explain each one:\n",
    "\n\nWrite a short essay that connects several topics of the text above:\n",
    "\n\nList the people and places mentioned above and say what the text says about each:\n",
]
DEPTH = {"short": 4096, "32": 32768, "128": 131072}
N_GEN = 160

# ---- Windows counters (no third-party packages) ----
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.CreateFileW.restype = wintypes.HANDLE
k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                            wintypes.DWORD, wintypes.HANDLE]
k32.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.LPVOID,
                                wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
k32.CloseHandle.argtypes = [wintypes.HANDLE]

class DISK_PERFORMANCE(ctypes.Structure):
    _fields_ = [("BytesRead", ctypes.c_longlong), ("BytesWritten", ctypes.c_longlong), ("ReadTime", ctypes.c_longlong),
                ("WriteTime", ctypes.c_longlong), ("IdleTime", ctypes.c_longlong), ("ReadCount", wintypes.DWORD),
                ("WriteCount", wintypes.DWORD), ("QueueDepth", wintypes.DWORD), ("SplitCount", wintypes.DWORD),
                ("QueryTime", ctypes.c_longlong), ("StorageDeviceNumber", wintypes.DWORD),
                ("StorageManagerName", wintypes.WCHAR * 8)]

def disk_read_bytes(n=1):
    h = k32.CreateFileW(f"\\\\.\\PhysicalDrive{n}", 0, 3, None, 3, 0, None)
    if h in (None, wintypes.HANDLE(-1).value):
        return None
    dp, ret = DISK_PERFORMANCE(), wintypes.DWORD()
    ok = k32.DeviceIoControl(h, 0x70020, None, 0, ctypes.byref(dp), ctypes.sizeof(dp), ctypes.byref(ret), None)
    k32.CloseHandle(h)
    return dp.BytesRead if ok else None

class PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]
k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]

def proc_mem(proc):
    m = PMC(); m.cb = ctypes.sizeof(m)
    if not k32.K32GetProcessMemoryInfo(wintypes.HANDLE(int(proc._handle)), ctypes.byref(m), m.cb):
        return {}
    gib = lambda b: round(b / 2**30, 2)
    return {"peak_ws_gib": gib(m.PeakWorkingSetSize), "ws_gib": gib(m.WorkingSetSize), "peak_commit_gib": gib(m.PeakPagefileUsage)}

def gpu_mem(pid):
    q = (f"$s=(Get-Counter '\\GPU Process Memory(pid_{pid}_*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples;"
         "($s|Measure-Object CookedValue -Sum).Sum")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", q], capture_output=True, text=True)
    try: return round(float(r.stdout.strip() or 0) / 2**20)
    except ValueError: return None

# ---- server ----
def http(path, body=None, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def drop(args, key, n=1):
    if key in args:
        i = args.index(key); del args[i:i + 1 + n]

def launch(plan_name, log_path):
    p = PLANS[plan_name]
    args = list(p["args"])
    if os.environ.get("MB_CACHE") and "--cache-disk" in args:
        # diagnostics only: a scratch prompt cache per plan, so a long fill is computed once and restored after
        args[args.index("--cache-disk") + 1] = os.path.join(os.environ["MB_CACHE"], plan_name)
    else:
        for k in ("--cache-disk", "--cache-disk-gb", "--cache-disk-min-new"):
            drop(args, k)
    removed = []
    if "--spec-type" in args and args[args.index("--spec-type") + 1] == "ngram-mod":
        drop(args, "--spec-type"); removed.append("ngram-mod")
    args[args.index("--port") + 1] = str(PORT)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_VK", "KMP_", "OMP_"))}
    env.update(p["env"])
    for kv in filter(None, os.environ.get("MB_ENV", "").split(";")):   # extra variables for this run, K=V;K=V
        k, v = kv.split("=", 1); env[k] = v
    if os.environ.get("MB_NOSPEC") == "1" and "--spec-type" in args:
        drop(args, "--spec-type"); removed.append("all drafts")
    for kv in filter(None, os.environ.get("MB_ARGS", "").split(";")):   # extra/overridden args, -flag=value;-flag=value
        k, v = kv.split("=", 1)
        if k in args: args[args.index(k) + 1] = v
        else: args += [k, v]
    exe = os.environ.get("MB_EXE") or p["exe"]   # diagnostics: another engine binary for this plan
    log = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen([exe] + args, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=os.path.dirname(exe))
    t0 = time.time()
    while True:
        try:
            if http("/health", timeout=5).get("status") == "ok": break
        except Exception: pass
        if proc.poll() is not None: raise RuntimeError(f"server exited rc={proc.returncode}")
        if time.time() - t0 > 1200: raise RuntimeError("not ready after 20 min")
        time.sleep(1)
    return proc, log, round(time.time() - t0, 1), removed

def tokenize(text):
    return http("/tokenize", {"content": text, "add_special": False}, timeout=600)["tokens"]

def complete(tokens, cache_prompt):
    d0 = disk_read_bytes(); t0 = time.time()
    j = http("/completion", {"prompt": tokens, "n_predict": N_GEN, "temperature": 0, "seed": 1, "ignore_eos": True,
                             "cache_prompt": cache_prompt, "return_tokens": True}, timeout=4 * 3600)
    d1 = disk_read_bytes(); tm = j.get("timings", {})
    r = {"prompt_n": tm.get("prompt_n"), "prompt_tps": round(tm.get("prompt_per_second", 0), 1),
         "prompt_s": round(tm.get("prompt_ms", 0) / 1000, 1), "gen_n": tm.get("predicted_n"),
         "gen_tps": round(tm.get("predicted_per_second", 0), 2), "wall_s": round(time.time() - t0, 1)}
    if "draft_n" in tm:
        r["draft_n"], r["draft_acc"] = tm.get("draft_n"), tm.get("draft_n_accepted")
    if d0 is not None and d1 is not None:
        r["disk_read_mib"] = round((d1 - d0) / 2**20, 1)
    r["gen_head"] = (j.get("tokens") or [])[:48]   # to compare outputs between variants
    return r, j.get("tokens") or tokenize(j.get("content", ""))

def run(arm):
    base, depth = arm.split("@")
    model, kind = base.split("_", 1)
    ctx = DEPTH[depth]
    plan = f"{model}{ctx // 1024}_{kind}"
    res = {"arm": arm + os.environ.get("MB_TAG", ""), "env": os.environ.get("MB_ENV", ""), "xargs": os.environ.get("MB_ARGS", ""), "plan": plan, "desc": PLANS[plan]["desc"], "ctx": ctx, "t_start": time.strftime("%H:%M:%S")}
    proc = log = None
    try:
        proc, log, res["load_s"], res["removed"] = launch(plan, OUT / f"_mb_{arm.replace('@', '_')}{os.environ.get('MB_TAG', '')}.log")
        http("/completion", {"prompt": "Hello, please warm up.", "n_predict": 8, "temperature": 0, "cache_prompt": False})
        ids = tokenize(TEXT)
        res["text_tokens"] = len(ids)
        turns = []
        if depth == "short":
            for k in range(4):
                s = (k * 37_000) % (len(ids) - 4096)
                r, _ = complete(ids[s:s + 2048] + tokenize(QUESTIONS[k]), cache_prompt=False)
                turns.append(r)
        else:
            need = ctx - 1024
            if len(ids) < need: raise RuntimeError(f"text has {len(ids)} tokens, need {need}")
            conv = ids[:need]
            for k in range(4):
                conv = conv + tokenize(QUESTIONS[k])
                r, gen = complete(conv, cache_prompt=True)
                r["depth"] = len(conv) + len(gen)
                turns.append(r)
                conv = conv + gen
                print(f"  {arm} turn {k}: {json.dumps(r)}", flush=True)
                if k > 0 and r["prompt_n"] and r["prompt_n"] > 1000:
                    res["no_prefix_reuse"] = True   # the server re-read the conversation: stop, the fill alone is the sample
                    break
        res["turns"] = turns
        dec = turns[1:]
        res["gen_tps"] = round(sum(t["gen_tps"] for t in dec) / len(dec), 2) if dec else turns[0]["gen_tps"]
        if depth == "short":
            res["prompt_tps"] = round(sum(t["prompt_tps"] for t in dec) / len(dec), 1)
        else:
            res["prompt_tps"], res["prompt_n"], res["prompt_s"] = turns[0]["prompt_tps"], turns[0]["prompt_n"], turns[0]["prompt_s"]
        rd = [t.get("disk_read_mib") for t in dec if t.get("disk_read_mib") is not None]
        if rd:
            res["disk_mib_per_tok"] = round(sum(rd) / (N_GEN * len(rd)), 2)
        res["vram_mib"] = gpu_mem(proc.pid)
        res.update(proc_mem(proc))
        res["rc"] = 0
    except Exception as ex:
        res["rc"] = 1; res["error"] = repr(ex)
    finally:
        if proc is not None:
            proc.terminate()
            try: proc.wait(60)
            except Exception: proc.kill()
        if log is not None: log.close()
        time.sleep(3)
    res["t_end"] = time.strftime("%H:%M:%S")
    res["build"] = "v7.0.0 release engines (mnemo-kv v5.1.0), idle PC"
    with open(RESULTS, "a", encoding="utf-8") as f: f.write(json.dumps(res) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "turns"}), flush=True)

if __name__ == "__main__":
    for a in sys.argv[1].split(","):
        run(a)
    print("DONE", flush=True)
