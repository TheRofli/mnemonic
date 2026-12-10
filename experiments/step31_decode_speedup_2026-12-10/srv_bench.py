"""Decode speed of llama-server launched like the app (plan args/env from the v6.8.1 planner), with placement changes per arm.
Prompts are natural text (this repo's README/UPDATES), 160 new tokens, temp 0, no speculative drafts, no prompt cache.
Usage: python srv_bench.py <arm,arm,...>; appends to srv.jsonl."""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path
OUT = Path(__file__).parent
PLANS = {p["name"]: p for p in json.load(open(OUT.parent / "step27_vram_2026-12-09" / "preset_plans_v681.json", encoding="utf-8-sig"))["plans"]}
if os.environ.get("SRV_PLANS"):   # extra plans exported from the app (step32 export_plans.fsx)
    PLANS.update({p["name"]: p for p in json.load(open(os.environ["SRV_PLANS"], encoding="utf-8-sig"))["plans"]})
CTX = os.environ.get("SRV_CTX")   # unset: the plan's own -c
PROMPT_CHUNKS = int(os.environ.get("SRV_PROMPT_CHUNKS", "1"))   # 6500-char chunks per prompt (~1.5-2.4K tokens each)
PORT = 18097
REPO = Path(r"D:\Research\moe-ssd-cpu")
DOCS = [(REPO / "README.md").read_text(encoding="utf-8"), (REPO / "UPDATES.md").read_text(encoding="utf-8")]
def prompt(i):
    parts = []
    for c in range(PROMPT_CHUNKS):
        j = i * PROMPT_CHUNKS + c
        d = DOCS[j % 2]; s = (j // 2) * 2500 % max(1, len(d) - 7000)
        parts.append(d[s:s + 6500])
    return "\n\n".join(parts) + "\n\nWrite a detailed explanation of the text above for a new user:\n"
DENSE = ["-ngl", "99", "-ot", "exps=CPU"]
ARMS = {  # name: (plan, extra args, threads)
    "m_cpu_t3": ("M4k_p0", ["-ngl", "0"], 3), "m_cpu_t4": ("M4k_p0", ["-ngl", "0"], 4),
    "m_noomp_cpu": ("M_cpu", ["-ngl", "0"], 3),   # the CPU-only noomp build the app uses with GPU Assist off
    "m_dense_t3": ("M4k_p0", DENSE, 3), "m_dense_t4": ("M4k_p0", DENSE, 4),
    "m_dense_c512_s1": ("M4k_p0", DENSE + ["--moe-cache-mib", "512", "--moe-cache-cpu-share", "1"], 4),
    "m_dense_c512_s0": ("M4k_p0", DENSE + ["--moe-cache-mib", "512", "--moe-cache-cpu-share", "0"], 4),
    "m_dense_c1024_s1": ("M4k_p0", DENSE + ["--moe-cache-mib", "1024", "--moe-cache-cpu-share", "1"], 4),
    "m_dense_c1024_s05": ("M4k_p0", DENSE + ["--moe-cache-mib", "1024", "--moe-cache-cpu-share", "0.5"], 4),
    "m_dense_c1024_s0": ("M4k_p0", DENSE + ["--moe-cache-mib", "1024", "--moe-cache-cpu-share", "0"], 4),
    "m_dense_c1024_s025": ("M4k_p0", DENSE + ["--moe-cache-mib", "1024", "--moe-cache-cpu-share", "0.25"], 4),
    "m_dense_c1024_s075": ("M4k_p0", DENSE + ["--moe-cache-mib", "1024", "--moe-cache-cpu-share", "0.75"], 4),
    "m_dense_c512_s05": ("M4k_p0", DENSE + ["--moe-cache-mib", "512", "--moe-cache-cpu-share", "0.5"], 4),
    "m_dense_c256_s05": ("M4k_p0", DENSE + ["--moe-cache-mib", "256", "--moe-cache-cpu-share", "0.5"], 4),
    "m_dense_c768_s05": ("M4k_p0", DENSE + ["--moe-cache-mib", "768", "--moe-cache-cpu-share", "0.5"], 4),
    "q_cpu_t3": ("Q4k_p0", ["-ngl", "0"], 3), "q_cpu_t4": ("Q4k_p0", ["-ngl", "0"], 4),
    "q_dense_t4": ("Q4k_p0", DENSE, 4),
    "q_dense_nomtp_t4": ("Q4k_p0", ["-ngl", "99", "-ot", "exps=CPU,blk\\.40\\.=CPU"], 4),
    "q_dense_c512_s05": ("Q4k_p0", DENSE + ["--moe-cache-mib", "512", "--moe-cache-cpu-share", "0.5"], 4),
    # VRAM tiers: only the output head, or the last N layers (dense part + their KV) and the head, on the GPU.
    # -ngl N offloads the last N layers; the head goes with -ot output.weight=Vulkan0 (with -ngl 99 alone and -ot blk=CPU
    # the KV of every layer stays on the GPU and every layer ping-pongs, which is not a tier)
    "m_lm": ("M4k_p0", ["-ngl", "0", "-ot", "^output\\.weight=Vulkan0"], 4),
    "m_last8": ("M4k_p0", ["-ngl", "8", "-ot", "exps=CPU,^output\\.weight=Vulkan0"], 4),
    "m_last14": ("M4k_p0", ["-ngl", "14", "-ot", "exps=CPU,^output\\.weight=Vulkan0"], 4),
    "m_dense_c4k_q8": ("M4k_p0", DENSE + ["-c", "4096", "-ctk", "q8_0", "-ctv", "q8_0"], 4),
    "q_lm": ("Q4k_p0", ["-ngl", "0", "-ot", "^output\\.weight=Vulkan0"], 4),
    "q_last10": ("Q4k_p0", ["-ngl", "10", "-ot", "exps=CPU,^output\\.weight=Vulkan0"], 4),
    "q_last20": ("Q4k_p0", ["-ngl", "20", "-ot", "exps=CPU,^output\\.weight=Vulkan0"], 4),
    "q_last34": ("Q4k_p0", ["-ngl", "34", "-ot", "exps=CPU,^output\\.weight=Vulkan0"], 4),
    "q_dense_c4k_q8": ("Q4k_p0", DENSE + ["-c", "4096", "-ctk", "q8_0", "-ctv", "q8_0"], 4),
    # step32: what the app runs in resident modes (mneme-kv off -> -fa on); run with X_LLAMA_MNEME_KV=0
    "m_fa_cpu": ("M4k_p0", ["-ngl", "0", "-fa", "on"], 4),
    "m_fa_lm": ("M4k_p0", ["-ngl", "0", "-fa", "on", "-ot", "^output\\.weight=Vulkan0"], 4),
    "m_fa_last8": ("M4k_p0", ["-ngl", "8", "-fa", "on", "-ot", "exps=CPU,^output\\.weight=Vulkan0"], 4),
    "m_fa_last14": ("M4k_p0", ["-ngl", "14", "-fa", "on", "-ot", "exps=CPU,^output\\.weight=Vulkan0"], 4),
    "m_fa_last20": ("M4k_p0", ["-ngl", "20", "-fa", "on", "-ot", "exps=CPU,^output\\.weight=Vulkan0"], 4),
    "m_fa_dense": ("M4k_p0", DENSE + ["-fa", "on"], 4),
    "q_last24": ("Q4k_p0", ["-ngl", "24", "-ot", "exps=CPU,^output\\.weight=Vulkan0"], 4),
    "q_last29": ("Q4k_p0", ["-ngl", "29", "-ot", "exps=CPU,^output\\.weight=Vulkan0"], 4),
    "q_last29_ub512": ("Q4k_p0", ["-ngl", "29", "-ub", "512", "-ot", "exps=CPU,^output\\.weight=Vulkan0"], 4),
    # what the step32 planner emits at 8K: generate 14 blocks, max 26 blocks (ub 512); MiniCPM5 prompt + head (mneme-kv on)
    "q_app_gen": ("Q4k_p0", ["-ngl", "15", "-ub", "512", "-ot", "exps=CPU,^output\\.weight=Vulkan0"], 4),
    "q_app_max": ("Q4k_p0", ["-ngl", "27", "-ub", "512", "-ot", "exps=CPU,^output\\.weight=Vulkan0"], 4),
    "m_app_prompt": ("M4k_p0", ["-ngl", "0", "-ub", "1024", "-ot", "^output\\.weight=Vulkan0"], 4),
    "m_app_prompt_nohead": ("M4k_p0", ["-ngl", "0", "-ub", "1024"], 4),
    # step32b, 128K context (SRV_PLANS=plans_128k.json, SRV_CTX=131072): app CPU plans (mneme-kv on) vs weights-only GPU
    # layers with the KV cache and attention left in RAM (-nkvo), which keeps mneme-kv on
    "m128_cpu": ("M128_cpu", [], 3),
    "m128_dense_nkvo": ("M128_vk", ["-ngl", "99", "-nkvo", "-ot", "exps=CPU"], 3),
    "m128_max_nkvo": ("M128_vk", ["-ngl", "99", "-ub", "1024", "-nkvo", "-ot", "exps=CPU"], 3),
    "q128_cpu": ("Q128_cpu", [], 4),
    # what the v6.8.5 planner gives Qwen4 at 32K for MAX: last 18 blocks + head, f16 KV in VRAM (run with X_LLAMA_MNEME_KV=0)
    "q32_app_max": ("Q128_vk", ["-ngl", "19", "-ub", "512", "-fa", "on", "-ot", "exps=CPU,^output\\.weight=Vulkan0"], 4),
    "q128_lite": ("Q128_vk", ["-ub", "256"], 4),
    "q128_L30_nkvo": ("Q128_vk", ["-ngl", "31", "-nkvo", "-ot", "exps=CPU,^output\\.weight=Vulkan0"], 4),
    "q128_L41_nkvo": ("Q128_vk", ["-ngl", "99", "-nkvo", "-ot", "exps=CPU"], 4),
    # step32c: KV-in-RAM at shorter contexts (kv_in_ram.patch engine, X_LLAMA_RS_OFFLOAD=1) vs KV in VRAM
    "q_L17_nkvo": ("Q128_vk", ["-ngl", "18", "-nkvo", "-ot", "exps=CPU,^output\\.weight=Vulkan0"], 4),
    # step32c: the v6.8.6 app's own plans at 128K (SRV_PLANS=plans_v686.json), threads as planned
    "q128_app_cpu": ("Q128_app_cpu", [], None), "q128_app_gen": ("Q128_app_gen", [], None),
    "q128_app_max": ("Q128_app_max", [], None), "m128_app_max": ("M128_app_max", [], None),
    "q_L26_kvvram": ("Q128_vk", ["-ngl", "27", "-ub", "512", "-fa", "on", "-ot", "exps=CPU,^output\\.weight=Vulkan0"], 4),
}
def http(path, body=None, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())
def gpu_mem(pid):
    q = (f"$s=(Get-Counter '\\GPU Process Memory(pid_{pid}_*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples;"
         "($s|Measure-Object CookedValue -Sum).Sum")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", q], capture_output=True, text=True)
    try: return round(float(r.stdout.strip() or 0) / 2**20)
    except ValueError: return None
def set_opt(args, k, v):
    if k in args: args[args.index(k) + 1] = v
    else: args += [k, v]
def run(arm):
    plan, extra, t = ARMS[arm] if arm in ARMS else (arm, [], None)   # a plan name: run it as planned
    p = PLANS[plan]
    args = list(p["args"])
    if "--spec-type" in args and not os.environ.get("SRV_KEEP_SPEC"):   # SRV_KEEP_SPEC=1: keep the plan's speculative decoding
        i = args.index("--spec-type"); del args[i:i + 2]
    for k in ("--cache-disk", "--cache-disk-gb", "--cache-disk-min-new", "--cache-ram"):
        if k in args:
            i = args.index(k); del args[i:i + 2]
    set_opt(args, "--port", str(PORT))
    if CTX: set_opt(args, "-c", CTX)
    if t: set_opt(args, "-t", str(t))   # t None: the plan's own threads
    i = 0
    while i < len(extra):
        if extra[i].startswith("-") and i + 1 < len(extra) and not extra[i + 1].startswith("-"):
            set_opt(args, extra[i], extra[i + 1]); i += 2
        else:
            args.append(extra[i]); i += 1
    e = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_VK", "KMP_", "OMP_"))}
    e.update(p["env"])
    e.update({k[2:]: v for k, v in os.environ.items() if k.startswith("X_")})   # X_GGML_SCHED_PROF=... passes through
    log = open(OUT / f"_srv_{arm}.log", "w", encoding="utf-8")
    proc = subprocess.Popen([p["exe"]] + args, stdout=log, stderr=subprocess.STDOUT, env=e, cwd=os.path.dirname(p["exe"]))
    res = {"arm": arm, "args": " ".join(args[args.index("-ngl"):args.index("-ngl") + 2]) + " " + " ".join(extra), "t": t}
    try:
        t0 = time.time()
        while True:
            try:
                if http("/health", timeout=5).get("status") == "ok": break
            except Exception: pass
            if proc.poll() is not None: raise RuntimeError(f"server exited rc={proc.returncode}")
            if time.time() - t0 > 900: raise RuntimeError("not ready")
            time.sleep(1)
        res["load_s"] = round(time.time() - t0, 1)
        http("/completion", {"prompt": "Hello, please warm up.", "n_predict": 8, "temperature": 0, "cache_prompt": False})
        runs = []
        for k in range(4):
            j = http("/completion", {"prompt": prompt(k), "n_predict": 160, "temperature": 0, "cache_prompt": False, "ignore_eos": True, "seed": 1})
            tm = j.get("timings", {})
            runs.append({"prompt_n": tm.get("prompt_n"), "prompt_tps": round(tm.get("prompt_per_second", 0), 1), "gen_tps": round(tm.get("predicted_per_second", 0), 2)})
        res["runs"] = runs
        res["gen_tps_mean_r2_r4"] = round(sum(r["gen_tps"] for r in runs[1:]) / 3, 2)
        res["vram_mib"] = gpu_mem(proc.pid)
        res["rc"] = 0
    except Exception as ex:
        res["rc"] = 1; res["error"] = repr(ex)
    finally:
        proc.terminate()
        try: proc.wait(30)
        except Exception: proc.kill()
        log.close(); time.sleep(2)
    res["build"] = os.environ.get("SRV_TAG", "v6.8.2-engine")
    with open(OUT / os.environ.get("SRV_OUT", "srv.jsonl"), "a", encoding="utf-8") as f: f.write(json.dumps(res) + "\n")
    print(json.dumps(res), flush=True)
if __name__ == "__main__":
    for a in sys.argv[1].split(","): run(a)
    print("DONE", flush=True)

