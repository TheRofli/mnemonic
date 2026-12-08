"""step26 / P5 — "policy tax": what does the app's zero-lag process policy cost?
The app (EngineManager.ApplyZeroLagProcessPolicy) runs llama-server with IDLE_PRIORITY_CLASS + an affinity mask that reserves
the lower half of the cores for the UI + Windows 11 EcoQoS (power throttling), and picks -t 4 on an 8-core CPU
(HardwareProbe.ComputeRecommendedThreads). All step26 speed numbers so far were measured WITHOUT that policy.
Same tokens/protocol as prefill_profile + decode at depth 10K and at depth 256. mneme-kv K8V8 dense (app default), Full RAM.
Policy is applied with the same Win32 calls the app makes, right after the server is healthy.
"""
import ctypes, json, sys
from ctypes import wintypes
from common26 import *
import prefill_profile as PP
PORT = 11493
JL = OUT / "policy_tax.jsonl"
ENV = {"LLAMA_MNEME_KV": "1", "LLAMA_MNEME_KV_QUANT": "q8_0", "LLAMA_MNEME_KV_RAM_FRAC": "1.00", "LLAMA_MNEME_KV_DENSE_THRESH": "999999"}
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
class PPTS(ctypes.Structure):
    _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

def app_mask(phys, logical, llm_threads):  # exact port of HardwareProbe.ComputeBackgroundAffinityMask
    if logical <= 4 or logical > 64: return 0
    eff = max(2, min(phys if phys > 0 else logical // 2, logical)); tpc = max(1, logical // eff)
    upper = max(max(llm_threads, 2), (eff + 1) // 2)
    reserve_phys = max(1, min(eff - upper, max(1, eff // 2)))
    reserve_log = max(2, min(reserve_phys * tpc, max(2, logical - max(2, llm_threads))))
    if reserve_log >= logical: return 0
    allm = (1 << logical) - 1
    return allm & ~((1 << reserve_log) - 1)

def apply_policy(p, mask=0, idle=False, eco=False):
    h = wintypes.HANDLE(int(p._handle)); res = {}
    if idle: res["idle"] = bool(k32.SetPriorityClass(h, 0x40)) or ctypes.get_last_error()
    if mask: res["mask"] = bool(k32.SetProcessAffinityMask(h, mask)) or ctypes.get_last_error()
    if eco:
        s = PPTS(1, 1, 1)
        res["eco"] = bool(k32.SetProcessInformation(h, 4, ctypes.byref(s), ctypes.sizeof(s))) or ctypes.get_last_error()
    return res

def tg(port, ids, n=128):
    r = post(port, "/completion", {"prompt": ids, "n_predict": n, "temperature": 0.0, "cache_prompt": True, "ignore_eos": True})
    t = r["timings"]; return {"n": t["predicted_n"], "tps": round(t["predicted_per_second"], 2), "pp_n": t["prompt_n"]}

M = app_mask(8, 16, 4)  # 0xFF00 on this 8C/16T host with the app's default -t 4
ARMS = {  # name: (t, tb, mask, idle, eco)
    "ship_t4_tb8_mask_idle_eco": ("4", "8", M, True, True),
    "ship_noeco":                ("4", "8", M, True, False),
    "bare_t4_tb8":               ("4", "8", 0, False, False),
    "bare_t4_tb16":              ("4", "16", 0, False, False),
    "bare_t6_tb16":              ("6", "16", 0, False, False),
    "bare_t6_tb16_eco":          ("6", "16", 0, False, True),
    # follow-ups: is -tb 16 safe under the 8-CPU mask (2 batch threads per CPU)? + repeat of the shipped arm (noise)
    "ship_t4_tb16_mask_idle_eco": ("4", "16", M, True, True),
    "ship_repeat":               ("4", "8", M, True, True),
}
def main():
    sel = sys.argv[1:] or list(ARMS)[:6]
    corpus = corpus_text()
    base = ["-c", "12288", "--prio", "-1", "-lm", "dio", "--moe-ssd-mb", "0", "-nr", "--poll", "0", "-ub", "512", "-b", "2048"]
    with Server(base + ["-t", "6", "-tb", "8"], PORT, env_extra=ENV, build="step26", log=OUT / "_ptax_tok.log") as s:
        ids = post(PORT, "/tokenize", {"content": corpus[:60000], "add_special": True})["tokens"][:11000]
    for name in sel:
        t, tb, mask, idle, eco = ARMS[name]
        try:
            with Server(base + ["-t", t, "-tb", tb], PORT, env_extra=ENV, build="step26", log=OUT / f"_ptax_{name}.log") as s:
                r = {"cfg": name, "t": t, "tb": tb, "mask": hex(mask), "idle": idle, "eco": eco, "applied": apply_policy(s.p, mask, idle, eco)}
                r["d0_2048"] = PP.pp(PORT, ids[:2048]); r["fill_2048_8192"] = PP.pp(PORT, ids[:8192]); r["d8k_2048"] = PP.pp(PORT, ids[:10240])
                r["tg_d10k"] = tg(PORT, ids[:10240]); r["tg_d256"] = tg(PORT, ids[:256])
        except Exception as e:
            r = {"cfg": name, "error": repr(e)}
        append_jsonl(JL, r); print(json.dumps(r), flush=True)
if __name__ == "__main__":
    main()
