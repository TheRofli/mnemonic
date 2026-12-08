"""
step26 / P1-native — llama-server --cache-disk (NVMe tier of the prompt cache, no gateway, no Python at runtime).
Phases (server restarted between each): A cold P+S1 -> auto-persist; B fresh server P+S2 (must restore from disk);
C fresh server with an EMPTY disk dir P+S2 (cold reference). Then D: A-server title-style interleave test is left to the e2e.
Pre-registered GO: B output == C output and B TTFT <= 10% of C.
"""
import json, shutil, sys, time
from common26 import *
PORT = 11488
DISK = Path(r"D:\mnemonic-models\_cache_disk\minicpm5_k8v8_test")
EMPTY = Path(r"D:\mnemonic-models\_cache_disk\empty_ref")
def args(d):
    return ["-c", "32768", "-np", "1", "-t", "6", "-tb", "8", "-ub", "2048", "-b", "2048", "--prio", "-1", "--poll", "0", "-nr",
            "-lm", "dio", "--moe-ssd-mb", "0", "--cache-ram", "2048", "--cache-disk", str(d), "--cache-disk-gb", "8", "--cache-disk-min-new", "2048"]
ENV = {"LLAMA_MNEME_KV": "1", "LLAMA_MNEME_KV_QUANT": "q8_0", "LLAMA_MNEME_KV_RAM_FRAC": "1.00", "LLAMA_MNEME_KV_DENSE_THRESH": "999999"}
JL = OUT / "disk_tier.jsonl"
def run(ids, n=32):
    t0 = time.perf_counter()
    r = post(PORT, "/completion", {"prompt": ids, "n_predict": n, "temperature": 0.0, "seed": 1, "cache_prompt": True, "ignore_eos": True})
    t = r.get("timings", {})
    return {"wall_s": round(time.perf_counter() - t0, 2), "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"), "text": r.get("content", "")}
def main():
    for d in (DISK, EMPTY):
        shutil.rmtree(d, ignore_errors=True)
    corpus = corpus_text()
    res = {}
    with Server(args(DISK), PORT, env_extra=ENV, build="step26", log=OUT / "_disk_A.log") as s:
        ids = post(PORT, "/tokenize", {"content": corpus[:90000], "add_special": True})["tokens"]
        s1 = post(PORT, "/tokenize", {"content": "\n\nUSER: Summarize the purpose of ggml-moe-ssd in two sentences.\nASSISTANT:", "add_special": False})["tokens"]
        s2 = post(PORT, "/tokenize", {"content": "\n\nUSER: List three falsified hypotheses from the report.\nASSISTANT:", "add_special": False})["tokens"]
        P = ids[:16000]
        res["A_cold_p_s1"] = run(P + s1)
        time.sleep(1)
    res["disk_files"] = sorted((p.name, p.stat().st_size) for p in DISK.glob("*"))
    with Server(args(DISK), PORT, env_extra=ENV, build="step26", log=OUT / "_disk_B.log") as s:
        res["B_ready_s"] = s.ready_s
        res["B_restart_p_s2"] = run(P + s2)
    with Server(args(EMPTY), PORT, env_extra=ENV, build="step26", log=OUT / "_disk_C.log") as s:
        res["C_cold_p_s2"] = run(P + s2)
    res["bitexact"] = res["B_restart_p_s2"]["text"] == res["C_cold_p_s2"]["text"]
    res["ttft_ratio"] = round(res["B_restart_p_s2"]["wall_s"] / max(0.01, res["C_cold_p_s2"]["wall_s"]), 4)
    append_jsonl(JL, res)
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != "text"} if isinstance(v, dict) else v) for k, v in res.items()}, indent=1))
if __name__ == "__main__":
    main()
