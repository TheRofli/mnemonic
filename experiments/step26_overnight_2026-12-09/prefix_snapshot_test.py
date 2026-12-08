"""
step26 / P1 — persistent prefix-KV snapshot on NVMe via llama-server slot save/restore.
Pre-registered: GO if (a) restored run is bit-identical to non-restored greedy output for the same prompt,
(b) TTFT(new suffix after restore) <= 10% of cold TTFT for a 16K prefix. KV: q8_0/q4_0 + -fa (honest dense default).
"""
import json, time, sys
from common26 import *

PORT = 11482
ARGS = ["-c", "20480", "-t", "6", "-tb", "14", "-ub", "512", "-b", "2048", "--prio", "-1", "--poll", "0", "-nr",
        "-lm", "dio", "--moe-ssd-mb", "0", "-fa", "on", "-ctk", "q8_0", "-ctv", "q4_0",
        "--slot-save-path", str(SLOTS), "--cache-ram", "0"]
JL = OUT / "prefix_snapshot.jsonl"
MODE = sys.argv[1] if len(sys.argv) > 1 else "llama"      # llama | mneme
BUILD = sys.argv[2] if len(sys.argv) > 2 else "noomp"
ENV = {}
if MODE == "mneme":
    ARGS = [a for a in ARGS if a not in ("-fa", "on", "-ctk", "q8_0", "-ctv", "q4_0")]
    ENV = {"LLAMA_MNEME_KV": "1", "LLAMA_MNEME_KV_QUANT": "q8_0", "LLAMA_MNEME_KV_RAM_FRAC": "1.00", "LLAMA_MNEME_KV_DENSE_THRESH": "999999"}

def run(port, ids, n=32):
    t0 = time.perf_counter()
    r = post(port, "/completion", {"prompt": ids, "n_predict": n, "temperature": 0.0, "seed": 1,
                                    "cache_prompt": True, "ignore_eos": True})
    w = time.perf_counter() - t0
    t = r.get("timings", {})
    return {"wall_s": round(w, 2), "prompt_n": t.get("prompt_n"), "prompt_ms": t.get("prompt_ms"),
            "pp_tps": t.get("prompt_per_second"), "tg_tps": t.get("predicted_per_second"), "text": r.get("content", "")}

def main():
    corpus = corpus_text()
    with Server(ARGS, PORT, log=OUT / "_p1_tok.log") as s:
        ids = post(PORT, "/tokenize", {"content": corpus[:90000], "add_special": True})["tokens"]
        s1 = post(PORT, "/tokenize", {"content": "\n\nUSER: Summarize the purpose of ggml-moe-ssd in two sentences.\nASSISTANT:", "add_special": False})["tokens"]
        s2 = post(PORT, "/tokenize", {"content": "\n\nUSER: List three falsified hypotheses from the report.\nASSISTANT:", "add_special": False})["tokens"]
    P = ids[:16000]
    res = {"mode": MODE, "build": BUILD, "prefix_toks": len(P)}
    # cold server #1: full prefill P+S1, save snapshot
    with Server(ARGS, PORT, env_extra=ENV, build=BUILD, log=OUT / f"_p1_{MODE}_a.log") as s:
        res["load_ready_s"] = s.ready_s
        res["cold_p_s1"] = run(PORT, P + s1)
        t0 = time.perf_counter()
        sv = post(PORT, "/slots/0?action=save", {"filename": f"p16k_{MODE}.bin"})
        res["save_wall_s"] = round(time.perf_counter() - t0, 2); res["save_resp"] = sv
        res["cold_p_s2_after_s1"] = run(PORT, P + s2)   # in-RAM prefix reuse within one server
    f = SLOTS / f"p16k_{MODE}.bin"; res["snapshot_bytes"] = f.stat().st_size if f.exists() else None
    # cold server #2: restore then P+S1 (bit-exact check) and P+S2
    with Server(ARGS, PORT, env_extra=ENV, build=BUILD, log=OUT / f"_p1_{MODE}_b.log") as s:
        res["load_ready_s_2"] = s.ready_s
        t0 = time.perf_counter()
        rr = post(PORT, "/slots/0?action=restore", {"filename": f"p16k_{MODE}.bin"})
        res["restore_wall_s"] = round(time.perf_counter() - t0, 2); res["restore_resp"] = rr
        res["restored_p_s1"] = run(PORT, P + s1)
        res["restored_p_s2"] = run(PORT, P + s2)
    # cold server #3: no restore, P+S2 cold (reference for S2 output + TTFT)
    with Server(ARGS, PORT, env_extra=ENV, build=BUILD, log=OUT / f"_p1_{MODE}_c.log") as s:
        res["cold_p_s2"] = run(PORT, P + s2)
    res["bitexact_s1"] = res["cold_p_s1"]["text"] == res["restored_p_s1"]["text"]
    res["bitexact_s2"] = res["cold_p_s2"]["text"] == res["restored_p_s2"]["text"]
    res["ttft_ratio_s2"] = round(res["restored_p_s2"]["wall_s"] / max(0.01, res["cold_p_s2"]["wall_s"]), 4)
    append_jsonl(JL, res)
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "text"}) for k, v in res.items()}, indent=1, ensure_ascii=False))

if __name__ == "__main__":
    main()
