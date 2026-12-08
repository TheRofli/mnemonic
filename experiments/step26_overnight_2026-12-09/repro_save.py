import json, sys, time
from common26 import *
PORT = 11487
ctx = sys.argv[1] if len(sys.argv) > 1 else "65536"; ub = sys.argv[2] if len(sys.argv) > 2 else "2048"
ARGS = ["-c", ctx, "-np", "1", "-t", "6", "-tb", "8", "-ub", ub, "-b", "2048", "--prio", "-1", "--poll", "0", "-nr",
        "-lm", "dio", "--moe-ssd-mb", "0", "--slot-save-path", str(SLOTS), "--cache-ram", "0"]
ENV = {"LLAMA_MNEME_KV": "1", "LLAMA_MNEME_KV_QUANT": "q8_0", "LLAMA_MNEME_KV_RAM_FRAC": "1.00", "LLAMA_MNEME_KV_DENSE_THRESH": "999999"}
with Server(ARGS, PORT, env_extra=ENV, build="step26", log=OUT / f"_repro_{ctx}_{ub}.log") as s:
    ids = post(PORT, "/tokenize", {"content": corpus_text()[:12000], "add_special": True})["tokens"][:2600]
    r = post(PORT, "/completion", {"prompt": ids, "n_predict": 4, "cache_prompt": True})
    print("gen ok", r["timings"]["prompt_n"])
    try:
        print(post(PORT, "/slots/0?action=save", {"filename": "repro.bin"}))
    except Exception as e:
        print("SAVE FAILED", e); time.sleep(1); print("server alive:", s.p.poll())
