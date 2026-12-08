"""
step26 / P2 — lossless n-gram speculation on agent-style edit workloads (MiniCPM5).
Workloads: (E) rewrite a ~1.5K-token source file with a small change (full-file output, typical agent edit),
           (Q) free-form answer (no copyable text) — must not regress.
Arms: none, ngram-simple, ngram-mod, ngram-map-k ; Full-RAM and SSD(4600M). Greedy, ignore_eos=False, n_predict cap.
Pre-registered: GO if E speedup >= 1.3x with bit-identical text, and Q slowdown <= 5%.
"""
import json, sys, time
from common26 import *
PORT = 11484
JL = OUT / "spec_bench.jsonl"
SRC = (ROOT / "engine" / "llama-mneme-kv.cpp").read_text(encoding="utf-8", errors="ignore")[:5200]
CHAT = "<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n"
def workloads():
    e = CHAT.format(u="Here is a C++ source file:\n```cpp\n" + SRC + "\n```\nRename the function `env_int` to `read_env_int` everywhere "
                    "and output the COMPLETE updated file in a single ```cpp code block, with no explanation.")
    q = CHAT.format(u="Explain in about 250 words why memory bandwidth, not FLOPs, limits single-stream LLM decoding on a desktop CPU.")
    return {"edit": e, "answer": q}
BASE = ["-c", "8192", "-t", "4", "-tb", "8", "-ub", "512", "-b", "2048", "--prio", "-1", "--poll", "0", "-nr", "-lm", "dio", "-fa", "on"]
SPEC = {
    "none": [],
    "ngram-simple": ["--spec-type", "ngram-simple"],
    "ngram-mod": ["--spec-type", "ngram-mod"],
    "ngram-map-k": ["--spec-type", "ngram-map-k"],
}
def gen(prompt, n):
    t0 = time.perf_counter()
    r = post(PORT, "/completion", {"prompt": prompt, "n_predict": n, "temperature": 0.0, "seed": 1, "cache_prompt": False})
    t = r.get("timings", {})
    return {"wall_s": round(time.perf_counter() - t0, 2), "tg_tps": t.get("predicted_per_second"), "n": t.get("predicted_n"),
            "pp_tps": t.get("prompt_per_second"), "draft_n": t.get("draft_n"), "draft_acc": t.get("draft_n_accepted"),
            "text": r.get("content", "")}
def main():
    modes = sys.argv[1:] or ["full", "ssd"]
    W = workloads(); ref = {}
    for mode in modes:
        ssd = ["--moe-ssd-mb", "0"] if mode == "full" else ["--moe-ssd-mb", "4600", "--moe-ssd-stats"]
        for name, sargs in SPEC.items():
            try:
                with Server(BASE + ssd + sargs, PORT, log=OUT / f"_spec_{mode}_{name}.log") as s:
                    for wname, wp in W.items():
                        r = gen(wp, 1400 if wname == "edit" else 400)
                        k = (mode, wname)
                        if name == "none": ref[k] = r["text"]
                        rec = {"mode": mode, "spec": name, "workload": wname, **{x: y for x, y in r.items() if x != "text"},
                               "identical_to_none": r["text"] == ref.get(k), "out_chars": len(r["text"])}
                        append_jsonl(JL, rec); print(json.dumps(rec), flush=True)
            except Exception as ex:
                append_jsonl(JL, {"mode": mode, "spec": name, "error": str(ex)}); print("ERR", name, ex, flush=True)
if __name__ == "__main__":
    main()
