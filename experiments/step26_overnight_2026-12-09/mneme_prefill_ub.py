"""step26: does the mneme-kv attention path prefer a different ubatch than llama.cpp's FA path? (same protocol as prefill_profile)"""
import json, sys
from common26 import *
import prefill_profile as PP
PORT = 11489
ENV = {"LLAMA_MNEME_KV": "1", "LLAMA_MNEME_KV_QUANT": "q8_0", "LLAMA_MNEME_KV_RAM_FRAC": "1.00", "LLAMA_MNEME_KV_DENSE_THRESH": "999999"}
JL = OUT / "mneme_prefill_ub.jsonl"
def main():
    corpus = corpus_text()
    base = ["-c", "12288", "-t", "6", "--prio", "-1", "-lm", "dio", "--moe-ssd-mb", "0", "-nr", "--poll", "0", "-tb", "8"]
    with Server(base + ["-ub", "512", "-b", "2048"], PORT, env_extra=ENV, build="step26", log=OUT / "_mub_tok.log") as s:
        ids = post(PORT, "/tokenize", {"content": corpus[:60000], "add_special": True})["tokens"][:11000]
    cfgs = [(ub, "8") for ub in ["512", "1024", "2048"]] if len(sys.argv) < 2 else [tuple(x.split(":")) for x in sys.argv[1:]]
    for c in cfgs:
        ub, tb = c[0], c[1]; ssd = c[2] if len(c) > 2 else "0"
        b2 = [a if a != "8" or base[i - 1] != "-tb" else tb for i, a in enumerate(base)]
        b2 = [a if not (a == "0" and b2[i - 1] == "--moe-ssd-mb") else ssd for i, a in enumerate(b2)]
        with Server(b2 + ["-ub", ub, "-b", "2048"], PORT, env_extra=ENV, build="step26", log=OUT / f"_mub_{ub}_tb{tb}_ssd{ssd}.log") as s:
            r = {"cfg": f"mneme_k8v8_tb{tb}_ub{ub}_ssd{ssd}", "d0_2048": PP.pp(PORT, ids[:2048]), "fill_2048_8192": PP.pp(PORT, ids[:8192]), "d8k_2048": PP.pp(PORT, ids[:10240])}
            r["attn_slowdown_8k"] = round(r["d0_2048"]["tps"] / max(0.01, r["d8k_2048"]["tps"]), 3)
        append_jsonl(JL, r); print(json.dumps(r), flush=True)
if __name__ == "__main__":
    main()
