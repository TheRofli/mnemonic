"""v6.8.8 quality check: the MAX layouts at 128K (MiniCPM5: KV of the last 7 layers in VRAM, q8_0; Qwen4: 36 of 41 blocks).
llama-perplexity --kl-divergence, same engine and environment (the app's 128K plan env, mneme-kv on): base = CPU only
(-dev none), test = the app's MAX layout (-nkvo). wiki_demo.txt (as in step28), ctx 4096. Appends to kld_v688.jsonl."""
import json, os, re, subprocess, sys
from pathlib import Path
D = Path(__file__).parent
PPL = r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-clang-vulkan\bin\llama-perplexity.exe"
TXT = r"D:\Research\MemBit\library\artifacts\code\2026\posttraining\opd-mechanism\LlamaFactory\data\wiki_demo.txt"
plans = {p["name"]: p for p in json.load(open(D / "plans_v688.json", encoding="utf-8-sig"))["plans"]}
def gpu_args(plan):
    a, out = plan["args"], []
    for k in ("-ngl", "-ot", "-ctk", "-ctv", "-fa"):
        if k in a: out += [k, a[a.index(k) + 1]]
    return out + (["-nkvo"] if "-nkvo" in a else [])
CASES = [("MiniCPM5", r"D:\mnemonic-models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf", "M128_max", "2"),
         ("Qwen4", r"D:\mnemonic-models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf", "Q128_max", "1")]
def parse(log):
    r = {}
    for key, pat in (("ppl", r"Mean PPL\(Q\)\s*:\s*([\d.]+)"), ("ppl_base", r"Mean PPL\(base\)\s*:\s*([\d.]+)"),
                     ("kld_mean", r"Mean\s+KLD:\s*([\d.\-e]+)"), ("kld_p99", r"99\.0%\s+KLD:\s*([\d.\-e]+)"),
                     ("same_top1", r"Same top p:\s*([\d.]+)")):
        m = re.search(pat, log)
        if m: r[key] = float(m.group(1))
    return r
PURE = "pure" in sys.argv[1:]   # lossless routing (no tail-skip) and stock attention: the GPU's numerics alone
if PURE: CASES = [c for c in CASES if c[0] == "MiniCPM5"]
for name, model, pname, chunks in CASES:
    p = plans[pname]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_VK", "KMP_", "OMP_"))}
    env.update(p["env"])
    env.pop("LLAMA_N_OUTPUTS_MAX", None)   # the server's logits cap; perplexity needs every token's logits
    if PURE:
        env = {k: v for k, v in env.items() if not k.startswith(("LLAMA_MOE_TAIL", "LLAMA_MNEME_KV"))}
        env["LLAMA_MNEME_KV"] = "0"; name = name + "_pure"; pname = pname + "_pure"
    common = ["-m", model, "-f", TXT, "-c", "4096", "--chunks", chunks, "-b", "2048", "-ub", "512", "-t", "8", "-lm", "dio"]
    base = str(D / f"_kld_base_{name}.bin")
    lb = subprocess.run([PPL] + common + ["-dev", "none", "-ngl", "0", "--kl-divergence-base", base], env=env,
                        capture_output=True, text=True, errors="replace")
    (D / f"_kld_{name}_base.log").write_text(lb.stdout + lb.stderr, encoding="utf-8")
    lt = subprocess.run([PPL] + common + gpu_args(p) + ["--kl-divergence-base", base, "--kl-divergence"], env=env,
                        capture_output=True, text=True, errors="replace")
    log = lt.stdout + lt.stderr
    (D / f"_kld_{name}_gpu.log").write_text(log, encoding="utf-8")
    res = {"model": name, "plan": pname, "gpu_args": " ".join(gpu_args(p)), "rc": [lb.returncode, lt.returncode], **parse(log)}
    print(json.dumps(res))
    with open(D / "kld_v688.jsonl", "a", encoding="utf-8") as f: f.write(json.dumps(res) + "\n")
    try: os.remove(base)
    except OSError: pass

