"""M0b recheck at 128K on non-repeated text with 512 eval tokens (MiniCPM5).

Prefix: llama.cpp docs and sources interleaved, no file repeated, ~125K tokens, with 8 planted notes at 5..89%.
Eval: 256 tokens of held-out prose (mnemonic docs/HOW_IT_WORKS.md, not in the prefix) + 256 tokens of a summary
that restates the 8 notes. Arms (Vulkan build, the app's 128K plan M128k_p3 for mneme-kv):
  dense_gpu      dense FP16 KV on the GPU (reference)
  mkv_cpu        CPU page selection, two-level index (as shipped)
  mkv_cpu_flat   CPU page selection with LLAMA_MNEME_KV_HIER=0 (flat scan, Q8 index)
  mkv_gpu        GPU-style selection (MNEME_KV_SELECT_EXACT=1: FP16 index, FP32, exp, flat)
"""
import glob, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m0_kld128 as K  # noqa: E402  (reuses run_arm / compare / arm configs)
B = K.B
B.PORT = 18135
LL = r"D:\Research\moe-ssd-cpu\third_party\llama.cpp"
TARGET, N_EVAL_HALF = 125000, 256

NOTES = [
    "[NOTE 1] The cold-storage vault ORBIS-17 is cooled to minus 41.5 degrees and guarded by Captain Mira Okonkwo.",
    "[NOTE 2] Build server KESTREL-4 compiles nightly at 02:35 and signs artifacts with key fingerprint 7C1E-90AB.",
    "[NOTE 3] The ferry Halcyon Drift leaves Pier 9 every Thursday at 06:20 and carries at most 312 passengers.",
    "[NOTE 4] Sensor array LYRA-88 reports humidity on channel 14 at a sample rate of 925 Hz.",
    "[NOTE 5] The archive password hint is the name of the river Velvayo, spelled backwards: oyavleV.",
    "[NOTE 6] Function tally_spans(int n) returns n * 37 - 11 when the flag STRICT_MODE is set.",
    "[NOTE 7] The greenhouse in sector Q7 grows saffron crocus under 16-hour light cycles at 22.4 degrees.",
    "[NOTE 8] Relay station Tamsin-Ridge forwards packets to node 66-Delta with a 48 ms timeout.",
]
RETRIEVAL = (
    "\n\n### Summary of the notes\n"
    "Note 1 says that the cold-storage vault ORBIS-17 is cooled to minus 41.5 degrees and guarded by Captain Mira "
    "Okonkwo. Note 2 says that build server KESTREL-4 compiles nightly at 02:35 and signs artifacts with key "
    "fingerprint 7C1E-90AB. Note 3 says that the ferry Halcyon Drift leaves Pier 9 every Thursday at 06:20 and "
    "carries at most 312 passengers. Note 4 says that sensor array LYRA-88 reports humidity on channel 14 at a sample "
    "rate of 925 Hz. Note 5 says that the archive password hint is the name of the river Velvayo, spelled backwards: "
    "oyavleV. Note 6 says that tally_spans(int n) returns n * 37 - 11 when STRICT_MODE is set. Note 7 says that the "
    "greenhouse in sector Q7 grows saffron crocus under 16-hour light cycles at 22.4 degrees. Note 8 says that relay "
    "station Tamsin-Ridge forwards packets to node 66-Delta with a 48 ms timeout.\n"
)


def corpus_text():
    docs = sorted(glob.glob(os.path.join(LL, "docs", "**", "*.md"), recursive=True))
    srcs = sorted(glob.glob(os.path.join(LL, "src", "*.cpp")))
    order = []
    for i in range(max(len(docs), len(srcs))):
        if i < len(docs):
            order.append(docs[i])
        if i < len(srcs):
            order.append(srcs[i])
    parts, total = [], 0
    for f in order:
        t = open(f, encoding="utf-8", errors="replace").read()
        parts.append(f"\n\n===== {os.path.relpath(f, LL)} =====\n{t}")
        total += len(parts[-1])
        if total > 760_000:
            break
    return "".join(parts)


def tokenize_all(texts):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    cmd = [str(B.SRV_NOOMP), "-m", str(B.MODEL_MC), "-ngl", "0", "-t", "3", "-c", "2048", "--prio", "-1", "--poll", "0",
           "-nr", "-lm", "dio", "--moe-ssd-mb", "0", "-np", "1", "--no-webui", "--host", "127.0.0.1", "--port", str(B.PORT)]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        B.wait_server(proc, timeout=120)
        return [B.http_post("/tokenize", {"content": t, "add_special": i == 0})["tokens"] for i, t in enumerate(texts)]
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


def build():
    cache = HERE / "m0_kld128b_tokens_in.json"
    if cache.exists():
        d = json.load(open(cache))
        return d["prefix"], d["eval"], d["n_a"]
    held = open(r"D:\Research\moe-ssd-cpu\docs\HOW_IT_WORKS.md", encoding="utf-8").read()
    toks = tokenize_all([corpus_text(), "\n\n===== notes/HOW_IT_WORKS.md =====\n" + held, RETRIEVAL] + ["\n" + n + "\n" for n in NOTES])
    filler, held_ids, retr_ids, note_ids = toks[0], toks[1], toks[2], toks[3:]
    n_notes = sum(len(n) for n in note_ids)
    filler = filler[: TARGET - n_notes]
    if len(filler) < TARGET - n_notes:
        raise RuntimeError(f"corpus too short: {len(filler)} tokens")
    prefix, last = [], 0
    for k, nid in enumerate(note_ids):
        cut = int(len(filler) * (0.05 + 0.12 * k))
        prefix += filler[last:cut] + nid
        last = cut
    prefix += filler[last:]
    ev = held_ids[:N_EVAL_HALF] + retr_ids[:N_EVAL_HALF]
    n_a = min(N_EVAL_HALF, len(held_ids))
    json.dump({"prefix": prefix, "eval": ev, "n_a": n_a, "n_retr": len(ev) - n_a}, open(cache, "w"))
    return prefix, ev, n_a


def main():
    prefix, ev, n_a = build()
    print(f"prefix={len(prefix)} eval={len(ev)} (text {n_a}, retrieval {len(ev) - n_a})", flush=True)
    res = {}
    res["dense_gpu"] = K.run_arm("b_dense_gpu", 131072, *K.DENSE_GPU, prefix, ev)
    res["mkv_cpu"] = K.run_arm("b_mkv_cpu", 131072, K.STREAM, dict(K.MKV), prefix, ev)
    res["mkv_cpu_flat"] = K.run_arm("b_mkv_cpu_flat", 131072, K.STREAM, dict(K.MKV, LLAMA_MNEME_KV_HIER="0"), prefix, ev)
    res["mkv_gpu"] = K.run_arm("b_mkv_gpu", 131072, K.STREAM, dict(K.MKV, MNEME_KV_SELECT_EXACT="1"), prefix, ev)
    K.compare([("dense_gpu", "mkv_cpu"), ("dense_gpu", "mkv_cpu_flat"), ("dense_gpu", "mkv_gpu"),
               ("mkv_cpu", "mkv_cpu_flat"), ("mkv_cpu", "mkv_gpu")], res, ev, n_a, "m0_kld128b.jsonl", "m0_kld128b_tokens.json")


if __name__ == "__main__":
    main()
