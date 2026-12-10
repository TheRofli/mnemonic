"""Does the RAM prompt cache (--cache-ram: state save / load) work with a plan? Runs prompt A, prompt B, then A again (greedy,
48 new tokens): the second A must reuse the saved state (few prompt tokens evaluated) and give the same text as the first.
usage: python cache_check.py <plans.json> <plan>"""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path
D = Path(__file__).parent
plans_file, name = sys.argv[1], sys.argv[2]
p = {x["name"]: x for x in json.load(open(D / plans_file, encoding="utf-8-sig"))["plans"]}[name]
args = list(p["args"])
for k in ("--cache-disk", "--cache-disk-gb", "--cache-disk-min-new"):
    if k in args: i = args.index(k); del args[i:i + 2]
args[args.index("--port") + 1] = "18098"
e = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}
e.update(p["env"])
log = open(D / f"_cache_{name}.log", "w", encoding="utf-8")
proc = subprocess.Popen([p["exe"]] + args, stdout=log, stderr=subprocess.STDOUT, env=e, cwd=os.path.dirname(p["exe"]))
root = Path(r"D:\Research\moe-ssd-cpu")
text = (root / "README.md").read_text(encoding="utf-8") + (root / "UPDATES.md").read_text(encoding="utf-8")
A = "Summarize the following notes.\n\n" + text[:12000] + "\n\nSummary:"
B = "Translate the following notes into plain English.\n\n" + text[20000:32000] + "\n\nTranslation:"
def ask(prompt):
    body = json.dumps({"prompt": prompt, "n_predict": 48, "temperature": 0, "cache_prompt": True}).encode()
    req = urllib.request.Request("http://127.0.0.1:18098/completion", data=body, headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=900).read())
    return r["timings"]["prompt_n"], r["content"]
try:
    t0 = time.time()
    while time.time() - t0 < 600:
        try:
            with urllib.request.urlopen("http://127.0.0.1:18098/health", timeout=5) as r:
                if json.loads(r.read()).get("status") == "ok": break
        except Exception: pass
        time.sleep(1)
    a1 = ask(A); b = ask(B); a2 = ask(A)
    res = {"plan": name, "A1_prompt_n": a1[0], "B_prompt_n": b[0], "A2_prompt_n": a2[0], "same_text": a1[1] == a2[1],
           "A1": a1[1][:160], "A2": a2[1][:160]}
    print(json.dumps(res, ensure_ascii=False))
    with open(D / "cache_check.jsonl", "a", encoding="utf-8") as f: f.write(json.dumps(res, ensure_ascii=False) + "\n")
finally:
    proc.terminate(); proc.wait(30); log.close()
