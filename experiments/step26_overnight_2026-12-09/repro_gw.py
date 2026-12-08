import json, subprocess, sys, time, urllib.request
from common26 import *
UP, GW = 11490, 11500
ARGS = ["-c", "65536", "-np", "1", "-t", "6", "-tb", "8", "-ub", "2048", "-b", "2048", "--prio", "-1", "--poll", "0", "-nr",
        "-lm", "dio", "--moe-ssd-mb", "0", "--slot-save-path", r"D:\mnemonic-models\_prefix_snapshots", "--cache-ram", "0", "--jinja", "--alias", "minicpm5"]
ENV = {"LLAMA_MNEME_KV": "1", "LLAMA_MNEME_KV_QUANT": "q8_0", "LLAMA_MNEME_KV_RAM_FRAC": "1.00", "LLAMA_MNEME_KV_DENSE_THRESH": "999999"}
with Server(ARGS, UP, env_extra=ENV, build="step26", log=OUT / "_repro_gw_srv.log") as s:
    gw = subprocess.Popen([sys.executable, str(ROOT / "gateway" / "mnemo_gateway.py"), "--port", str(GW), "--upstream-port", str(UP),
                           "--slots", "1", "--snap-dir", r"D:\mnemonic-models\_prefix_snapshots", "--min-save-tokens", "1024",
                           "--log", str(OUT / "gw_repro.jsonl")], stdout=subprocess.DEVNULL, stderr=open(OUT / "_gw_repro_err.log", "w"))
    time.sleep(1.5)
    body = {"model": "minicpm5", "max_tokens": 16, "stream": True, "system": corpus_text()[:9000],
            "messages": [{"role": "user", "content": "Say OK"}]}
    req = urllib.request.Request(f"http://127.0.0.1:{GW}/v1/messages", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        data = r.read()
    print("stream bytes", len(data))
    time.sleep(3)
    gw.terminate()
    print(open(OUT / "gw_repro.jsonl").read()[-800:])
    print("server alive:", s.p.poll())
