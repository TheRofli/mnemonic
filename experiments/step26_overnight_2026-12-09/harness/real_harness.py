"""
step26 / P1-real — real harnesses (Claude Code, Codex CLI) against the LOCAL model only (no cloud, $0),
through mnemo-gateway, to measure (a) what their prompts look like (size, dynamic parts, LCP breaks) and
(b) TTFT cold vs. after a server restart with gateway prefix snapshots.
Usage: real_harness.py <claude|codex> <gateway|direct> [build=step26]
"""
import json, os, subprocess, sys, time, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common26 import *
H, ARM = sys.argv[1], sys.argv[2]
BUILD = sys.argv[3] if len(sys.argv) > 3 else "step26"
UP, GW = 11490, 11500
SNAP = Path(r"D:\mnemonic-models\_prefix_snapshots")
SCRATCH = Path(r"D:\mnemonic-models\_harness_scratch"); SCRATCH.mkdir(parents=True, exist_ok=True)
JL = OUT / "real_harness.jsonl"
ARGS = ["-c", "65536", "-np", "1", "-t", "6", "-tb", "8", "-ub", "2048", "-b", "2048", "--prio", "-1", "--poll", "0", "-nr",
        "-lm", "dio", "--moe-ssd-mb", "0", "--slot-save-path", str(SNAP), "--cache-ram", "0", "--jinja", "--alias", "minicpm5"]
ENV = {"LLAMA_MNEME_KV": "1", "LLAMA_MNEME_KV_QUANT": "q8_0", "LLAMA_MNEME_KV_RAM_FRAC": "1.00", "LLAMA_MNEME_KV_DENSE_THRESH": "999999"}

NATIVE_DIR = Path(r"D:\mnemonic-models\_cache_disk\harness_native")
if ARM in ("native", "gwnative"):   # product path: llama-server --cache-disk, no gateway; harness told not to inject the billing header
    ARGS = ARGS + ["--cache-ram", "2048", "--cache-disk", str(NATIVE_DIR), "--cache-disk-gb", "8", "--cache-disk-min-new", "2048"]
    ARGS = [a for i, a in enumerate(ARGS) if not (a == "--cache-ram" and ARGS[i + 1] == "0") and not (a == "0" and ARGS[i - 1] == "--cache-ram")]

def harness_cmd(prompt):
    port = GW if ARM in ("gateway", "gwnative") else UP
    env = os.environ.copy()
    if ARM in ("native", "gwnative"):
        env["CLAUDE_CODE_ATTRIBUTION_HEADER"] = "0"
    if H == "claude":
        env.update({"ANTHROPIC_BASE_URL": f"http://127.0.0.1:{port}", "ANTHROPIC_AUTH_TOKEN": "local", "ANTHROPIC_API_KEY": "",
                    "ANTHROPIC_MODEL": "minicpm5", "ANTHROPIC_DEFAULT_OPUS_MODEL": "minicpm5", "ANTHROPIC_DEFAULT_SONNET_MODEL": "minicpm5",
                    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "minicpm5", "ANTHROPIC_SMALL_FAST_MODEL": "minicpm5",
                    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_TELEMETRY": "1", "DISABLE_AUTOUPDATER": "1"})
        cmd = [r"C:\Users\kanal\.local\bin\claude.exe", "-p", prompt, "--max-turns", "1", "--output-format", "json"]
    else:
        env["MNEMO_KEY"] = "local"
        # isolated CODEX_HOME: no user MCP servers / auth / history; the provider is passed with -c below
        ch = SCRATCH / "codex_home"; ch.mkdir(parents=True, exist_ok=True)
        (ch / "config.toml").write_text("# step26 isolated codex home (local model only)\n", encoding="utf-8")
        env["CODEX_HOME"] = str(ch)
        cmd = ["cmd", "/c", "codex", "exec", "--skip-git-repo-check", "-s", "read-only",
               "-c", 'model="minicpm5"', "-c", 'model_provider="mnemo"',
               "-c", f'model_providers.mnemo={{name="mnemo",base_url="http://127.0.0.1:{port}/v1",wire_api="responses",env_key="MNEMO_KEY"}}',
               "-c", "model_context_window=60000", prompt]
    return cmd, env

def run_harness(prompt, timeout=2400):
    cmd, env = harness_cmd(prompt)
    t0 = time.perf_counter()
    # stdin closed (codex exec otherwise waits on a piped stdin) and output to files (pipes inherited by grandchildren
    # kept subprocess.run waiting forever in capture_codex). On timeout kill only this process tree, by exact PID.
    fo, fe = SCRATCH / f"_{H}_stdout.txt", SCRATCH / f"_{H}_stderr.txt"
    with open(fo, "w", encoding="utf-8") as so, open(fe, "w", encoding="utf-8") as se:
        p = subprocess.Popen(cmd, env=env, cwd=str(SCRATCH), stdin=subprocess.DEVNULL, stdout=so, stderr=se)
        try:
            rc = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            rc = "timeout"
    out = fo.read_text(encoding="utf-8", errors="replace")[-1500:]; err = fe.read_text(encoding="utf-8", errors="replace")[-800:]
    return {"wall_s": round(time.perf_counter() - t0, 1), "rc": rc, "stdout_tail": out, "stderr_tail": err}

def start_gw(tag):
    extra = ["--no-snapshots"] if ARM == "gwnative" else []   # gwnative: gateway only normalizes/hoists, engine persists
    if ARM == "gwnative": extra += ["--hoist", "--dump-dir", str(SCRATCH / "gw_dump")]   # private prompts: outside the repo
    gw = subprocess.Popen([sys.executable, str(ROOT / "gateway" / "mnemo_gateway.py"), "--port", str(GW), "--upstream-port", str(UP)] + extra + [
                           "--slots", "1", "--snap-dir", str(SNAP), "--min-save-tokens", "2048", "--log", str(OUT / f"gw_{H}_{tag}.jsonl")],
                          stdout=subprocess.DEVNULL, stderr=open(OUT / "_gw_err.log", "a"))
    time.sleep(1.5); return gw

def main():
    if SNAP.exists(): shutil.rmtree(SNAP, ignore_errors=True)
    if NATIVE_DIR.exists(): shutil.rmtree(NATIVE_DIR, ignore_errors=True)
    SNAP.mkdir(parents=True, exist_ok=True)
    res = {"harness": H, "arm": ARM, "build": BUILD, "runs": []}
    prompts = ["Reply with exactly: OK", "Reply with exactly: DONE"]
    gw = None
    for i, pr in enumerate(prompts):
        srv = Server(ARGS, UP, env_extra=ENV, build=BUILD, log=OUT / f"_real_{H}_{ARM}_{i}.log")
        if ARM in ("gateway", "gwnative") and gw is None: gw = start_gw("run" if ARM == "gateway" else "gwnative")
        try:
            glog = OUT / f"gw_{H}_run.jsonl"
            n0 = sum(1 for _ in open(glog)) if glog.exists() else 0
            r = run_harness(pr, timeout=900 if H == "codex" else 2400); r["server_ready_s"] = srv.ready_s; r["run"] = i
            if ARM == "gateway":   # let the gateway finish its post-response snapshot before the server restarts
                t_w = time.time()
                while time.time() - t_w < 60:
                    n1 = sum(1 for _ in open(glog)) if glog.exists() else 0
                    if n1 > n0: break
                    time.sleep(0.5)
                time.sleep(1.0)
            if ARM in ("native", "gwnative"):    # the engine persists to --cache-disk after the final SSE event; let it finish
                lp = OUT / f"_real_{H}_{ARM}_{i}.log"; t_w = time.time()
                while time.time() - t_w < 90:
                    txt = lp.read_text(encoding="utf-8", errors="ignore")
                    if "stop processing" in txt: break
                    time.sleep(0.5)
                time.sleep(0.5)
            res["runs"].append(r); print(json.dumps({k: v for k, v in r.items() if k != "stdout_tail"}), flush=True)
        finally:
            srv.close()   # restart between runs = cross-session case
    if gw: gw.terminate()
    import re
    for i in range(len(prompts)):
        txt = (OUT / f"_real_{H}_{ARM}_{i}.log").read_text(encoding="utf-8", errors="ignore")
        res["runs"][i]["prompt_evals"] = [(float(a), int(b)) for a, b in re.findall(r"prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens", txt)]
    append_jsonl(JL, res)
    print(json.dumps([r["prompt_evals"] for r in res["runs"]]))

if __name__ == "__main__":
    main()
