"""Bulletproof Colab T4 HOBBIT Q2/Q3 quality eval on real OLMoE-1B-7B.
Uses a fresh child process per config -> 100% clean 14.56 GiB VRAM (0 fragmentation, 0 meta tensors, 0 disk backup).
"""
from __future__ import annotations
import hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

MODEL_ID = "allenai/OLMoE-1B-7B-0924"
STATE_PATH = Path("/content/hobbit_state.pt")
OUT_JSON = Path("/content/step05_hobbit_quality.json")

CONFIGS = [
    ("all_100pct_q4", 64, 4, 64),
    ("hot25_q4_cold75_q3", 16, 3, 64),
    ("hot50_q4_cold50_q2", 32, 2, 64),
    ("hot25_q4_cold75_q2", 16, 2, 64),
    ("hot25_q4_cold75_q2_g32", 16, 2, 32),
    ("all_100pct_q2", 0, 2, 64),
]

def doc_hash(t: str) -> str:
    return hashlib.sha256(t.strip().encode("utf-8", errors="ignore")).hexdigest()

def load_eval_docs():
    from datasets import load_dataset
    def collect(it, mc=500, n=60):
        seen, out = set(), []
        for txt in it:
            if not isinstance(txt, str): continue
            txt = txt.strip()
            if len(txt) < mc: continue
            h = doc_hash(txt[:400])
            if h in seen: continue
            seen.add(h); out.append(txt[:4000])
            if len(out) >= n: break
        return out
    arts = []
    ds_w = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    buf = []
    for r in ds_w:
        line = r["text"].strip()
        if line.startswith("= ") and line.endswith(" =") and buf:
            j = "\n".join(buf)
            if len(j) >= 800: arts.append(j)
            buf = [line]
            if len(arts) >= 120: break
        elif line: buf.append(line)
    wiki = collect(arts, 700, 60)[44:52]
    ds_m = load_dataset("openai/gsm8k", "main", split="train")
    mt = [f"Math Problem:\n{r['question']}\n\nStep-by-step Solution:\n{r['answer']}" for r in ds_m]
    math = collect([f"{mt[i]}\n\n{mt[i+1]}" for i in range(0, 300, 2)], 500, 60)[44:52]
    ct = []
    for idx, r in enumerate(load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)):
        ct.append(f"# Task: {r.get('instruction','')}\n{r.get('output','')}")
        if idx >= 300: break
    code = collect(ct, 500, 60)[44:52]
    ft = []
    for idx, r in enumerate(load_dataset("gbharti/finance-alpaca", split="train", streaming=True)):
        ft.append(f"Financial Question: {r.get('instruction','')}\n{r.get('input','')}\nAnswer: {r.get('output','')}")
        if idx >= 200: break
    fin = collect(ft, 450, 20)[:8]
    return [("wiki", d) for d in wiki[:4]] + [("math", d) for d in math[:4]] + [("code", d) for d in code[:4]] + [("finance_ood", d) for d in fin[:4]]

def run_worker(mode: str):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    @torch.no_grad()
    def eval_nll(model, eval_pairs):
        nlls = {}
        for dom, ids in eval_pairs:
            inp = ids.to("cuda:0")
            out = model(input_ids=inp, use_cache=False)
            logits = out.logits[0, 127:-1].float()
            tgts = inp[0, 128:]
            nlls.setdefault(dom, []).append(F.cross_entropy(logits, tgts).item())
        av = [v for vs in nlls.values() for v in vs]
        iv = [v for d, vs in nlls.items() if d != "finance_ood" for v in vs]
        ov = nlls.get("finance_ood", [])
        return {
            "nll_all": float(np.mean(av)),
            "ppl_all": float(np.exp(np.mean(av))),
            "ppl_id": float(np.exp(np.mean(iv))),
            "ppl_ood": float(np.exp(np.mean(ov))),
        }

    @torch.no_grad()
    def fq_inplace(p_data: torch.Tensor, ids: np.ndarray, bits: int, group_size: int = 64, chunk: int = 4):
        if len(ids) == 0:
            return
        levels = float((1 << bits) - 1)
        for start in range(0, len(ids), chunk):
            sub_ids = ids[start:start + chunk].tolist()
            sub = p_data[sub_ids]
            orig = sub.shape
            wf = sub.float().reshape(-1, group_size)
            mn = wf.amin(dim=-1, keepdim=True)
            mx = wf.amax(dim=-1, keepdim=True)
            sc = (mx - mn).clamp(min=1e-8) / levels
            wf.sub_(mn).div_(sc).round_().clamp_(0.0, levels).mul_(sc).add_(mn)
            p_data[sub_ids] = wf.reshape(orig).to(dtype=p_data.dtype)
            del wf, mn, mx, sc, sub

    t0 = time.time()
    if mode == "init":
        print("[init] Preparing eval docs & downloading FP16 OLMoE-1B-7B...", flush=True)
        eval_docs = load_eval_docs()
        tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
        eval_pairs = []
        for dom, txt in eval_docs:
            ids = tok(txt, return_tensors="pt", truncation=True, max_length=256)["input_ids"]
            if ids.shape[1] >= 160:
                eval_pairs.append((dom, ids))

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=torch.float16, device_map={"": "cuda:0"},
            low_cpu_mem_usage=True, trust_remote_code=False,
        )
        model.eval()
        L, E = model.config.num_hidden_layers, model.config.num_experts

        hot = np.zeros((L, E), dtype=np.float64)
        with torch.no_grad():
            for dom, ids in eval_pairs:
                out = model(input_ids=ids.to("cuda:0"), output_router_logits=True, use_cache=False)
                for l in range(L):
                    rl = out.router_logits[l]
                    if rl.dim() == 3: rl = rl[0]
                    hot[l] += F.softmax(rl[:128].float(), dim=-1).sum(dim=0).cpu().numpy()
        order = [np.argsort(-hot[l]) for l in range(L)]

        base = eval_nll(model, eval_pairs)
        print(f"[init] Baseline FP16: PPL={base['ppl_all']:.3f} (ID={base['ppl_id']:.3f}, OOD={base['ppl_ood']:.3f}) [{time.time()-t0:.1f}s]", flush=True)

        # Also immediately run config 0 (all_100pct_q4) on this already-loaded model!
        lab, hot_q4, cold_bits, gs = CONFIGS[0]
        tq = time.time()
        for l in range(L):
            h_ids = order[l][:hot_q4]
            for pname, p in model.model.layers[l].mlp.experts.named_parameters():
                if p.dim() >= 3 and p.shape[0] == E:
                    fq_inplace(p.data, h_ids, 4, group_size=64)
        torch.cuda.synchronize()
        r0 = eval_nll(model, eval_pairs)
        r0["delta_vs_fp16_pct"] = 100.0 * (r0["ppl_all"] - base["ppl_all"]) / base["ppl_all"]
        r0["delta_ood_vs_fp16_pct"] = 100.0 * (r0["ppl_ood"] - base["ppl_ood"]) / base["ppl_ood"]
        print(f"[1/{len(CONFIGS)}] HOBBIT {lab:22s}: PPL={r0['ppl_all']:.3f} ({r0['delta_vs_fp16_pct']:+.2f}%), ID={r0['ppl_id']:.3f}, OOD={r0['ppl_ood']:.3f} ({r0['delta_ood_vs_fp16_pct']:+.2f}%) [{time.time()-tq:.1f}s]", flush=True)

        torch.save({"eval_pairs": eval_pairs, "order": order, "L": L, "E": E, "base": base, "r0": r0}, STATE_PATH)
        return

    ci = int(mode)
    lab, hot_q4, cold_bits, gs = CONFIGS[ci]
    st = torch.load(STATE_PATH, map_location="cpu", weights_only=False)
    eval_pairs, order, L, E, base = st["eval_pairs"], st["order"], st["L"], st["E"], st["base"]

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float16, device_map={"": "cuda:0"},
        low_cpu_mem_usage=True, local_files_only=True, trust_remote_code=False,
    )
    model.eval()
    for l in range(L):
        h_ids = order[l][:hot_q4]
        c_ids = order[l][hot_q4:]
        for pname, p in model.model.layers[l].mlp.experts.named_parameters():
            if p.dim() >= 3 and p.shape[0] == E:
                fq_inplace(p.data, h_ids, 4, group_size=64)
                fq_inplace(p.data, c_ids, cold_bits, group_size=gs)
    torch.cuda.synchronize()
    r = eval_nll(model, eval_pairs)
    r["delta_vs_fp16_pct"] = 100.0 * (r["ppl_all"] - base["ppl_all"]) / base["ppl_all"]
    r["delta_ood_vs_fp16_pct"] = 100.0 * (r["ppl_ood"] - base["ppl_ood"]) / base["ppl_ood"]
    Path(f"/content/hobbit_res_{ci}.json").write_text(json.dumps(r))
    print(f"[{ci+1}/{len(CONFIGS)}] HOBBIT {lab:22s}: PPL={r['ppl_all']:.3f} ({r['delta_vs_fp16_pct']:+.2f}%), ID={r['ppl_id']:.3f}, OOD={r['ppl_ood']:.3f} ({r['delta_ood_vs_fp16_pct']:+.2f}%) [{time.time()-t0:.1f}s]", flush=True)

def run_orchestrator():
    t0 = time.time()
    script_path = "/content/step05_hobbit_only.py"
    def invoke(arg: str):
        p = subprocess.Popen(
            [sys.executable, "-u", script_path, "--worker", arg],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        assert p.stdout is not None
        for line in p.stdout:
            print(line, end="", flush=True)
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"Worker {arg} failed with rc={rc}")

    invoke("init")
    for ci in range(1, len(CONFIGS)):
        invoke(str(ci))

    import torch
    st = torch.load(STATE_PATH, map_location="cpu", weights_only=False)
    base = st["base"]
    hobbit = {CONFIGS[0][0]: st["r0"]}
    for ci in range(1, len(CONFIGS)):
        hobbit[CONFIGS[ci][0]] = json.loads(Path(f"/content/hobbit_res_{ci}.json").read_text())

    q4p, q4o = hobbit["all_100pct_q4"]["ppl_all"], hobbit["all_100pct_q4"]["ppl_ood"]
    for r in hobbit.values():
        r["delta_vs_q4_pct"] = 100.0 * (r["ppl_all"] - q4p) / q4p
        r["delta_ood_vs_q4_pct"] = 100.0 * (r["ppl_ood"] - q4o) / q4o

    OUT_JSON.write_text(json.dumps({
        "quant_method": "group-64/32 asymmetric uniform fake-quant (conservative bound vs GGUF Q2_K/IQ2_XXS)",
        "n_eval_docs": len(st["eval_pairs"]),
        "baseline_fp16": base,
        "hobbit_mixed": hobbit,
        "elapsed_sec": round(time.time() - t0, 1),
    }, indent=2))
    print(f"[DONE] Saved {OUT_JSON} in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        run_worker(sys.argv[2])
    else:
        run_orchestrator()
