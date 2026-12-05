"""Fast (~2.5 min) Colab T4 job:
1. Collects train traces (120 docs, 15s) -> /content/step05_train_traces.npz
2. Runs fixed real OLMoE-1B-7B ΔPPL evaluation for KEEP (50%/25%) and HOBBIT 2-bit cold experts
   (50% cold Q2, 75% cold Q2, 100% Q2, plus dynamic low-weight Q2) -> /content/step05_quality.json
"""
from __future__ import annotations

import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "allenai/OLMoE-1B-7B-0924"
OUT_QUAL = Path("/content/step05_quality.json")
OUT_TRAIN = Path("/content/step05_train_traces.npz")

TRAIN_DOCS_PER_DOMAIN = 40
TRAIN_SEQ_LEN = 384
DEV_DOCS_PER_DOMAIN = 4
TEST_DOCS_PER_DOMAIN = 8


def doc_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8", errors="ignore")).hexdigest()


def load_domain_texts() -> dict[str, list[str]]:
    domains: dict[str, list[str]] = {}

    def collect_unique(iterable, min_chars=500, target=100):
        seen, out = set(), []
        for txt in iterable:
            if not isinstance(txt, str):
                continue
            txt = txt.strip()
            if len(txt) < min_chars:
                continue
            h = doc_hash(txt[:400])
            if h in seen:
                continue
            seen.add(h)
            out.append(txt[:4000])
            if len(out) >= target:
                break
        return out

    articles = []
    try:
        ds_wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        buf = []
        for row in ds_wiki:
            line = row["text"].strip()
            if line.startswith("= ") and line.endswith(" =") and buf:
                joined = "\n".join(buf)
                if len(joined) >= 800:
                    articles.append(joined)
                buf = [line]
                if len(articles) >= 160:
                    break
            elif line:
                buf.append(line)
    except Exception:
        ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
        for idx, row in enumerate(ds_fw):
            articles.append(row["text"])
            if idx >= 200:
                break
    domains["wiki"] = collect_unique(articles, min_chars=700, target=100)

    ds_math = load_dataset("openai/gsm8k", "main", split="train")
    math_texts = [f"Math Problem:\n{r['question']}\n\nStep-by-step Solution:\n{r['answer']}" for r in ds_math]
    math_docs = [f"{math_texts[i]}\n\n{math_texts[i+1]}" for i in range(0, min(400, len(math_texts) - 1), 2)]
    domains["math"] = collect_unique(math_docs, min_chars=500, target=100)

    code_texts = []
    for ds_name in ["iamtarun/python_code_instructions_18k_alpaca", "flytech/python-codes-25k"]:
        try:
            ds_c = load_dataset(ds_name, split="train", streaming=True)
            for idx, r in enumerate(ds_c):
                code_texts.append(f"# Task: {r.get('instruction','')}\n{r.get('output','')}")
                if idx >= 400:
                    break
            if len(code_texts) >= 100:
                break
        except Exception:
            pass
    domains["code"] = collect_unique(code_texts, min_chars=500, target=100)

    fin_texts = []
    for ds_name, fmt in [
        ("gbharti/finance-alpaca", lambda r: f"Financial Question: {r.get('instruction','')}\n{r.get('input','')}\nAnswer: {r.get('output','')}"),
        ("fancyzhx/ag_news", lambda r: r.get("text", "")),
    ]:
        try:
            ds_f = load_dataset(ds_name, split="train", streaming=True)
            for idx, r in enumerate(ds_f):
                fin_texts.append(fmt(r))
                if idx >= 400:
                    break
            if len(fin_texts) >= 60:
                break
        except Exception:
            pass
    domains["finance_ood"] = collect_unique(fin_texts, min_chars=450, target=60)
    return domains


def split_domains(domains):
    train_docs, test_docs = [], []
    for dom in ["wiki", "math", "code"]:
        docs = domains[dom]
        train_docs.extend((dom, d) for d in docs[:TRAIN_DOCS_PER_DOMAIN])
        test_docs.extend((dom, d) for d in docs[TRAIN_DOCS_PER_DOMAIN + DEV_DOCS_PER_DOMAIN : TRAIN_DOCS_PER_DOMAIN + DEV_DOCS_PER_DOMAIN + TEST_DOCS_PER_DOMAIN])
    for d in domains["finance_ood"][:TEST_DOCS_PER_DOMAIN]:
        test_docs.append(("finance_ood", d))
    return train_docs, test_docs


def fake_quant_2bit_group64(w: torch.Tensor) -> torch.Tensor:
    orig_shape = w.shape
    wf = w.float().reshape(-1, 64)
    w_min = wf.amin(dim=-1, keepdim=True)
    w_max = wf.amax(dim=-1, keepdim=True)
    scale = (w_max - w_min).clamp(min=1e-8) / 3.0
    q = torch.round((wf - w_min) / scale).clamp(0.0, 3.0)
    return (q * scale + w_min).reshape(orig_shape).to(w.dtype)


def fake_quant_4bit_group64(w: torch.Tensor) -> torch.Tensor:
    orig_shape = w.shape
    wf = w.float().reshape(-1, 64)
    w_min = wf.amin(dim=-1, keepdim=True)
    w_max = wf.amax(dim=-1, keepdim=True)
    scale = (w_max - w_min).clamp(min=1e-8) / 15.0
    q = torch.round((wf - w_min) / scale).clamp(0.0, 15.0)
    return (q * scale + w_min).reshape(orig_shape).to(w.dtype)


@torch.no_grad()
def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    t0 = time.time()
    commit_sha = HfApi().model_info(MODEL_ID).sha
    domains = load_domain_texts()
    train_docs, test_docs = split_domains(domains)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    kw = dict(device_map="auto", low_cpu_mem_usage=True, trust_remote_code=False)
    if vram_gb < 18.0:
        kw["max_memory"] = {0: "13.2GiB", "cpu": "33GiB"}
        dt = torch.float16
    else:
        dt = torch.bfloat16
    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dt, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dt, **kw)
    model.eval()
    L = model.config.num_hidden_layers
    E = model.config.num_experts
    K = model.config.num_experts_per_tok

    # 1. Save train traces (15s)
    print("[1/2] Collecting & saving train traces...")
    tr_topk, tr_topw = [], []
    for dom, txt in train_docs:
        enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=TRAIN_SEQ_LEN)
        inp = enc["input_ids"].to(model.device)
        if inp.shape[1] < 32:
            continue
        out = model(input_ids=inp, output_router_logits=True, use_cache=False)
        T_doc = inp.shape[1]
        tk = np.zeros((T_doc, L, K), dtype=np.uint8)
        tw = np.zeros((T_doc, L, K), dtype=np.float16)
        for l in range(L):
            rl = out.router_logits[l]
            if rl.dim() == 3:
                rl = rl[0]
            probs = F.softmax(rl.float(), dim=-1)
            vals, idxs = torch.topk(probs, k=K, dim=-1)
            tk[:, l, :] = idxs.to(torch.uint8).cpu().numpy()
            tw[:, l, :] = vals.to(torch.float16).cpu().numpy()
        tr_topk.append(tk)
        tr_topw.append(tw)
    np.savez_compressed(
        OUT_TRAIN,
        train_topk=np.array(tr_topk, dtype=object),
        train_topw=np.array(tr_topw, dtype=object),
    )
    print(f"[1/2] Saved {OUT_TRAIN} ({OUT_TRAIN.stat().st_size/1024**2:.2f} MiB, {len(tr_topk)} docs) in {time.time()-t0:.1f}s")

    # 2. Real OLMoE Quality Eval: FP16 baseline vs Q4 baseline vs HOBBIT Q2 cold experts vs KEEP!
    by_dom = {}
    for dom, txt in test_docs:
        by_dom.setdefault(dom, []).append(txt)
    eval_pairs = []
    for dom in ["wiki", "math", "code", "finance_ood"]:
        for txt in by_dom[dom][:4]:
            enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=256)
            ids = enc["input_ids"]
            if ids.shape[1] >= 160:
                eval_pairs.append((dom, ids))
    print(f"[2/2] Running real quality eval on {len(eval_pairs)} docs (4 domains incl. OOD)...")

    def compute_nll(hook_factory=None):
        handles = []
        if hook_factory is not None:
            for l in range(L):
                gate = model.model.layers[l].mlp.gate
                handles.append(gate.register_forward_hook(hook_factory(l)))
        nlls = {}
        try:
            for doc_i, (dom, ids) in enumerate(eval_pairs):
                if hook_factory is not None:
                    hook_factory.set_doc(doc_i)
                inp = ids.to(model.device)
                out = model(input_ids=inp, use_cache=False)
                logits = out.logits[0, 127:-1].float()
                targets = inp[0, 128:].to(logits.device)
                nlls.setdefault(dom, []).append(F.cross_entropy(logits, targets).item())
        finally:
            for h in handles:
                h.remove()
        all_v = [v for vs in nlls.values() for v in vs]
        id_v = [v for d, vs in nlls.items() if d != "finance_ood" for v in vs]
        ood_v = nlls.get("finance_ood", [])
        return {
            "nll_all": float(np.mean(all_v)), "ppl_all": float(np.exp(np.mean(all_v))),
            "nll_id": float(np.mean(id_v)), "ppl_id": float(np.exp(np.mean(id_v))),
            "nll_ood": float(np.mean(ood_v)), "ppl_ood": float(np.exp(np.mean(ood_v))),
        }

    base_fp16 = compute_nll()
    print(f"  Baseline FP16: PPL_all={base_fp16['ppl_all']:.3f} (ID={base_fp16['ppl_id']:.3f}, OOD={base_fp16['ppl_ood']:.3f})")

    # Collect per-doc prefix expert rankings for KEEP & global hotness for HOBBIT
    prefill_ranks = []
    cov50, cov25 = [], []
    for doc_i, (dom, ids) in enumerate(eval_pairs):
        out = model(input_ids=ids.to(model.device), output_router_logits=True, use_cache=False)
        ranks_doc = []
        for l in range(L):
            rl = out.router_logits[l]
            if rl.dim() == 3:
                rl = rl[0]
            probs = F.softmax(rl.float(), dim=-1)
            order = np.argsort(-probs[:128].sum(dim=0).cpu().numpy())
            ranks_doc.append(order)
            cont_tk = torch.topk(probs[128:], k=K, dim=-1).indices.cpu().numpy()
            cov50.append(np.mean(np.isin(cont_tk, order[:32])))
            cov25.append(np.mean(np.isin(cont_tk, order[:16])))
        prefill_ranks.append(ranks_doc)

    # KEEP (fixed 3-tuple gate hook for transformers 5.24!)
    keep_res = {"decode_cov_top50": float(np.mean(cov50)), "decode_cov_top25": float(np.mean(cov25))}
    for keep_k, label in [(32, "keep_50pct"), (24, "keep_37.5pct"), (16, "keep_25pct")]:
        cur_doc = [0]
        def make_factory(kk):
            def factory(layer_idx):
                def hook(mod, inp, out):
                    if isinstance(out, tuple):
                        router_logits, top_k_weights, top_k_index = out
                        logits = router_logits.clone()
                        drop = torch.tensor(prefill_ranks[cur_doc[0]][layer_idx][kk:], device=logits.device, dtype=torch.long)
                        logits[128:, drop] = -1e4
                        probs = F.softmax(logits.float(), dim=-1)
                        new_w, new_idx = torch.topk(probs, k=K, dim=-1)
                        return (logits, new_w.to(top_k_weights.dtype), new_idx)
                    else:
                        logits = out.clone()
                        drop = torch.tensor(prefill_ranks[cur_doc[0]][layer_idx][kk:], device=logits.device, dtype=torch.long)
                        logits[..., 128:, drop] = -1e4
                        return logits
                return hook
            factory.set_doc = lambda i: cur_doc.__setitem__(0, i)
            return factory
        rk = compute_nll(make_factory(keep_k))
        rk["delta_ppl_pct"] = 100.0 * (rk["ppl_all"] - base_fp16["ppl_all"]) / base_fp16["ppl_all"]
        rk["delta_ppl_ood_pct"] = 100.0 * (rk["ppl_ood"] - base_fp16["ppl_ood"]) / base_fp16["ppl_ood"]
        keep_res[label] = rk
        print(f"  KEEP {label:12s}: PPL={rk['ppl_all']:.3f} ({rk['delta_ppl_pct']:+.2f}%), OOD={rk['ppl_ood']:.3f} ({rk['delta_ppl_ood_pct']:+.2f}%)")

    # HOBBIT / MatMoE Mixed-Precision: Q4 all (control) vs hot-Q4 + cold-Q2 (50% / 75% cold) vs all-100%-Q2!
    # Rank global expert hotness from train traces (zero test leakage!)
    tr_freq = np.zeros((L, E), dtype=np.int64)
    for tk in tr_topk:
        for l in range(L):
            np.add.at(tr_freq[l], tk[:, l, :].ravel(), 1)
    train_order = [np.argsort(-tr_freq[l]) for l in range(L)]

    # Save exact FP16 backup of fused expert tensors on CPU once (fast!)
    fp16_backups = []
    for l in range(L):
        ex_mod = model.model.layers[l].mlp.experts
        layer_bak = []
        for pname, param in ex_mod.named_parameters():
            if param.dim() >= 3 and param.shape[0] == E:
                layer_bak.append((param, param.data.detach().cpu().clone()))
        fp16_backups.append(layer_bak)

    hobbit_res = {}
    for label, hot_q4_cnt, use_q4_for_hot in [
        ("all_100pct_in_q4", 64, True),
        ("hot50_q4_cold50_q2", 32, True),
        ("hot25_q4_cold75_q2", 16, True),
        ("all_100pct_in_q2", 0, True),
    ]:
        for l in range(L):
            hot_ids = torch.tensor(train_order[l][:hot_q4_cnt], dtype=torch.long)
            cold_ids = torch.tensor(train_order[l][hot_q4_cnt:], dtype=torch.long)
            for param, orig_cpu in fp16_backups[l]:
                w_dev = orig_cpu.to(param.device)
                if len(hot_ids) > 0 and use_q4_for_hot:
                    w_dev[hot_ids.to(param.device)] = fake_quant_4bit_group64(w_dev[hot_ids.to(param.device)])
                if len(cold_ids) > 0:
                    w_dev[cold_ids.to(param.device)] = fake_quant_2bit_group64(w_dev[cold_ids.to(param.device)])
                param.data.copy_(w_dev)
        rq = compute_nll()
        rq["delta_vs_fp16_pct"] = 100.0 * (rq["ppl_all"] - base_fp16["ppl_all"]) / base_fp16["ppl_all"]
        rq["delta_ood_vs_fp16_pct"] = 100.0 * (rq["ppl_ood"] - base_fp16["ppl_ood"]) / base_fp16["ppl_ood"]
        hobbit_res[label] = rq
        print(f"  HOBBIT {label:20s}: PPL={rq['ppl_all']:.3f} ({rq['delta_vs_fp16_pct']:+.2f}% vs FP16), OOD={rq['ppl_ood']:.3f} ({rq['delta_ood_vs_fp16_pct']:+.2f}%)")

    # Compute ΔPPL relative to all_100pct_in_q4 baseline!
    q4_ppl = hobbit_res["all_100pct_in_q4"]["ppl_all"]
    q4_ood = hobbit_res["all_100pct_in_q4"]["ppl_ood"]
    for label, rq in hobbit_res.items():
        rq["delta_vs_q4_pct"] = 100.0 * (rq["ppl_all"] - q4_ppl) / q4_ppl
        rq["delta_ood_vs_q4_pct"] = 100.0 * (rq["ppl_ood"] - q4_ood) / q4_ood

    # Also test TRUE HOBBIT dynamic gating: keep all experts in Q4, EXCEPT drop-to-Q2 (or skip) ONLY low-weight selections!
    # Wait: even simpler & exact: test AdapMoE dynamic skipping of bottom-weight experts (top-6 / top-5 / top-4 of top-8)!
    for l in range(L):
        for param, orig_cpu in fp16_backups[l]:
            param.data.copy_(orig_cpu.to(param.device))

    adap_skip_res = {}
    for keep_top_m, label in [(6, "top6_of_8_skip25pct"), (5, "top5_of_8_skip37pct"), (4, "top4_of_8_skip50pct")]:
        def make_skip_factory(km):
            def factory(layer_idx):
                def hook(mod, inp, out):
                    router_logits, top_k_weights, top_k_index = out
                    new_w = top_k_weights.clone()
                    # Zero out weakest (8 - km) experts on continuation tokens [128:]
                    new_w[128:, km:] = 0.0
                    return (router_logits, new_w, top_k_index)
                return hook
            factory.set_doc = lambda i: None
            return factory
        rs = compute_nll(make_skip_factory(keep_top_m))
        rs["delta_vs_fp16_pct"] = 100.0 * (rs["ppl_all"] - base_fp16["ppl_all"]) / base_fp16["ppl_all"]
        rs["delta_ood_vs_fp16_pct"] = 100.0 * (rs["ppl_ood"] - base_fp16["ppl_ood"]) / base_fp16["ppl_ood"]
        adap_skip_res[label] = rs
        print(f"  AdapSkip {label:20s}: PPL={rs['ppl_all']:.3f} ({rs['delta_vs_fp16_pct']:+.2f}%), OOD={rs['ppl_ood']:.3f} ({rs['delta_ood_vs_fp16_pct']:+.2f}%)")

    out = {
        "meta": {"model_id": MODEL_ID, "commit_sha": commit_sha, "elapsed_sec": round(time.time() - t0, 1), "eval_docs": len(eval_pairs)},
        "baseline_fp16": base_fp16,
        "keep": keep_res,
        "hobbit_q2": hobbit_res,
        "adap_skip": adap_skip_res,
    }
    OUT_QUAL.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_QUAL} in {out['meta']['elapsed_sec']}s")


if __name__ == "__main__":
    main()
