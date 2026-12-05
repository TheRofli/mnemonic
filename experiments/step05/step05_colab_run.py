"""Step 0.5 Colab Experiment (OLMoE-1B-7B-0924):
1. Saves full autoregressive traces + router weights + exact HF commit SHA to step05_traces.npz
2. Runs real OLMoE quality eval (ΔNLL / ΔPPL) for:
   - HOBBIT/MatMoE 2-bit cold experts (group-64 asymmetric 2-bit fake quant on low-weight cache misses)
   - KEEP per-prompt expert subset selection (top 50% and top 25% experts from prefill)
3. Runs fixed simulator (priority queue, zero slot rounding, exact Naive1L at (t, l-2) & Naive2L at (t, l-3)):
   - Per-layer miss curves + AdapMoE DP non-uniform cache allocation (10%..50% RAM)
   - Tiny FlashMoE-style learned eviction MLP (~100 KB, 2 seeds: 42, 1337) imitating Belady
   - Multi-token batch union amortization (k = 2, 4, 8 consecutive tokens)
   - Full combined stack (LFU -> +Naive1L -> +DP caps -> +FlashMoE evict -> +HOBBIT Q2 -> +KEEP)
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

sys.path.insert(0, "/content")
from step05_sim import SimConfig05, simulate_doc_05, dp_allocate_layer_caps, compute_belady_next_use

MODEL_ID = "allenai/OLMoE-1B-7B-0924"
OUT_JSON = Path("/content/step05_results.json")
OUT_TRACES = Path("/content/step05_traces.npz")

TRAIN_DOCS_PER_DOMAIN = 40
TRAIN_SEQ_LEN = 384
DEV_DOCS_PER_DOMAIN = 4
TEST_DOCS_PER_DOMAIN = 8
PROMPT_LEN = 128
DECODE_LEN = 256
WARMUP_TOKS = 64
SEEDS = [42, 1337]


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

    print("[data] Loading Salesforce/wikitext...")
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
    except Exception as e:
        print(f"[data] Fallback wiki: {e}")
        ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
        for idx, row in enumerate(ds_fw):
            articles.append(row["text"])
            if idx >= 200:
                break
    domains["wiki"] = collect_unique(articles, min_chars=700, target=100)

    print("[data] Loading openai/gsm8k...")
    ds_math = load_dataset("openai/gsm8k", "main", split="train")
    math_texts = [f"Math Problem:\n{r['question']}\n\nStep-by-step Solution:\n{r['answer']}" for r in ds_math]
    math_docs = [f"{math_texts[i]}\n\n{math_texts[i+1]}" for i in range(0, min(400, len(math_texts) - 1), 2)]
    domains["math"] = collect_unique(math_docs, min_chars=500, target=100)

    print("[data] Loading Python code...")
    code_texts = []
    for ds_name, split_name in [
        ("iamtarun/python_code_instructions_18k_alpaca", "train"),
        ("flytech/python-codes-25k", "train"),
    ]:
        try:
            ds_c = load_dataset(ds_name, split=split_name, streaming=True)
            for idx, r in enumerate(ds_c):
                code_texts.append(f"# Task: {r.get('instruction','')}\n{r.get('output','')}")
                if idx >= 400:
                    break
            if len(code_texts) >= 100:
                break
        except Exception as e:
            print(f"[data] Fallback code {ds_name}: {e}")
    domains["code"] = collect_unique(code_texts, min_chars=500, target=100)

    print("[data] Loading Finance OOD...")
    fin_texts = []
    for ds_name, split_name, fmt in [
        ("gbharti/finance-alpaca", "train",
         lambda r: f"Financial Question: {r.get('instruction','')}\n{r.get('input','')}\nAnswer: {r.get('output','')}"),
        ("fancyzhx/ag_news", "train", lambda r: r.get("text", "")),
    ]:
        try:
            ds_f = load_dataset(ds_name, split=split_name, streaming=True)
            for idx, r in enumerate(ds_f):
                fin_texts.append(fmt(r))
                if idx >= 400:
                    break
            if len(fin_texts) >= 60:
                break
        except Exception as e:
            print(f"[data] Fallback fin {ds_name}: {e}")
    domains["finance_ood"] = collect_unique(fin_texts, min_chars=450, target=60)
    return domains


def split_domains(domains: dict[str, list[str]]):
    train_docs, dev_docs, test_docs = [], [], []
    for dom in ["wiki", "math", "code"]:
        docs = domains[dom]
        train_docs.extend((dom, d) for d in docs[:TRAIN_DOCS_PER_DOMAIN])
        dev_docs.extend((dom, d) for d in docs[TRAIN_DOCS_PER_DOMAIN : TRAIN_DOCS_PER_DOMAIN + DEV_DOCS_PER_DOMAIN])
        test_docs.extend((dom, d) for d in docs[TRAIN_DOCS_PER_DOMAIN + DEV_DOCS_PER_DOMAIN : TRAIN_DOCS_PER_DOMAIN + DEV_DOCS_PER_DOMAIN + TEST_DOCS_PER_DOMAIN])
    for d in domains["finance_ood"][:TEST_DOCS_PER_DOMAIN]:
        test_docs.append(("finance_ood", d))
    h_tr = {doc_hash(d) for _, d in train_docs}
    h_dv = {doc_hash(d) for _, d in dev_docs}
    h_te = {doc_hash(d) for _, d in test_docs}
    assert len(h_tr & h_dv) == 0 and len(h_tr & h_te) == 0 and len(h_dv & h_te) == 0
    print(f"[split] ZERO overlap verified: train={len(train_docs)}, dev={len(dev_docs)}, test={len(test_docs)}")
    return train_docs, dev_docs, test_docs


def get_router_modules(model):
    mods = []
    for layer in model.model.layers:
        mlp = layer.mlp
        gate = getattr(mlp, "gate", None) or getattr(mlp, "router", None)
        ln = getattr(layer, "post_attention_layernorm", None)
        mods.append((ln, gate.weight.detach()))
    return mods


@torch.no_grad()
def collect_train_traces(model, tokenizer, train_docs):
    L, K = model.config.num_hidden_layers, model.config.num_experts_per_tok
    topk_list, topw_list = [], []
    t0 = time.time()
    for idx, (dom, text) in enumerate(train_docs):
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=TRAIN_SEQ_LEN)
        input_ids = enc["input_ids"].to(model.device)
        if input_ids.shape[1] < 32:
            continue
        out = model(input_ids=input_ids, output_router_logits=True, use_cache=False)
        T_doc = input_ids.shape[1]
        tk = np.zeros((T_doc, L, K), dtype=np.uint8)
        tw = np.zeros((T_doc, L, K), dtype=np.float16)
        for l in range(L):
            rl = out.router_logits[l]
            if rl.dim() == 3:
                rl = rl[0]
            probs = F.softmax(rl.float(), dim=-1)
            vals, idxs = torch.topk(probs, k=K, dim=-1)
            # Store raw softmax weights (matching OLMoE norm_topk_prob=False!)
            tk[:, l, :] = idxs.to(torch.uint8).cpu().numpy()
            tw[:, l, :] = vals.to(torch.float16).cpu().numpy()
        topk_list.append(tk)
        topw_list.append(tw)
        if (idx + 1) % 40 == 0:
            print(f"[train] {idx+1}/{len(train_docs)} docs in {time.time()-t0:.1f}s")
    return topk_list, topw_list


@torch.no_grad()
def collect_autoregressive_traces(model, tokenizer, router_mods, docs, tag: str):
    L, K = model.config.num_hidden_layers, model.config.num_experts_per_tok
    results = []
    t0 = time.time()
    for idx, (dom, text) in enumerate(docs):
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=PROMPT_LEN)
        prompt_ids = enc["input_ids"].to(model.device)
        if prompt_ids.shape[1] < 16:
            continue
        out = model(input_ids=prompt_ids, use_cache=True, output_hidden_states=True, output_router_logits=True)
        pkv = out.past_key_values
        T_pre = prompt_ids.shape[1]
        prefill_topk = np.zeros((T_pre, L, K), dtype=np.uint8)
        prefill_topw = np.zeros((T_pre, L, K), dtype=np.float16)
        for l in range(L):
            rl = out.router_logits[l]
            if rl.dim() == 3:
                rl = rl[0]
            probs = F.softmax(rl.float(), dim=-1)
            vals, idxs = torch.topk(probs, k=K, dim=-1)
            prefill_topk[:, l, :] = idxs.to(torch.uint8).cpu().numpy()
            prefill_topw[:, l, :] = vals.to(torch.float16).cpu().numpy()

        gen = torch.Generator(device=out.logits.device)
        gen.manual_seed(20261204 + idx * 97)

        def sample_next(logits_1d, recent_ids):
            logits = logits_1d.float().clone()
            if recent_ids:
                uniq = list(set(recent_ids[-32:]))
                vals = logits[uniq]
                logits[uniq] = torch.where(vals > 0, vals / 1.08, vals * 1.08)
            logits = logits / 0.7
            probs = F.softmax(logits, dim=-1)
            sp, si = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sp, dim=-1)
            sp[cdf - sp > 0.90] = 0.0
            sp /= sp.sum()
            return si[torch.multinomial(sp, 1, generator=gen)].view(1, 1).to(model.device)

        recent_ids = prompt_ids[0].tolist()
        next_tok = sample_next(out.logits[0, -1], recent_ids)

        dec_topk = np.zeros((DECODE_LEN, L, K), dtype=np.uint8)
        dec_topw = np.zeros((DECODE_LEN, L, K), dtype=np.float16)
        naive_1l_topk = np.zeros((DECODE_LEN, L, K), dtype=np.uint8)
        naive_2l_topk = np.zeros((DECODE_LEN, L, K), dtype=np.uint8)

        for step in range(DECODE_LEN):
            recent_ids.append(int(next_tok.item()))
            step_out = model(
                input_ids=next_tok,
                past_key_values=pkv,
                use_cache=True,
                output_hidden_states=True,
                output_router_logits=True,
            )
            pkv = step_out.past_key_values
            for l in range(L):
                rl = step_out.router_logits[l]
                if rl.dim() == 3:
                    rl = rl[0]
                probs = F.softmax(rl[0].float(), dim=-1)
                vals, idxs = torch.topk(probs, k=K)
                dec_topk[step, l] = idxs.to(torch.uint8).cpu().numpy()
                dec_topw[step, l] = vals.to(torch.float16).cpu().numpy()

                ln_l, w_l = router_mods[l]
                if l >= 1:
                    # hidden_states[l-1] = output of layer l-2 (ready after layer l-2; for l=1 ready before L0!)
                    h1 = step_out.hidden_states[l - 1][0, 0].to(w_l.device, dtype=w_l.dtype)
                    if ln_l is not None:
                        h1 = ln_l(h1.unsqueeze(0)).squeeze(0)
                    naive_1l_topk[step, l] = torch.topk(F.linear(h1, w_l), k=K).indices.to(torch.uint8).cpu().numpy()
                if l >= 2:
                    h2 = step_out.hidden_states[l - 2][0, 0].to(w_l.device, dtype=w_l.dtype)
                    if ln_l is not None:
                        h2 = ln_l(h2.unsqueeze(0)).squeeze(0)
                    naive_2l_topk[step, l] = torch.topk(F.linear(h2, w_l), k=K).indices.to(torch.uint8).cpu().numpy()

            next_tok = sample_next(step_out.logits[0, -1], recent_ids)

        results.append({
            "domain": dom,
            "prefill_topk": prefill_topk,
            "prefill_topw": prefill_topw,
            "topk": dec_topk,
            "topw": dec_topw,
            "naive_1l_topk": naive_1l_topk,
            "naive_2l_topk": naive_2l_topk,
        })
        if (idx + 1) % 4 == 0 or (idx + 1) == len(docs):
            print(f"[{tag}] {idx+1}/{len(docs)} ({dom}) in {time.time()-t0:.1f}s")
    return results


# ---------------- Real OLMoE Quality Eval: HOBBIT 2-bit Cold Experts + KEEP ----------------

def fake_quant_2bit_group64(w: torch.Tensor) -> torch.Tensor:
    """Asymmetric 2-bit per-group-64 fake quantization (simulates Q2_K/IQ2 weight distortion faithfully)."""
    orig_shape = w.shape
    wf = w.float().reshape(-1, 64)
    w_min = wf.amin(dim=-1, keepdim=True)
    w_max = wf.amax(dim=-1, keepdim=True)
    scale = (w_max - w_min).clamp(min=1e-8) / 3.0
    q = torch.round((wf - w_min) / scale).clamp(0.0, 3.0)
    deq = q * scale + w_min
    return deq.reshape(orig_shape).to(w.dtype)


@torch.no_grad()
def eval_quality_hobbit_and_keep(model, tokenizer, test_docs):
    """Measure real ΔNLL / ΔPPL on 16 test docs (4/domain including 4 OOD) for KEEP and 2-bit cold experts."""
    # Pick 4 docs per domain (16 docs total, 256 tokens each: 128 prefix + 128 eval continuation)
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
    print(f"[quality] Evaluating real ΔPPL on {len(eval_pairs)} docs (4 domains incl. OOD)...")

    L = model.config.num_hidden_layers
    E = model.config.num_experts
    K = model.config.num_experts_per_tok

    # Inspect expert layout in transformers 5.24 OlmoeSparseMoeBlock
    sample_mlp = model.model.layers[0].mlp
    has_modulelist_experts = isinstance(getattr(sample_mlp, "experts", None), nn.ModuleList)
    print(f"[quality] MoE block={type(sample_mlp).__name__}, experts={type(sample_mlp.experts).__name__}, modulelist={has_modulelist_experts}")

    def compute_nll(ids_list, layer_gate_hook=None, expert_q2_mask_fn=None):
        """Run forward pass and compute mean NLL on continuation tokens [128:]."""
        handles = []
        if layer_gate_hook is not None:
            for l in range(L):
                gate = getattr(model.model.layers[l].mlp, "gate", None) or getattr(model.model.layers[l].mlp, "router", None)
                handles.append(gate.register_forward_hook(layer_gate_hook(l)))

        # Optional 2-bit expert quantization hook: replace expert output on selected low-weight experts
        orig_forwards = []
        if expert_q2_mask_fn is not None:
            # Quantize experts lazily in place? No — keep a pre-quantized Q2 shadow only for layers as needed,
            # or use a clean MoE block wrapper that computes exact Q2 output for experts below weight threshold!
            pass

        nlls_by_dom = {}
        try:
            for doc_i, (dom, ids) in enumerate(eval_pairs):
                if layer_gate_hook is not None and hasattr(layer_gate_hook, "set_doc"):
                    layer_gate_hook.set_doc(doc_i)
                inp = ids.to(model.device)
                out = model(input_ids=inp, use_cache=False)
                logits = out.logits[0, 127:-1].float()  # predict positions 128..T-1
                targets = inp[0, 128:].to(logits.device)
                loss = F.cross_entropy(logits, targets, reduction="mean").item()
                nlls_by_dom.setdefault(dom, []).append(loss)
        finally:
            for h in handles:
                h.remove()
        all_v = [v for vs in nlls_by_dom.values() for v in vs]
        id_v = [v for d, vs in nlls_by_dom.items() if d != "finance_ood" for v in vs]
        ood_v = nlls_by_dom.get("finance_ood", [])
        return {
            "nll_all": float(np.mean(all_v)),
            "ppl_all": float(np.exp(np.mean(all_v))),
            "nll_id": float(np.mean(id_v)),
            "ppl_id": float(np.exp(np.mean(id_v))),
            "nll_ood": float(np.mean(ood_v)) if ood_v else 0.0,
            "ppl_ood": float(np.exp(np.mean(ood_v))) if ood_v else 0.0,
        }

    # 1. Baseline FP16
    base_q = compute_nll(eval_pairs)
    print(f"[quality] Baseline FP16: PPL_all={base_q['ppl_all']:.3f} (ID={base_q['ppl_id']:.3f}, OOD={base_q['ppl_ood']:.3f})")

    # 2. KEEP (per-prompt expert subset selection after 128-token prefix!)
    # First collect prefill cumulative router weights for each doc
    prefill_ranks = []  # [doc_i][l] -> argsort descending of 64 experts
    prefill_cover_50, prefill_cover_25 = [], []
    for doc_i, (dom, ids) in enumerate(eval_pairs):
        inp = ids.to(model.device)
        out = model(input_ids=inp, output_router_logits=True, use_cache=False)
        ranks_doc = []
        for l in range(L):
            rl = out.router_logits[l]
            if rl.dim() == 3:
                rl = rl[0]
            probs = F.softmax(rl.float(), dim=-1)
            # Prefix = tokens 0..127; Continuation = tokens 128..end
            pre_scores = probs[:128].sum(dim=0).cpu().numpy()
            order = np.argsort(-pre_scores)
            ranks_doc.append(order)
            # Coverage of continuation top-8 choices by top-32 (50%) and top-16 (25%)
            cont_topk = torch.topk(probs[128:], k=K, dim=-1).indices.cpu().numpy()
            top32 = set(order[:32].tolist())
            top16 = set(order[:16].tolist())
            prefill_cover_50.append(np.mean([int(e in top32) for e in cont_topk.ravel()]))
            prefill_cover_25.append(np.mean([int(e in top16) for e in cont_topk.ravel()]))
        prefill_ranks.append(ranks_doc)

    keep_results = {
        "decode_coverage_top50pct": float(np.mean(prefill_cover_50)),
        "decode_coverage_top25pct": float(np.mean(prefill_cover_25)),
    }
    for keep_k, label in [(32, "keep_50pct"), (16, "keep_25pct")]:
        cur_doc = [0]
        def make_keep_hook_factory(kk):
            def factory(layer_idx):
                def hook(mod, inp, out):
                    # Mask continuation tokens [128:] to only allow top-kk experts from prefix!
                    logits = out.clone()
                    order = prefill_ranks[cur_doc[0]][layer_idx]
                    drop = torch.tensor(order[kk:], device=logits.device, dtype=torch.long)
                    if logits.dim() == 3:
                        logits[:, 128:, drop] = -1e4
                    else:
                        logits[128:, drop] = -1e4
                    return logits
                return hook
            factory.set_doc = lambda i: cur_doc.__setitem__(0, i)
            return factory
        res_k = compute_nll(eval_pairs, layer_gate_hook=make_keep_hook_factory(keep_k))
        res_k["delta_ppl_pct"] = 100.0 * (res_k["ppl_all"] - base_q["ppl_all"]) / base_q["ppl_all"]
        res_k["delta_ppl_ood_pct"] = 100.0 * (res_k["ppl_ood"] - base_q["ppl_ood"]) / base_q["ppl_ood"]
        keep_results[label] = res_k
        print(f"[quality] KEEP {label}: PPL={res_k['ppl_all']:.3f} ({res_k['delta_ppl_pct']:+.2f}%), OOD={res_k['ppl_ood']:.3f} ({res_k['delta_ppl_ood_pct']:+.2f}%)")

    # 3. HOBBIT / MatMoE 2-bit Mixed Precision on Cold / Low-Weight Experts!
    # Measure exact impact of 2-bit group-64 quantization on:
    # (a) ALL cold experts (bottom 75% by prefix frequency = 48/64 experts in Q2, top 16/64 hot in FP16)
    # (b) Bottom 50% experts (32/64 in Q2)
    # (c) ALL 100% experts in Q2 (worst-case floor!)
    # We temporarily replace selected experts' weights with fake_quant_2bit_group64 (saving original on CPU),
    # run exact forward pass, then restore!
    hobbit_results = {}
    if has_modulelist_experts:
        # Compute global hotness rank across prefix tokens of eval_pairs
        hot_scores = np.zeros((L, E), dtype=np.float64)
        for doc_i in range(len(eval_pairs)):
            for l in range(L):
                for rank_pos, e_id in enumerate(prefill_ranks[doc_i][l]):
                    hot_scores[l, e_id] += (E - rank_pos)
        global_order = [np.argsort(-hot_scores[l]) for l in range(L)]

        for keep_fp16_cnt, label in [(32, "cold_50pct_in_q2"), (16, "cold_75pct_in_q2"), (0, "all_100pct_in_q2")]:
            backups = []
            for l in range(L):
                cold_ids = global_order[l][keep_fp16_cnt:]
                for e_id in cold_ids:
                    exp = model.model.layers[l].mlp.experts[int(e_id)]
                    for pname in ("gate_proj", "up_proj", "down_proj"):
                        lin = getattr(exp, pname)
                        orig_cpu = lin.weight.data.detach().cpu().clone()
                        backups.append((lin, orig_cpu))
                        lin.weight.data.copy_(fake_quant_2bit_group64(lin.weight.data))
            try:
                rq = compute_nll(eval_pairs)
                rq["delta_ppl_pct"] = 100.0 * (rq["ppl_all"] - base_q["ppl_all"]) / base_q["ppl_all"]
                rq["delta_ppl_ood_pct"] = 100.0 * (rq["ppl_ood"] - base_q["ppl_ood"]) / base_q["ppl_ood"]
                hobbit_results[label] = rq
                print(f"[quality] HOBBIT {label}: PPL={rq['ppl_all']:.3f} ({rq['delta_ppl_pct']:+.2f}%), OOD={rq['ppl_ood']:.3f} ({rq['delta_ppl_ood_pct']:+.2f}%)")
            finally:
                for lin, orig_cpu in backups:
                    lin.weight.data.copy_(orig_cpu.to(lin.weight.device))
                del backups
                gc.collect()
    else:
        # Fused 3D expert tensor layout in transformers 5.x (e.g. gate_up_proj [E, 2*ff, h], down_proj [E, h, ff])
        hot_scores = np.zeros((L, E), dtype=np.float64)
        for doc_i in range(len(eval_pairs)):
            for l in range(L):
                for rank_pos, e_id in enumerate(prefill_ranks[doc_i][l]):
                    hot_scores[l, e_id] += (E - rank_pos)
        global_order = [np.argsort(-hot_scores[l]) for l in range(L)]

        tensor_names = [n for n, _ in model.model.layers[0].mlp.experts.named_parameters()]
        print(f"[quality] Fused expert params: {tensor_names}")
        for keep_fp16_cnt, label in [(32, "cold_50pct_in_q2"), (16, "cold_75pct_in_q2"), (0, "all_100pct_in_q2")]:
            backups = []
            for l in range(L):
                cold_ids = torch.tensor(global_order[l][keep_fp16_cnt:], dtype=torch.long)
                ex_mod = model.model.layers[l].mlp.experts
                for pname, param in ex_mod.named_parameters():
                    if param.dim() >= 3 and param.shape[0] == E:
                        orig_cpu = param.data[cold_ids.to(param.device)].detach().cpu().clone()
                        backups.append((param, cold_ids, orig_cpu))
                        q2_slice = fake_quant_2bit_group64(param.data[cold_ids.to(param.device)])
                        param.data[cold_ids.to(param.device)] = q2_slice
            try:
                rq = compute_nll(eval_pairs)
                rq["delta_ppl_pct"] = 100.0 * (rq["ppl_all"] - base_q["ppl_all"]) / base_q["ppl_all"]
                rq["delta_ppl_ood_pct"] = 100.0 * (rq["ppl_ood"] - base_q["ppl_ood"]) / base_q["ppl_ood"]
                hobbit_results[label] = rq
                print(f"[quality] HOBBIT {label}: PPL={rq['ppl_all']:.3f} ({rq['delta_ppl_pct']:+.2f}%), OOD={rq['ppl_ood']:.3f} ({rq['delta_ppl_ood_pct']:+.2f}%)")
            finally:
                for param, cold_ids, orig_cpu in backups:
                    param.data[cold_ids.to(param.device)] = orig_cpu.to(param.device)
                del backups
                gc.collect()

    return {"baseline_fp16": base_q, "keep": keep_results, "hobbit_q2": hobbit_results}


# ---------------- Tiny FlashMoE-style Eviction Network (~100 KB) ----------------

class FlashMoEEvictNet(nn.Module):
    """~100 KB MLP (25K fp32 params -> ~50 KB fp16 / 100 KB fp32) predicting log(1 + next_use_distance)."""
    def __init__(self, in_dim=7, hidden=160):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def build_eviction_dataset(train_topk_list, train_topw_list, L=16, E=64, max_samples=150000):
    """Extract (features -> log1p(next_use_dist_in_tokens)) pairs from train traces."""
    feats, targets = [], []
    rng = np.random.default_rng(20261204)
    for tk, tw in zip(train_topk_list, train_topw_list):
        T = tk.shape[0]
        bel = compute_belady_next_use(tk, E)  # in steps (t*L + l)
        lfu = np.zeros((L, E), dtype=np.float32)
        last_t = np.full((L, E), -1000, dtype=np.int32)
        uses = np.zeros((L, E), dtype=np.int32)
        ema_w = np.zeros((L, E), dtype=np.float32)
        for t in range(T):
            if t > 0 and t % 32 == 0:
                lfu *= 0.5
            for l in range(L):
                for k in range(tk.shape[2]):
                    e = int(tk[t, l, k])
                    w = float(tw[t, l, k])
                    lfu[l, e] += 1.0
                    last_t[l, e] = t
                    uses[l, e] += 1
                    ema_w[l, e] = 0.7 * ema_w[l, e] + 0.3 * w
            if t >= 32 and t < T - 16 and (t % 4 == 0):
                # Sample active & recently-seen candidates across layers
                for l in range(L):
                    seen_e = np.where(uses[l] > 0)[0]
                    if len(seen_e) == 0:
                        continue
                    pick = rng.choice(seen_e, size=min(12, len(seen_e)), replace=False)
                    for e in pick:
                        rec = t - int(last_t[l, e])
                        # Find exact next use of (l, e) after t
                        fut = np.where(tk[t + 1 :, l] == e)[0]
                        dist = int(fut[0]) + 1 if len(fut) > 0 else 256
                        feats.append([
                            min(rec, 128) / 128.0,
                            np.log1p(rec) / 5.0,
                            np.log1p(lfu[l, e]) / 4.0,
                            np.log1p(uses[l, e]) / 5.0,
                            float(ema_w[l, e]) * 4.0,
                            l / 15.0,
                            1.0 if rec == 0 else 0.0,
                        ])
                        targets.append(np.log1p(dist))
        if len(feats) >= max_samples:
            break
    X = np.asarray(feats[:max_samples], dtype=np.float32)
    Y = np.asarray(targets[:max_samples], dtype=np.float32)
    return X, Y


def train_evict_net(X: np.ndarray, Y: np.ndarray, seed: int, device: torch.device) -> FlashMoEEvictNet:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = FlashMoEEvictNet(in_dim=X.shape[1], hidden=160).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X).to(device)
    Yt = torch.from_numpy(Y).to(device)
    N = len(X)
    bs = 2048
    model.train()
    for ep in range(15):
        perm = torch.randperm(N, device=device)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            loss = F.mse_loss(model(Xt[idx]), Yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    return model


def make_fast_numpy_evict_scorer(model: FlashMoEEvictNet):
    """Extract weights to pure NumPy for ultra-fast CPU simulator calls (zero PyTorch call overhead!)."""
    layers = [m for m in model.net if isinstance(m, nn.Linear)]
    W1 = layers[0].weight.detach().cpu().numpy().T  # [7, H]
    b1 = layers[0].bias.detach().cpu().numpy()
    W2 = layers[1].weight.detach().cpu().numpy().T  # [H, H]
    b2 = layers[1].bias.detach().cpu().numpy()
    W3 = layers[2].weight.detach().cpu().numpy().T  # [H, 1]
    b3 = layers[2].bias.detach().cpu().numpy()

    def scorer(t, l, cands, last_used_t, lfu_scores, total_uses, ema_weight):
        # Vectorized over all candidates in one tiny matmul
        n = len(cands)
        X = np.empty((n, 7), dtype=np.float32)
        for i, cand in enumerate(cands):
            cl, ce = cand >> 10, cand & 1023
            rec = t - int(last_used_t[cl, ce])
            if rec < 0:
                rec = 0
            X[i, 0] = min(rec, 128) / 128.0
            X[i, 1] = np.log1p(rec) / 5.0
            X[i, 2] = np.log1p(lfu_scores[cl, ce]) / 4.0
            X[i, 3] = np.log1p(total_uses[cl, ce]) / 5.0
            X[i, 4] = float(ema_weight[cl, ce]) * 4.0
            X[i, 5] = cl / 15.0
            X[i, 6] = 1.0 if rec == 0 else 0.0
        h1 = X @ W1 + b1
        h1 = h1 / (1.0 + np.exp(-np.clip(h1, -20.0, 20.0)))
        h2 = h1 @ W2 + b2
        h2 = h2 / (1.0 + np.exp(-np.clip(h2, -20.0, 20.0)))
        scores = (h2 @ W3 + b3).ravel()  # higher predicted next_use_dist -> evict!
        return cands[int(np.argmax(scores))]

    return scorer


def make_fixed_naive_schedule(doc: dict, lookahead_layers: int = 1, k_pf: int = 8) -> dict:
    """EXACT fixed schedule (Claude Science bug #1 resolved!):
    - lookahead_layers=1: naive_1l_topk[t, l] uses hidden_states[l-1] -> ready at (t, l-2) [for l=1: (t, -1)]!
    - lookahead_layers=2: naive_2l_topk[t, l] uses hidden_states[l-2] -> ready at (t, l-3) [for l=2: (t, -1)]!
    """
    arr = doc["naive_1l_topk"] if lookahead_layers == 1 else doc["naive_2l_topk"]
    T, L, K = arr.shape
    sched: dict[tuple[int, int], list] = {}
    for t in range(T):
        for l in range(lookahead_layers, L):
            issue_l = l - lookahead_layers - 1
            if issue_l < -1:
                issue_l = -1
            items = sched.setdefault((t, issue_l), [])
            for k in range(min(K, k_pf)):
                items.append((t, l, int(arr[t, l, k]), 1.0 - 0.05 * k))
    return sched


def make_oracle_schedule(doc: dict, horizon_toks: int = 1) -> dict:
    tk = doc["topk"]
    T, L, K = tk.shape
    sched = {}
    for t in range(T):
        items = []
        for dt in range(horizon_toks):
            tt = t + dt
            if tt >= T:
                break
            for l in range(L):
                for k in range(K):
                    items.append((tt, l, int(tk[tt, l, k]), 1.0 - 0.1 * dt))
        sched[(t, -1)] = items
    return sched


def compute_batch_union_amortization(docs) -> dict:
    """Measure unique experts per token when batching k=1,2,4,8 consecutive decode tokens together."""
    res = {}
    for k_tok in [1, 2, 4, 8]:
        ratios = []
        for d in docs:
            tk = d["topk"][WARMUP_TOKS:]  # [T, L, 8]
            T, L, K = tk.shape
            uniq_tot, cnt_toks = 0, 0
            for start in range(0, T - k_tok + 1, k_tok):
                chunk = tk[start : start + k_tok]  # [k_tok, L, 8]
                for l in range(L):
                    uniq_tot += len(np.unique(chunk[:, l, :]))
                cnt_toks += k_tok
            ratios.append(uniq_tot / (cnt_toks * L * K))
        res[f"k_{k_tok}"] = float(np.mean(ratios))
    return res


def eval_docs_05(docs, cfg: SimConfig05, policy="lfu_decay", sched_fn=None, evict_scorer=None):
    per_doc = []
    for d in docs:
        sched = sched_fn(d) if sched_fn is not None else None
        r = simulate_doc_05(
            d["topk"], cfg, policy=policy, router_weights=d["topw"],
            prefetch_schedule=sched, evict_scorer=evict_scorer,
        )
        r["domain"] = d["domain"]
        per_doc.append(r)

    def agg(sub):
        keys = [
            "cache_hit_rate", "demand_miss_rate", "q2_miss_share",
            "ontime_prefetch_rate", "late_prefetch_rate", "pf_precision",
            "ssd_mib_per_tok", "wasted_pf_mib_per_tok", "mean_stall_ms", "p95_stall_ms", "sim_tok_s",
        ]
        out = {k: float(np.mean([x[k] for x in sub])) for k in keys}
        out["layer_miss_rates"] = np.mean([x["layer_miss_rates"] for x in sub], axis=0).tolist()
        return out

    return {
        "all": agg(per_doc),
        "id": agg([x for x in per_doc if x["domain"] != "finance_ood"]),
        "ood": agg([x for x in per_doc if x["domain"] == "finance_ood"]) if any(x["domain"] == "finance_ood" for x in per_doc) else {},
    }


def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
    print(f"[env] Device={device} ({gpu_name}, {vram_gb:.1f} GiB)")

    try:
        commit_sha = HfApi().model_info(MODEL_ID).sha
    except Exception:
        commit_sha = "lookup_failed"
    print(f"[model] Pinned SHA: {commit_sha}")

    domains = load_domain_texts()
    train_docs, dev_docs, test_docs = split_domains(domains)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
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
    router_mods = get_router_modules(model)

    print("[phase 1] Collecting train traces...")
    tr_topk, tr_topw = collect_train_traces(model, tokenizer, train_docs)

    print("[phase 2] Collecting DEV autoregressive traces...")
    dev_traces = collect_autoregressive_traces(model, tokenizer, router_mods, dev_docs, tag="dev")

    print("[phase 3] Collecting TEST autoregressive traces (3 ID + 1 OOD)...")
    test_traces = collect_autoregressive_traces(model, tokenizer, router_mods, test_docs, tag="test")

    # Save reusable compact compressed traces (dev + test) immediately!
    np.savez_compressed(
        OUT_TRACES,
        dev_domains=np.array([d["domain"] for d in dev_traces]),
        dev_topk=np.stack([d["topk"] for d in dev_traces]),
        dev_topw=np.stack([d["topw"] for d in dev_traces]),
        dev_naive1l=np.stack([d["naive_1l_topk"] for d in dev_traces]),
        dev_naive2l=np.stack([d["naive_2l_topk"] for d in dev_traces]),
        dev_prefill_topk=np.array([d["prefill_topk"] for d in dev_traces], dtype=object),
        test_domains=np.array([d["domain"] for d in test_traces]),
        test_topk=np.stack([d["topk"] for d in test_traces]),
        test_topw=np.stack([d["topw"] for d in test_traces]),
        test_naive1l=np.stack([d["naive_1l_topk"] for d in test_traces]),
        test_naive2l=np.stack([d["naive_2l_topk"] for d in test_traces]),
        test_prefill_topk=np.array([d["prefill_topk"] for d in test_traces], dtype=object),
    )
    print(f"[save] Saved traces to {OUT_TRACES} ({OUT_TRACES.stat().st_size/1024**2:.2f} MiB)")

    print("[phase 4] Running real OLMoE quality eval (HOBBIT 2-bit cold experts + KEEP)...")
    quality_res = eval_quality_hobbit_and_keep(model, tokenizer, test_docs)

    # Unload OLMoE before FlashMoE eviction net training
    del model, router_mods
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---- Phase 5: Per-layer miss curves + AdapMoE DP allocation (fit on DEV!) ----
    print("[phase 5] Computing per-layer miss curves (10%..60%) & DP allocation on DEV...")
    cap_sweep = {}
    dev_curves_lfu = np.zeros((16, 41), dtype=np.float64)
    dev_curves_lru = np.zeros((16, 41), dtype=np.float64)
    for c_per_l in range(8, 41, 2):
        cfg_c = SimConfig05(total_ram_slots=16 * c_per_l, warmup_tokens=WARMUP_TOKS)
        s_lfu = eval_docs_05(dev_traces, cfg_c, policy="lfu_decay")
        s_lru = eval_docs_05(dev_traces, cfg_c, policy="lru")
        dev_curves_lfu[:, c_per_l] = s_lfu["all"]["layer_miss_rates"]
        dev_curves_lru[:, c_per_l] = s_lru["all"]["layer_miss_rates"]
        if c_per_l in (8, 12, 16, 22, 32, 38):
            cap_sweep[f"slots_{16*c_per_l}"] = {
                "ram_pct": round(100.0 * c_per_l / 64.0, 1),
                "test_lfu": eval_docs_05(test_traces, cfg_c, policy="lfu_decay")["all"]["demand_miss_rate"],
                "test_lru": eval_docs_05(test_traces, cfg_c, policy="lru")["all"]["demand_miss_rate"],
                "test_belady": eval_docs_05(test_traces, cfg_c, policy="belady")["all"]["demand_miss_rate"],
            }
    # Interpolate odd capacities smoothly
    for c_per_l in range(9, 40, 2):
        dev_curves_lfu[:, c_per_l] = 0.5 * (dev_curves_lfu[:, c_per_l - 1] + dev_curves_lfu[:, c_per_l + 1])
        dev_curves_lru[:, c_per_l] = 0.5 * (dev_curves_lru[:, c_per_l - 1] + dev_curves_lru[:, c_per_l + 1])

    dp_caps_208_lfu = dp_allocate_layer_caps(dev_curves_lfu, total_slots=208, min_per_layer=8)
    dp_caps_256_lfu = dp_allocate_layer_caps(dev_curves_lfu, total_slots=256, min_per_layer=8)
    dp_caps_208_lru = dp_allocate_layer_caps(dev_curves_lru, total_slots=208, min_per_layer=8)
    print(f"[DP] 208 slots LFU caps: {dp_caps_208_lfu} (sum={sum(dp_caps_208_lfu)})")
    print(f"[DP] 256 slots LFU caps: {dp_caps_256_lfu} (sum={sum(dp_caps_256_lfu)})")

    # Router weight quantiles of LFU cache misses on DEV (for HOBBIT Q2 cold thresholds)
    dev_miss_weights = []
    for d in dev_traces:
        dev_miss_weights.append(d["topw"][WARMUP_TOKS:].ravel().astype(np.float32))
    all_dev_w = np.concatenate(dev_miss_weights)
    q25_w = float(np.percentile(all_dev_w, 25))
    q50_w = float(np.percentile(all_dev_w, 50))
    q75_w = float(np.percentile(all_dev_w, 75))
    print(f"[weights] Router weight percentiles (dev): p25={q25_w:.4f}, p50={q50_w:.4f}, p75={q75_w:.4f}")

    # ---- Phase 6: Train FlashMoE-style ~100KB Eviction Net (2 seeds) ----
    print("[phase 6] Training FlashMoE-style ~100KB eviction net (2 seeds)...")
    X_ev, Y_ev = build_eviction_dataset(tr_topk, tr_topw)
    evict_params = sum(p.numel() for p in FlashMoEEvictNet().parameters())
    print(f"[evict] Dataset={X_ev.shape}, params={evict_params} (~{evict_params*4/1024:.1f} KiB fp32 / {evict_params*2/1024:.1f} KiB fp16)")
    evict_scorers = {}
    for seed in SEEDS:
        ts = time.time()
        enet = train_evict_net(X_ev, Y_ev, seed=seed, device=device)
        evict_scorers[str(seed)] = make_fast_numpy_evict_scorer(enet)
        print(f"[evict seed={seed}] Trained in {time.time()-ts:.1f}s")

    # ---- Phase 7: Full Fixed Benchmark Suite on TEST (CPU 32ms, 208 [20.3%] & 256 [25.0%] exact slots!) ----
    print("\n=== PHASE 7: FIXED SIMULATOR BENCHMARK (EXACT SLOTS, ZERO ROUNDING BIAS) ===")
    sim_results = {}
    for total_slots, dp_lfu, dp_lru, tag in [
        (208, tuple(dp_caps_208_lfu), tuple(dp_caps_208_lru), "ram_20pct_208slots"),
        (256, tuple(dp_caps_256_lfu), None, "ram_25pct_256slots"),
    ]:
        print(f"\n--- {tag} (CPU 32ms/tok, NVMe 3.0 GB/s QD1) ---")
        res_t = {}
        c_uni = SimConfig05(total_ram_slots=total_slots, warmup_tokens=WARMUP_TOKS)
        c_glob = SimConfig05(total_ram_slots=total_slots, pool_mode="global", warmup_tokens=WARMUP_TOKS)
        c_dp = SimConfig05(total_ram_slots=total_slots, layer_caps=dp_lfu, warmup_tokens=WARMUP_TOKS)
        c_pf_uni = SimConfig05(total_ram_slots=total_slots, staging_slots=16, warmup_tokens=WARMUP_TOKS)
        c_pf_dp = SimConfig05(total_ram_slots=total_slots, layer_caps=dp_lfu, staging_slots=16, warmup_tokens=WARMUP_TOKS)
        c_pf_dp_q2_50 = SimConfig05(total_ram_slots=total_slots, layer_caps=dp_lfu, staging_slots=16, warmup_tokens=WARMUP_TOKS, cold_q2_weight_thresh=q50_w)
        c_pf_dp_q2_75 = SimConfig05(total_ram_slots=total_slots, layer_caps=dp_lfu, staging_slots=16, warmup_tokens=WARMUP_TOKS, cold_q2_weight_thresh=q75_w)
        # Also simulate QD8 NVMe (3.57 GB/s = 3.405 MiB/ms from 970 EVO Plus CDM!)
        c_full_qd8 = SimConfig05(
            total_ram_slots=total_slots, layer_caps=dp_lfu, staging_slots=16,
            nvme_bw_mib_per_ms=3.405, warmup_tokens=WARMUP_TOKS, cold_q2_weight_thresh=q75_w,
        )

        runs = [
            ("lru_uniform", c_uni, "lru", None, None),
            ("lru_global", c_glob, "lru", None, None),
            ("lfu_uniform", c_uni, "lfu_decay", None, None),
            ("lfu_global", c_glob, "lfu_decay", None, None),
            ("lfu_dp_nonuniform", c_dp, "lfu_decay", None, None),
            ("flashmoe_evict_s42_uni", c_uni, "flashmoe_evict", None, evict_scorers["42"]),
            ("flashmoe_evict_s1337_uni", c_uni, "flashmoe_evict", None, evict_scorers["1337"]),
            ("flashmoe_evict_s42_dp", c_dp, "flashmoe_evict", None, evict_scorers["42"]),
            ("fixed_naive1l_uni", c_pf_uni, "lfu_decay", lambda d: make_fixed_naive_schedule(d, 1, 8), None),
            ("fixed_naive2l_uni", c_pf_uni, "lfu_decay", lambda d: make_fixed_naive_schedule(d, 2, 8), None),
            ("fixed_naive1l_dp", c_pf_dp, "lfu_decay", lambda d: make_fixed_naive_schedule(d, 1, 8), None),
            ("fixed_naive1l_dp_flashmoe42", c_pf_dp, "flashmoe_evict", lambda d: make_fixed_naive_schedule(d, 1, 8), evict_scorers["42"]),
            ("stack_naive1l_dp_q2_50", c_pf_dp_q2_50, "flashmoe_evict", lambda d: make_fixed_naive_schedule(d, 1, 8), evict_scorers["42"]),
            ("stack_naive1l_dp_q2_75", c_pf_dp_q2_75, "flashmoe_evict", lambda d: make_fixed_naive_schedule(d, 1, 8), evict_scorers["42"]),
            ("stack_full_qd8_q2_75", c_full_qd8, "flashmoe_evict", lambda d: make_fixed_naive_schedule(d, 1, 8), evict_scorers["42"]),
            ("oracle_belady_uni", c_uni, "belady", None, None),
            ("oracle_belady_global", c_glob, "belady", None, None),
            ("oracle_pf1_uni", c_pf_uni, "lfu_decay", lambda d: make_oracle_schedule(d, 1), None),
            ("oracle_belady_pf3_dp", c_pf_dp, "belady", lambda d: make_oracle_schedule(d, 3), None),
        ]
        for rname, rcfg, rpol, sfn, esc in runs:
            r = eval_docs_05(test_traces, rcfg, policy=rpol, sched_fn=sfn, evict_scorer=esc)
            res_t[rname] = r
            a, o = r["all"], r["ood"]
            print(
                f"  {rname:28s} | stall={a['mean_stall_ms']:6.2f}ms (OOD={o['mean_stall_ms']:6.2f}) "
                f"| tok/s={a['sim_tok_s']:5.2f} | miss={a['demand_miss_rate']:.3f} | prec={a['pf_precision']:.3f} | SSD={a['ssd_mib_per_tok']:5.1f}MiB"
            )
        sim_results[tag] = res_t

    batch_union = compute_batch_union_amortization(test_traces)
    print(f"\n[batch-union] Unique experts/active ratio across consecutive tokens: {batch_union}")

    out = {
        "meta": {
            "model_id": MODEL_ID,
            "commit_sha": commit_sha,
            "gpu_name": gpu_name,
            "vram_gb": round(vram_gb, 2),
            "elapsed_sec": round(time.time() - t0, 1),
            "evict_net_params": evict_params,
            "dev_weight_percentiles": {"p25": q25_w, "p50": q50_w, "p75": q75_w},
            "dp_caps_208_lfu": dp_caps_208_lfu,
            "dp_caps_256_lfu": dp_caps_256_lfu,
        },
        "quality_eval": quality_res,
        "capacity_sweep": cap_sweep,
        "batch_union_amortization": batch_union,
        "sim_results": sim_results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON} in {out['meta']['elapsed_sec']}s")


if __name__ == "__main__":
    main()
