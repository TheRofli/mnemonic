"""Step 0 Experiment: OLMoE-1B-7B Routing Trace Collection, Oracle Headroom, and Neural Prefetcher Benchmark.

Follows mneme-research-protocol + RESEARCH_CRITIC + STORAGE_ENGINEER specifications:
- Model: allenai/OLMoE-1B-7B-0924 (native OlmoeForCausalLM, trust_remote_code=False)
- 4 domains: WikiText (ID), GSM8K Math (ID), Python Code (ID), Finance (100% held-out OOD)
- Strict document-level disjoint split (SHA256 asserted)
- Genuine autoregressive batch=1 KV-cache decode for all dev & test evaluations
- Stage 0A: Non-ML baselines (LRU, LFU-decay, Static-Pin+LFU, Naive Router Lookahead, Markov) + Oracles (Belady, Perfect-Prefetch)
- Stage 0B: Small neural predictors (2 seeds: 42, 1337), predictor + staging RAM strictly deducted from cache budget
- Mechanical Go/No-Go verdict with paired document-level 95% bootstrap CIs
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/content")
from step0_sim import SimConfig, simulate_doc, paired_bootstrap_ci

MODEL_ID = "allenai/OLMoE-1B-7B-0924"
OUT_JSON = Path("/content/step0_results.json")

# Experiment sizes (fast ~10-15 min on Colab L4/T4, <2 compute units, statistically solid 32 test docs)
TRAIN_DOCS_PER_DOMAIN = 40   # 3 domains * 40 = 120 docs * 384 toks = 46,080 train tokens
TRAIN_SEQ_LEN = 384
DEV_DOCS_PER_DOMAIN = 4      # 3 domains * 4 = 12 dev docs (autoregressive)
TEST_DOCS_PER_DOMAIN = 8     # 4 domains (3 ID + 1 OOD) * 8 = 32 test docs (autoregressive)
PROMPT_LEN = 128
DECODE_LEN = 256             # 64 warmup + 192 measured decode tokens/doc -> 6,144 steady-state test decode tokens
WARMUP_TOKS = 64
SEEDS = [42, 1337]


def doc_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8", errors="ignore")).hexdigest()


def load_domain_texts() -> dict[str, list[str]]:
    """Load 4 distinct clean text domains with deduplication."""
    domains: dict[str, list[str]] = {}

    def collect_unique(iterable, min_chars=500, target=120):
        seen = set()
        out = []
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

    # 1. General prose: Salesforce/wikitext (namespace/name required by modern huggingface_hub)
    print("[data] Loading Salesforce/wikitext...")
    articles = []
    try:
        ds_wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        buf = []
        for row in ds_wiki:
            line = row["text"].strip()
            if line.startswith("= ") and line.endswith(" =") and len(buf) > 0:
                joined = "\n".join(buf)
                if len(joined) >= 800:
                    articles.append(joined)
                buf = [line]
                if len(articles) >= 160:
                    break
            elif line:
                buf.append(line)
    except Exception as e:
        print(f"[data] Fallback from Salesforce/wikitext: {e}")
        ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
        for idx, row in enumerate(ds_fw):
            articles.append(row["text"])
            if idx >= 200:
                break
    domains["wiki"] = collect_unique(articles, min_chars=700, target=100)

    # 2. Math: GSM8K
    print("[data] Loading GSM8K...")
    ds_math = load_dataset("openai/gsm8k", "main", split="train")
    math_texts = [f"Math Problem:\n{r['question']}\n\nStep-by-step Solution:\n{r['answer']}" for r in ds_math]
    # Concatenate pairs so prompts have enough length
    math_docs = [f"{math_texts[i]}\n\n{math_texts[i+1]}" for i in range(0, min(400, len(math_texts) - 1), 2)]
    domains["math"] = collect_unique(math_docs, min_chars=500, target=100)

    # 3. Code: Python instructions/code
    print("[data] Loading Python code...")
    code_texts = []
    for ds_name, split_name, fmt in [
        ("iamtarun/python_code_instructions_18k_alpaca", "train",
         lambda r: f"# Task: {r.get('instruction','')}\n{r.get('output','')}"),
        ("flytech/python-codes-25k", "train",
         lambda r: f"# Task: {r.get('instruction','')}\n{r.get('output','')}"),
    ]:
        try:
            ds_c = load_dataset(ds_name, split=split_name, streaming=True)
            for idx, r in enumerate(ds_c):
                code_texts.append(fmt(r))
                if idx >= 400:
                    break
            if len(code_texts) >= 100:
                break
        except Exception as e:
            print(f"[data] Fallback from {ds_name}: {e}")
    domains["code"] = collect_unique(code_texts, min_chars=500, target=100)

    # 4. OOD Held-Out: Finance (100% unseen in train/dev!)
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
            print(f"[data] Fallback from {ds_name}: {e}")
    domains["finance_ood"] = collect_unique(fin_texts, min_chars=450, target=60)

    for k, v in domains.items():
        print(f"[data] Domain '{k}': {len(v)} unique docs")
        assert len(v) >= (TEST_DOCS_PER_DOMAIN if k == "finance_ood" else TRAIN_DOCS_PER_DOMAIN + DEV_DOCS_PER_DOMAIN + TEST_DOCS_PER_DOMAIN), (
            f"Too few docs for {k}: {len(v)}"
        )
    return domains


def split_domains(domains: dict[str, list[str]]) -> tuple[list, list, list]:
    """Strict document-level split; asserts zero hash overlap across train/dev/test."""
    train_docs, dev_docs, test_docs = [], [], []
    for dom in ["wiki", "math", "code"]:
        docs = domains[dom]
        tr = docs[:TRAIN_DOCS_PER_DOMAIN]
        dv = docs[TRAIN_DOCS_PER_DOMAIN : TRAIN_DOCS_PER_DOMAIN + DEV_DOCS_PER_DOMAIN]
        te = docs[TRAIN_DOCS_PER_DOMAIN + DEV_DOCS_PER_DOMAIN : TRAIN_DOCS_PER_DOMAIN + DEV_DOCS_PER_DOMAIN + TEST_DOCS_PER_DOMAIN]
        train_docs.extend((dom, d) for d in tr)
        dev_docs.extend((dom, d) for d in dv)
        test_docs.extend((dom, d) for d in te)
    # OOD goes ONLY into test!
    for d in domains["finance_ood"][:TEST_DOCS_PER_DOMAIN]:
        test_docs.append(("finance_ood", d))

    h_tr = {doc_hash(d) for _, d in train_docs}
    h_dv = {doc_hash(d) for _, d in dev_docs}
    h_te = {doc_hash(d) for _, d in test_docs}
    assert len(h_tr & h_dv) == 0, "LEAK: train & dev overlap!"
    assert len(h_tr & h_te) == 0, "LEAK: train & test overlap!"
    assert len(h_dv & h_te) == 0, "LEAK: dev & test overlap!"
    print(f"[split] Verified ZERO overlap: train={len(train_docs)}, dev={len(dev_docs)}, test={len(test_docs)}")
    return train_docs, dev_docs, test_docs


def get_router_modules(model) -> list[tuple]:
    """Extract (post_attention_layernorm, gate_weight) for each layer (fair zero-training naive lookahead)."""
    mods = []
    for layer in model.model.layers:
        mlp = layer.mlp
        gate = getattr(mlp, "gate", None) or getattr(mlp, "router", None)
        assert gate is not None, f"Cannot find MoE gate on {type(mlp)}"
        ln = getattr(layer, "post_attention_layernorm", None)
        mods.append((ln, gate.weight.detach()))
    return mods


@torch.no_grad()
def collect_train_traces(model, tokenizer, train_docs: list[tuple[str, str]], device: torch.device) -> dict:
    """Fast teacher-forced forward pass on train docs to record (embed, h0_out, h_last, topk)."""
    L = model.config.num_hidden_layers
    K = model.config.num_experts_per_tok
    H = model.config.hidden_size

    embeds_list, h0_list, hlast_list, topk_list = [], [], [], []
    doc_lens = []
    t0 = time.time()

    for idx, (dom, text) in enumerate(train_docs):
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=TRAIN_SEQ_LEN)
        input_ids = enc["input_ids"].to(model.device)
        if input_ids.shape[1] < 32:
            continue
        out = model(
            input_ids=input_ids,
            output_hidden_states=True,
            output_router_logits=True,
            use_cache=False,
        )
        # hidden_states: tuple of length L+1: [0]=embed, [1]=after layer 0, ..., [L]=after layer L-1
        emb = out.hidden_states[0][0].to(torch.float16).cpu().numpy()       # [T, H]
        h0 = out.hidden_states[1][0].to(torch.float16).cpu().numpy()        # [T, H]
        hlast = out.hidden_states[-1][0].to(torch.float16).cpu().numpy()    # [T, H]

        # router_logits: tuple of L tensors of shape [T, E] (or [B*T, E])
        T_doc = input_ids.shape[1]
        tk = np.zeros((T_doc, L, K), dtype=np.uint8)
        for l in range(L):
            rl = out.router_logits[l]
            if rl.dim() == 3:
                rl = rl[0]
            top_idx = torch.topk(rl, k=K, dim=-1).indices.to(torch.uint8).cpu().numpy()
            tk[:, l, :] = top_idx

        embeds_list.append(emb)
        h0_list.append(h0)
        hlast_list.append(hlast)
        topk_list.append(tk)
        doc_lens.append(T_doc)
        if (idx + 1) % 30 == 0:
            print(f"[train-trace] {idx+1}/{len(train_docs)} docs ({sum(doc_lens)} toks) in {time.time()-t0:.1f}s")

    return {
        "embed": embeds_list,
        "h0": h0_list,
        "hlast": hlast_list,
        "topk": topk_list,
        "doc_lens": doc_lens,
    }


@torch.no_grad()
def collect_autoregressive_traces(
    model,
    tokenizer,
    router_mods: list[tuple],
    docs: list[tuple[str, str]],
    device: torch.device,
    tag: str,
) -> list[dict]:
    """Collect genuine batch=1 KV-cache autoregressive decode traces + prefill traces + naive lookahead."""
    L = model.config.num_hidden_layers
    K = model.config.num_experts_per_tok
    H = model.config.hidden_size
    results = []
    t0 = time.time()

    for idx, (dom, text) in enumerate(docs):
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=PROMPT_LEN)
        prompt_ids = enc["input_ids"].to(model.device)
        if prompt_ids.shape[1] < 16:
            continue

        # 1. Prefill pass (separately tracked)
        out = model(
            input_ids=prompt_ids,
            use_cache=True,
            output_hidden_states=True,
            output_router_logits=True,
        )
        pkv = out.past_key_values
        T_pre = prompt_ids.shape[1]
        prefill_topk = np.zeros((T_pre, L, K), dtype=np.uint8)
        for l in range(L):
            rl = out.router_logits[l]
            if rl.dim() == 3:
                rl = rl[0]
            prefill_topk[:, l, :] = torch.topk(rl, k=K, dim=-1).indices.to(torch.uint8).cpu().numpy()

        # Sample first decode token deterministically (temp=0.7, top_p=0.9 to avoid base-model greedy loops)
        logit_dev = out.logits.device
        gen = torch.Generator(device=logit_dev)
        gen.manual_seed(20261204 + idx * 97)

        def sample_next(logits_1d: torch.Tensor, recent_ids: list[int]) -> torch.Tensor:
            logits = logits_1d.float().clone()
            # Mild repetition penalty 1.08 on last 32 tokens
            if recent_ids:
                uniq = list(set(recent_ids[-32:]))
                vals = logits[uniq]
                logits[uniq] = torch.where(vals > 0, vals / 1.08, vals * 1.08)
            logits = logits / 0.7
            probs = F.softmax(logits, dim=-1)
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sorted_probs, dim=-1)
            mask = cdf - sorted_probs > 0.90
            sorted_probs[mask] = 0.0
            sorted_probs /= sorted_probs.sum()
            choice = torch.multinomial(sorted_probs, num_samples=1, generator=gen)
            return sorted_idx[choice].view(1, 1).to(model.device)

        prev_hlast = out.hidden_states[-1][0, -1].to(torch.float16).cpu().numpy()
        recent_ids = prompt_ids[0].tolist()
        next_tok = sample_next(out.logits[0, -1], recent_ids)

        dec_embed = np.zeros((DECODE_LEN, H), dtype=np.float16)
        dec_h0 = np.zeros((DECODE_LEN, H), dtype=np.float16)
        dec_hlast_prev = np.zeros((DECODE_LEN, H), dtype=np.float16)
        dec_topk = np.zeros((DECODE_LEN, L, K), dtype=np.uint8)
        # Naive zero-training router lookahead:
        # (a) naive_1l[t, l] = topk of native router_l applied to hidden_states[l-1] (1 layer early!)
        # (b) naive_h0[t, l] = topk of native router_l applied to hidden_states[1] (h0, all layers early!)
        naive_1l_topk = np.zeros((DECODE_LEN, L, K), dtype=np.uint8)
        naive_h0_topk = np.zeros((DECODE_LEN, L, K), dtype=np.uint8)
        gen_toks = []

        for step in range(DECODE_LEN):
            tid = int(next_tok.item())
            gen_toks.append(tid)
            recent_ids.append(tid)
            dec_hlast_prev[step] = prev_hlast

            step_out = model(
                input_ids=next_tok,
                past_key_values=pkv,
                use_cache=True,
                output_hidden_states=True,
                output_router_logits=True,
            )
            pkv = step_out.past_key_values

            dec_embed[step] = step_out.hidden_states[0][0, 0].to(torch.float16).cpu().numpy()
            h0_vec = step_out.hidden_states[1][0, 0]  # [H]
            dec_h0[step] = h0_vec.to(torch.float16).cpu().numpy()
            prev_hlast = step_out.hidden_states[-1][0, 0].to(torch.float16).cpu().numpy()

            for l in range(L):
                rl = step_out.router_logits[l]
                if rl.dim() == 3:
                    rl = rl[0]
                dec_topk[step, l] = torch.topk(rl[0], k=K).indices.to(torch.uint8).cpu().numpy()

                # Naive lookahead (only valid for l >= 1), using layer's post_attention_layernorm + native gate
                if l >= 1:
                    ln_l, w_l = router_mods[l]
                    h_prev_l = step_out.hidden_states[l - 1][0, 0].to(w_l.device, dtype=w_l.dtype)
                    if ln_l is not None:
                        h_prev_l = ln_l(h_prev_l.unsqueeze(0)).squeeze(0)
                    logits_1l = F.linear(h_prev_l, w_l)
                    naive_1l_topk[step, l] = torch.topk(logits_1l, k=K).indices.to(torch.uint8).cpu().numpy()

                    h0_cast = h0_vec.to(w_l.device, dtype=w_l.dtype)
                    if ln_l is not None:
                        h0_cast = ln_l(h0_cast.unsqueeze(0)).squeeze(0)
                    logits_h0 = F.linear(h0_cast, w_l)
                    naive_h0_topk[step, l] = torch.topk(logits_h0, k=K).indices.to(torch.uint8).cpu().numpy()

            next_tok = sample_next(step_out.logits[0, -1], recent_ids)

        uniq_ratio = len(set(gen_toks)) / len(gen_toks)
        results.append({
            "domain": dom,
            "prefill_topk": prefill_topk,
            "embed": dec_embed,
            "h0": dec_h0,
            "hlast_prev": dec_hlast_prev,
            "topk": dec_topk,
            "naive_1l_topk": naive_1l_topk,
            "naive_h0_topk": naive_h0_topk,
            "uniq_tok_ratio": uniq_ratio,
        })
        if (idx + 1) % 4 == 0 or (idx + 1) == len(docs):
            print(f"[{tag}] {idx+1}/{len(docs)} docs ({dom}, uniq={uniq_ratio:.2f}) in {time.time()-t0:.1f}s")

    return results


def build_static_pin_and_markov(train_traces: dict, L=16, E=64):
    """Build non-neural train statistics: expert frequencies & Markov co-activation tables."""
    freq = np.zeros((L, E), dtype=np.int64)
    # Cross-layer transition counts: M_layer[l, prev_e, curr_e] for l=1..L-1
    m_layer = np.zeros((L, E, E), dtype=np.float32)
    # Cross-token transition counts: M_tok[l, prev_t_e, curr_t_e]
    m_tok = np.zeros((L, E, E), dtype=np.float32)

    for tk in train_traces["topk"]:  # [T, L, K]
        T_doc = tk.shape[0]
        for l in range(L):
            np.add.at(freq[l], tk[:, l, :].ravel(), 1)
        # Fast vectorized co-activation counts
        for l in range(1, L):
            prev_e = tk[:, l - 1, :]  # [T, K]
            curr_e = tk[:, l, :]      # [T, K]
            for a in range(prev_e.shape[1]):
                for b in range(curr_e.shape[1]):
                    np.add.at(m_layer[l], (prev_e[:, a], curr_e[:, b]), 1.0)
        for l in range(L):
            prev_e = tk[:-1, l, :]
            curr_e = tk[1:, l, :]
            for a in range(prev_e.shape[1]):
                for b in range(curr_e.shape[1]):
                    np.add.at(m_tok[l], (prev_e[:, a], curr_e[:, b]), 1.0)

    # Normalize rows
    m_layer = m_layer / np.maximum(1.0, m_layer.sum(axis=-1, keepdims=True))
    m_tok = m_tok / np.maximum(1.0, m_tok.sum(axis=-1, keepdims=True))
    return freq, m_layer, m_tok


def make_static_pin_set(freq: np.ndarray, pin_per_layer: int) -> set[tuple[int, int]]:
    pins = set()
    for l in range(freq.shape[0]):
        top_e = np.argsort(-freq[l])[:pin_per_layer]
        for e in top_e:
            pins.add((l, int(e)))
    return pins


def make_markov_schedule(doc: dict, m_layer: np.ndarray, m_tok: np.ndarray, k_pf: int = 8) -> dict:
    """Non-neural Markov prefetch: after layer l-1 -> prefetch top k_pf for layer l (and pre-layer-0 from t-1)."""
    tk = doc["topk"]
    T, L, K = tk.shape
    sched = {}
    for t in range(T):
        # Pre-layer-0: from previous token's experts, predict layers 0..15 of token t
        if t > 0:
            items = []
            for l in range(L):
                scores = m_tok[l, tk[t - 1, l]].mean(axis=0)
                top = np.argsort(-scores)[:k_pf]
                for e in top:
                    items.append((l, int(e)))
            sched[(t, -1)] = items
        # Also layer-by-layer cross-layer Markov refinement
        for l in range(L - 1):
            scores = m_layer[l + 1, tk[t, l]].mean(axis=0)
            top = np.argsort(-scores)[:k_pf]
            sched[(t, l)] = [(l + 1, int(e)) for e in top]
    return sched


def make_naive_router_schedule(doc: dict, mode: str = "h0", k_pf: int = 8) -> dict:
    """Zero-training native router lookahead schedule."""
    T, L, K = doc["topk"].shape
    sched = {}
    if mode == "h0":
        arr = doc["naive_h0_topk"]
        for t in range(T):
            sched[(t, 0)] = [(l, int(arr[t, l, k])) for l in range(1, L) for k in range(min(K, k_pf))]
    elif mode == "1layer":
        arr = doc["naive_1l_topk"]
        for t in range(T):
            for l in range(L - 1):
                sched[(t, l)] = [(l + 1, int(arr[t, l + 1, k])) for k in range(min(K, k_pf))]
    return sched


def make_oracle_prefetch_schedule(doc: dict, horizon_toks: int = 1) -> dict:
    """Oracle perfect prefetch knowing exact future experts."""
    tk = doc["topk"]
    T, L, K = tk.shape
    sched = {}
    for t in range(T):
        items = []
        # Current token layers 0..15 known right before layer 0 (or +1..horizon tokens ahead)
        for dt in range(horizon_toks):
            tt = t + dt
            if tt >= T:
                break
            for l in range(L):
                for k in range(K):
                    items.append((tt, l, int(tk[tt, l, k])))
        sched[(t, -1)] = items
    return sched


# ---------------- Stage 0B: Compact Neural Predictors ----------------

class CrossLayerH0Predictor(nn.Module):
    """P1: After layer 0, takes h0_out [B, H] -> predicts logits [B, 15, 64] for layers 1..15."""
    def __init__(self, hidden_size=2048, bottleneck=512, num_layers=15, num_experts=64):
        super().__init__()
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, num_layers * num_experts),
        )

    def forward(self, x):
        return self.net(x).view(-1, self.num_layers, self.num_experts)


class PreLayer0MTPPredictor(nn.Module):
    """P2/P3: Before layer 0, takes [h_last(t-1), embed(t)] -> predicts layers 0..15 for t, t+1, t+2."""
    def __init__(self, hidden_size=2048, bottleneck=512, num_layers=16, num_experts=64, horizons=3):
        super().__init__()
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.horizons = horizons
        self.in_norm_prev = nn.LayerNorm(hidden_size)
        self.in_norm_emb = nn.LayerNorm(hidden_size)
        self.trunk = nn.Sequential(
            nn.Linear(hidden_size * 2, bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, bottleneck),
            nn.SiLU(),
        )
        self.heads = nn.ModuleList([nn.Linear(bottleneck, num_layers * num_experts) for _ in range(horizons)])

    def forward(self, h_prev, emb):
        x = torch.cat([self.in_norm_prev(h_prev), self.in_norm_emb(emb)], dim=-1)
        z = self.trunk(x)
        # Returns list of [B, L, E] for dt = 0, 1, ..., horizons-1
        return [h(z).view(-1, self.num_layers, self.num_experts) for h in self.heads]


def build_train_tensors(train_traces: dict, L=16, E=64):
    """Pack per-document training tensors with strictly valid in-document temporal shifts (no cross-doc bleed!)."""
    h0_list, y_h0_list = [], []
    hp_list, emb_list, y0_list, y1_list, y2_list = [], [], [], [], []

    for emb, h0, hlast, tk in zip(
        train_traces["embed"], train_traces["h0"], train_traces["hlast"], train_traces["topk"]
    ):
        T = tk.shape[0]
        if T < 4:
            continue
        # Multi-hot targets [T, L, E]
        mh = np.zeros((T, L, E), dtype=np.float32)
        t_idx = np.arange(T)[:, None, None]
        l_idx = np.arange(L)[None, :, None]
        mh[t_idx, l_idx, tk] = 1.0

        # P1 samples: every token t -> layers 1..15
        h0_list.append(h0)
        y_h0_list.append(mh[:, 1:, :])

        # P2 samples: tokens t = 1 .. T-3 (need h_last[t-1], embed[t], targets t, t+1, t+2)
        hp_list.append(hlast[:-3])
        emb_list.append(emb[1:-2])
        y0_list.append(mh[1:-2])
        y1_list.append(mh[2:-1])
        y2_list.append(mh[3:])

    return {
        "h0": torch.from_numpy(np.concatenate(h0_list, axis=0)),          # fp16
        "y_h0": torch.from_numpy(np.concatenate(y_h0_list, axis=0)),      # fp32
        "hp": torch.from_numpy(np.concatenate(hp_list, axis=0)),          # fp16
        "emb": torch.from_numpy(np.concatenate(emb_list, axis=0)),        # fp16
        "y0": torch.from_numpy(np.concatenate(y0_list, axis=0)),          # fp32
        "y1": torch.from_numpy(np.concatenate(y1_list, axis=0)),          # fp32
        "y2": torch.from_numpy(np.concatenate(y2_list, axis=0)),          # fp32
    }


def train_p1(data: dict, seed: int, device: torch.device, epochs: int = 12, batch_size: int = 512) -> CrossLayerH0Predictor:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CrossLayerH0Predictor().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    N = data["h0"].shape[0]
    pos_weight = torch.tensor([7.0], device=device)  # 8/64 positive rate -> balance BCE
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(N)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            x = data["h0"][idx].to(device, dtype=torch.float32)
            y = data["y_h0"][idx].to(device)
            logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


def train_p2(data: dict, seed: int, device: torch.device, epochs: int = 12, batch_size: int = 512) -> PreLayer0MTPPredictor:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = PreLayer0MTPPredictor(horizons=3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    N = data["hp"].shape[0]
    pos_weight = torch.tensor([7.0], device=device)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(N)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            hp = data["hp"][idx].to(device, dtype=torch.float32)
            emb = data["emb"][idx].to(device, dtype=torch.float32)
            y0 = data["y0"][idx].to(device)
            y1 = data["y1"][idx].to(device)
            y2 = data["y2"][idx].to(device)
            o0, o1, o2 = model(hp, emb)
            loss = (
                F.binary_cross_entropy_with_logits(o0, y0, pos_weight=pos_weight)
                + 0.6 * F.binary_cross_entropy_with_logits(o1, y1, pos_weight=pos_weight)
                + 0.4 * F.binary_cross_entropy_with_logits(o2, y2, pos_weight=pos_weight)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


@torch.no_grad()
def predict_doc_p1(model: CrossLayerH0Predictor, doc: dict, device: torch.device) -> np.ndarray:
    x = torch.from_numpy(doc["h0"]).to(device, dtype=torch.float32)
    probs = torch.sigmoid(model(x)).cpu().numpy()  # [T, 15, 64]
    return probs


@torch.no_grad()
def predict_doc_p2(model: PreLayer0MTPPredictor, doc: dict, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hp = torch.from_numpy(doc["hlast_prev"]).to(device, dtype=torch.float32)
    emb = torch.from_numpy(doc["embed"]).to(device, dtype=torch.float32)
    o0, o1, o2 = model(hp, emb)
    return (
        torch.sigmoid(o0).cpu().numpy(),
        torch.sigmoid(o1).cpu().numpy(),
        torch.sigmoid(o2).cpu().numpy(),
    )


def probs_to_schedule_p1(probs: np.ndarray, tau: float, k_max: int) -> dict:
    """probs [T, 15, 64] for layers 1..15, issued after layer 0."""
    T, L_rem, E = probs.shape
    sched = {}
    for t in range(T):
        items = []
        for l_off in range(L_rem):
            l = l_off + 1
            p = probs[t, l_off]
            top = np.argsort(-p)[:k_max]
            for e in top:
                if p[e] >= tau:
                    items.append((l, int(e)))
        sched[(t, 0)] = items
    return sched


def probs_to_schedule_p2(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    tau0: float,
    k0: int,
    tau_mtp: float = 1.1,
    k_mtp: int = 0,
) -> dict:
    """Issued before layer 0: current token t (layers 0..15) + optional MTP (t+1, t+2)."""
    T, L, E = p0.shape
    sched = {}
    for t in range(T):
        items = []
        for l in range(L):
            top = np.argsort(-p0[t, l])[:k0]
            for e in top:
                if p0[t, l, e] >= tau0:
                    items.append((t, l, int(e)))
        if k_mtp > 0 and t + 1 < T:
            for l in range(L):
                top = np.argsort(-p1[t, l])[:k_mtp]
                for e in top:
                    if p1[t, l, e] >= tau_mtp:
                        items.append((t + 1, l, int(e)))
        if k_mtp > 0 and t + 2 < T:
            for l in range(L):
                top = np.argsort(-p2[t, l])[:max(1, k_mtp // 2)]
                for e in top:
                    if p2[t, l, e] >= tau_mtp:
                        items.append((t + 2, l, int(e)))
        sched[(t, -1)] = items
    return sched


def eval_docs(docs, cfg: SimConfig, policy: str, static_pin=None, sched_fn=None, evict_fn=None) -> tuple[list[dict], dict]:
    per_doc = []
    for d in docs:
        sched = sched_fn(d) if sched_fn is not None else None
        evict = evict_fn(d) if evict_fn is not None else None
        res = simulate_doc(
            d["topk"],
            cfg,
            policy=policy,
            static_pin_set=static_pin,
            prefetch_schedule=sched,
            evict_protect_scores=evict,
        )
        res["domain"] = d["domain"]
        per_doc.append(res)

    def agg(sub):
        keys = [
            "cache_hit_rate", "demand_miss_rate", "non_cache_miss_rate", "unhidden_miss_rate",
            "ontime_prefetch_rate", "late_prefetch_rate", "pf_precision", "pf_recall_on_misses",
            "ssd_mib_per_tok", "wasted_pf_mib_per_tok", "mean_stall_ms", "p95_stall_ms", "sim_tok_s",
        ]
        return {k: float(np.mean([r[k] for r in sub])) for k in keys}

    summary = {
        "all": agg(per_doc),
        "id": agg([r for r in per_doc if r["domain"] != "finance_ood"]),
        "ood": agg([r for r in per_doc if r["domain"] == "finance_ood"]) if any(r["domain"] == "finance_ood" for r in per_doc) else {},
        "by_domain": {
            dom: agg([r for r in per_doc if r["domain"] == dom])
            for dom in sorted({r["domain"] for r in per_doc})
        },
    }
    return per_doc, summary


def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
    print(f"[env] Device={device} ({gpu_name}, {vram_gb:.1f} GiB), torch={torch.__version__}")

    domains = load_domain_texts()
    train_docs, dev_docs, test_docs = split_domains(domains)

    print(f"[model] Loading {MODEL_ID} (trust_remote_code=False)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
    host_ram_gb = 12.0
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    host_ram_gb = int(line.split()[1]) / (1024**2)
                    break
    except Exception:
        pass
    print(f"[env] Host RAM={host_ram_gb:.1f} GiB")

    def _load_olmoe(dt, dmap, max_mem=None):
        kw = dict(device_map=dmap, low_cpu_mem_usage=True, trust_remote_code=False)
        if max_mem is not None:
            kw["max_memory"] = max_mem
        try:
            return AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dt, **kw)
        except TypeError:
            return AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dt, **kw)

    if vram_gb >= 18.0:
        model = _load_olmoe(torch.bfloat16, "cuda")
        load_mode = "bf16_cuda"
    else:
        cpu_cap = f"{max(6, int(host_ram_gb * 0.65))}GiB"
        model = _load_olmoe(torch.float16, "auto", max_mem={0: "13.2GiB", "cpu": cpu_cap})
        load_mode = f"fp16_auto_t4_cpu{cpu_cap}"
    model.eval()
    commit_hash = getattr(model.config, "_commit_hash", "unknown")
    print(f"[model] Loaded ({load_mode}), commit={commit_hash}, layers={model.config.num_hidden_layers}, experts={model.config.num_experts}, top_k={model.config.num_experts_per_tok}")

    router_mods = get_router_modules(model)

    print("[phase] Collecting train traces...")
    train_traces = collect_train_traces(model, tokenizer, train_docs, device)

    print("[phase] Collecting DEV autoregressive decode traces...")
    dev_traces = collect_autoregressive_traces(model, tokenizer, router_mods, dev_docs, device, tag="dev")

    print("[phase] Collecting TEST autoregressive decode traces (3 ID + 1 OOD)...")
    test_traces = collect_autoregressive_traces(model, tokenizer, router_mods, test_docs, device, tag="test")

    # Free OLMoE from GPU before Stage 0B predictor training!
    del model, router_mods
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    freq, m_layer, m_tok = build_static_pin_and_markov(train_traces)

    # ---- Tune LFU decay period & static pin count strictly on DEV ----
    best_decay, best_decay_miss = 32, 1.0
    for dp in [16, 32, 64]:
        cfg_d = SimConfig(cache_frac=0.20, pool_mode="per_layer", lfu_decay_period=dp, warmup_tokens=WARMUP_TOKS)
        _, s = eval_docs(dev_traces, cfg_d, policy="lfu_decay")
        if s["all"]["demand_miss_rate"] < best_decay_miss:
            best_decay_miss = s["all"]["demand_miss_rate"]
            best_decay = dp
    print(f"[dev-tune] Best LFU decay period: {best_decay} (dev miss={best_decay_miss:.4f})")

    static_pin_4 = make_static_pin_set(freq, pin_per_layer=4)

    # Hardware profiles to evaluate
    profiles = [
        ("cpu_970evo_20pct_perlayer", SimConfig(cache_frac=0.20, pool_mode="per_layer", layer_compute_ms=2.0, nvme_bw_mib_per_ms=2.861, lfu_decay_period=best_decay, warmup_tokens=WARMUP_TOKS, profile_name="cpu_970evo")),
        ("cpu_970evo_25pct_perlayer", SimConfig(cache_frac=0.25, pool_mode="per_layer", layer_compute_ms=2.0, nvme_bw_mib_per_ms=2.861, lfu_decay_period=best_decay, warmup_tokens=WARMUP_TOKS, profile_name="cpu_970evo")),
        ("cpu_970evo_20pct_global",   SimConfig(cache_frac=0.20, pool_mode="global",    layer_compute_ms=2.0, nvme_bw_mib_per_ms=2.861, lfu_decay_period=best_decay, warmup_tokens=WARMUP_TOKS, profile_name="cpu_970evo")),
        ("gpu_4070s_3gb_20pct",       SimConfig(cache_frac=0.20, pool_mode="per_layer", layer_compute_ms=0.25, nvme_bw_mib_per_ms=2.861, lfu_decay_period=best_decay, warmup_tokens=WARMUP_TOKS, profile_name="gpu_3gb")),
        ("gpu_4070s_7gb_20pct",       SimConfig(cache_frac=0.20, pool_mode="per_layer", layer_compute_ms=0.25, nvme_bw_mib_per_ms=6.676, lfu_decay_period=best_decay, warmup_tokens=WARMUP_TOKS, profile_name="gpu_7gb")),
    ]

    def cfg_with(cfg: SimConfig, **kw) -> SimConfig:
        d = {f: getattr(cfg, f) for f in SimConfig.__dataclass_fields__}
        d.update(kw)
        return SimConfig(**d)

    # ---- Stage 0A: Baselines + Oracle Ceilings ----
    print("\n=== STAGE 0A: Non-ML Baselines & Oracle Ceilings ===")
    stage0a = {}
    stage0a_per_doc = {}
    for pname, base_cfg in profiles:
        pf_cfg = cfg_with(base_cfg, staging_slots=16)  # 16 staging slots deducted from main RAM!
        res_map = {}
        doc_map = {}
        for name, c, pol, pin, sfn in [
            ("lru", base_cfg, "lru", None, None),
            ("lfu_decay", base_cfg, "lfu_decay", None, None),
            ("static_lfu", base_cfg, "static_lfu", static_pin_4, None),
            ("naive_router_1l", pf_cfg, "lfu_decay", None, lambda d: make_naive_router_schedule(d, "1layer", 8)),
            ("naive_router_h0", pf_cfg, "lfu_decay", None, lambda d: make_naive_router_schedule(d, "h0", 8)),
            ("markov_coact", pf_cfg, "lfu_decay", None, lambda d: make_markov_schedule(d, m_layer, m_tok, 6)),
            ("oracle_belady", base_cfg, "belady", None, None),
            ("oracle_pf_1tok", pf_cfg, "lfu_decay", None, lambda d: make_oracle_prefetch_schedule(d, 1)),
            ("oracle_pf_3tok_belady", pf_cfg, "belady", None, lambda d: make_oracle_prefetch_schedule(d, 3)),
        ]:
            pd, summ = eval_docs(test_traces, c, policy=pol, static_pin=pin, sched_fn=sfn)
            res_map[name] = summ
            doc_map[name] = pd
        stage0a[pname] = res_map
        stage0a_per_doc[pname] = doc_map

        # Headline print for this profile
        lfu_st = res_map["lfu_decay"]["all"]["mean_stall_ms"]
        opt_pf = res_map["oracle_pf_1tok"]["all"]["mean_stall_ms"]
        opt_bel = res_map["oracle_belady"]["all"]["mean_stall_ms"]
        print(
            f"[0A {pname}] LRU={res_map['lru']['all']['mean_stall_ms']:.2f}ms "
            f"LFU={lfu_st:.2f}ms (miss={res_map['lfu_decay']['all']['demand_miss_rate']:.3f}) "
            f"Naive1L={res_map['naive_router_1l']['all']['mean_stall_ms']:.2f}ms "
            f"Markov={res_map['markov_coact']['all']['mean_stall_ms']:.2f}ms "
            f"| Belady={opt_bel:.2f}ms OraclePF1={opt_pf:.2f}ms OraclePF3+Bel={res_map['oracle_pf_3tok_belady']['all']['mean_stall_ms']:.2f}ms"
        )

    # Also measure raw routing predictability & prefill baseline on test
    prefill_cfg = SimConfig(cache_frac=0.20, pool_mode="per_layer", warmup_tokens=0, lfu_decay_period=best_decay)
    prefill_lfu = float(np.mean([simulate_doc(d["prefill_topk"], prefill_cfg, policy="lfu_decay")["demand_miss_rate"] for d in test_traces]))

    # ---- Stage 0B: Train Small Neural Predictors (2 seeds) ----
    print("\n=== STAGE 0B: Training Small Neural Predictors (2 seeds) ===")
    train_tensors = build_train_tensors(train_traces)
    print(f"[0B] Train samples: P1={train_tensors['h0'].shape[0]}, P2={train_tensors['hp'].shape[0]}")

    # Exact parameter counts & RAM slot deductions (1 expert Q4_K = 3.5 MiB)
    p1_params = sum(p.numel() for p in CrossLayerH0Predictor().parameters())
    p2_params = sum(p.numel() for p in PreLayer0MTPPredictor(horizons=3).parameters())
    # In INT8 (1 byte/param): P1 ~ 1.8 MiB -> 1 slot; P2 ~ 5.0 MiB -> 2 slots (conservative FP16: P1=2, P2=3 slots!)
    p1_deduct_slots = max(1, int(np.ceil((p1_params * 2 / (1024**2)) / 3.5)))  # FP16 conservative!
    p2_deduct_slots = max(2, int(np.ceil((p2_params * 2 / (1024**2)) / 3.5)))  # FP16 conservative!
    # OLMoE active params/tok ~ 1.3B -> 2.6 GFLOPs/tok; predictor FLOPs = 2 * params
    p1_flops_pct = 100.0 * p1_params / 1.3e9
    p2_flops_pct = 100.0 * p2_params / 1.3e9
    print(f"[0B] P1 params={p1_params/1e6:.2f}M ({p1_flops_pct:.2f}% active FLOPs, deduct {p1_deduct_slots} FP16 slots)")
    print(f"[0B] P2 params={p2_params/1e6:.2f}M ({p2_flops_pct:.2f}% active FLOPs, deduct {p2_deduct_slots} FP16 slots)")

    stage0b = {"seeds": {}, "meta": {
        "p1_params": p1_params, "p2_params": p2_params,
        "p1_deduct_slots_fp16": p1_deduct_slots, "p2_deduct_slots_fp16": p2_deduct_slots,
        "p1_flops_pct": p1_flops_pct, "p2_flops_pct": p2_flops_pct,
    }}

    for seed in SEEDS:
        ts = time.time()
        m_p1 = train_p1(train_tensors, seed=seed, device=device)
        m_p2 = train_p2(train_tensors, seed=seed, device=device)
        print(f"[0B seed={seed}] Trained P1 & P2 in {time.time()-ts:.1f}s")

        # Raw Top-8 Recall / Precision metrics on DEV and TEST (ID vs OOD)
        dev_p1_probs = [predict_doc_p1(m_p1, d, device) for d in dev_traces]
        dev_p2_probs = [predict_doc_p2(m_p2, d, device) for d in dev_traces]
        test_p1_probs = [predict_doc_p1(m_p1, d, device) for d in test_traces]
        test_p2_probs = [predict_doc_p2(m_p2, d, device) for d in test_traces]

        def raw_top8_recall(docs, p1_list, p2_list):
            rec_p1, rec_p2_t0, rec_p2_t1, rec_p2_t2 = [], [], [], []
            rec_naive_h0, rec_naive_1l = [], []
            for d, pr1, (pr2_0, pr2_1, pr2_2) in zip(docs, p1_list, p2_list):
                tk = d["topk"]
                T = tk.shape[0]
                # P1: layers 1..15
                pred1 = np.argsort(-pr1, axis=-1)[:, :, :8]
                hits = sum(len(set(pred1[t, l]) & set(tk[t, l + 1])) for t in range(WARMUP_TOKS, T) for l in range(15))
                rec_p1.append(hits / ((T - WARMUP_TOKS) * 15 * 8))

                # P2 t=0 (all 16 layers), t+1, t+2
                pred2_0 = np.argsort(-pr2_0, axis=-1)[:, :, :8]
                hits0 = sum(len(set(pred2_0[t, l]) & set(tk[t, l])) for t in range(WARMUP_TOKS, T) for l in range(16))
                rec_p2_t0.append(hits0 / ((T - WARMUP_TOKS) * 16 * 8))

                pred2_1 = np.argsort(-pr2_1, axis=-1)[:, :, :8]
                hits1 = sum(len(set(pred2_1[t, l]) & set(tk[t + 1, l])) for t in range(WARMUP_TOKS, T - 1) for l in range(16))
                rec_p2_t1.append(hits1 / ((T - 1 - WARMUP_TOKS) * 16 * 8))

                pred2_2 = np.argsort(-pr2_2, axis=-1)[:, :, :8]
                hits2 = sum(len(set(pred2_2[t, l]) & set(tk[t + 2, l])) for t in range(WARMUP_TOKS, T - 2) for l in range(16))
                rec_p2_t2.append(hits2 / ((T - 2 - WARMUP_TOKS) * 16 * 8))

                # Naive controls
                nh0 = d["naive_h0_topk"]
                n1l = d["naive_1l_topk"]
                hn0 = sum(len(set(nh0[t, l]) & set(tk[t, l])) for t in range(WARMUP_TOKS, T) for l in range(1, 16))
                hn1 = sum(len(set(n1l[t, l]) & set(tk[t, l])) for t in range(WARMUP_TOKS, T) for l in range(1, 16))
                rec_naive_h0.append(hn0 / ((T - WARMUP_TOKS) * 15 * 8))
                rec_naive_1l.append(hn1 / ((T - WARMUP_TOKS) * 15 * 8))
            return {
                "p1_h0_top8_recall": float(np.mean(rec_p1)),
                "p2_t0_top8_recall": float(np.mean(rec_p2_t0)),
                "p2_t1_top8_recall": float(np.mean(rec_p2_t1)),
                "p2_t2_top8_recall": float(np.mean(rec_p2_t2)),
                "naive_h0_top8_recall": float(np.mean(rec_naive_h0)),
                "naive_1l_top8_recall": float(np.mean(rec_naive_1l)),
            }

        id_idx = [i for i, d in enumerate(test_traces) if d["domain"] != "finance_ood"]
        ood_idx = [i for i, d in enumerate(test_traces) if d["domain"] == "finance_ood"]
        rec_id = raw_top8_recall([test_traces[i] for i in id_idx], [test_p1_probs[i] for i in id_idx], [test_p2_probs[i] for i in id_idx])
        rec_ood = raw_top8_recall([test_traces[i] for i in ood_idx], [test_p1_probs[i] for i in ood_idx], [test_p2_probs[i] for i in ood_idx])
        print(f"[0B seed={seed}] Raw Top-8 Recall ID : P1={rec_id['p1_h0_top8_recall']:.3f}, P2_t0={rec_id['p2_t0_top8_recall']:.3f}, P2_t1={rec_id['p2_t1_top8_recall']:.3f}, P2_t2={rec_id['p2_t2_top8_recall']:.3f} | Naive1L={rec_id['naive_1l_top8_recall']:.3f}, NaiveH0={rec_id['naive_h0_top8_recall']:.3f}")
        print(f"[0B seed={seed}] Raw Top-8 Recall OOD: P1={rec_ood['p1_h0_top8_recall']:.3f}, P2_t0={rec_ood['p2_t0_top8_recall']:.3f}, P2_t1={rec_ood['p2_t1_top8_recall']:.3f}, P2_t2={rec_ood['p2_t2_top8_recall']:.3f} | Naive1L={rec_ood['naive_1l_top8_recall']:.3f}, NaiveH0={rec_ood['naive_h0_top8_recall']:.3f}")

        # Tune prefetch thresholds strictly on DEV (minimizing stall subject to RA <= 1.10x LFU)
        dev_cfg_base = SimConfig(cache_frac=0.20, pool_mode="per_layer", layer_compute_ms=2.0, nvme_bw_mib_per_ms=2.861, lfu_decay_period=best_decay, warmup_tokens=WARMUP_TOKS)
        _, dev_lfu_s = eval_docs(dev_traces, dev_cfg_base, policy="lfu_decay")
        dev_lfu_mib = dev_lfu_s["all"]["ssd_mib_per_tok"]

        best_p1_hp = (0.55, 8)
        best_p1_stall = 1e9
        for tau in [0.40, 0.50, 0.60, 0.70]:
            for km in [4, 8]:
                c_try = cfg_with(dev_cfg_base, staging_slots=16, deduct_predictor_slots=p1_deduct_slots)
                m_map = {id(d): pr for d, pr in zip(dev_traces, dev_p1_probs)}
                _, s = eval_docs(dev_traces, c_try, policy="lfu_decay", sched_fn=lambda d: probs_to_schedule_p1(m_map[id(d)], tau, km))
                if s["all"]["ssd_mib_per_tok"] <= 1.10 * dev_lfu_mib and s["all"]["mean_stall_ms"] < best_p1_stall:
                    best_p1_stall = s["all"]["mean_stall_ms"]
                    best_p1_hp = (tau, km)

        best_p2_hp = (0.55, 8, 0.70, 4)
        best_p2_stall = 1e9
        for tau0 in [0.45, 0.55, 0.65, 0.75]:
            for tau_m in [0.65, 0.75, 0.85, 1.1]:  # 1.1 disables MTP
                km_m = 0 if tau_m > 1.0 else 4
                c_try = cfg_with(dev_cfg_base, staging_slots=16, deduct_predictor_slots=p2_deduct_slots)
                m_map = {id(d): pr for d, pr in zip(dev_traces, dev_p2_probs)}
                _, s = eval_docs(dev_traces, c_try, policy="lfu_decay", sched_fn=lambda d: probs_to_schedule_p2(*m_map[id(d)], tau0=tau0, k0=8, tau_mtp=tau_m, k_mtp=km_m))
                if s["all"]["ssd_mib_per_tok"] <= 1.10 * dev_lfu_mib and s["all"]["mean_stall_ms"] < best_p2_stall:
                    best_p2_stall = s["all"]["mean_stall_ms"]
                    best_p2_hp = (tau0, 8, tau_m, km_m)

        print(f"[0B seed={seed}] Dev-tuned P1={best_p1_hp} (dev_stall={best_p1_stall:.2f}ms), P2={best_p2_hp} (dev_stall={best_p2_stall:.2f}ms, dev_LFU={dev_lfu_s['all']['mean_stall_ms']:.2f}ms)")

        # Evaluate ALL neural ablations on TEST across all profiles
        p1_map = {id(d): pr for d, pr in zip(test_traces, test_p1_probs)}
        p2_map = {id(d): pr for d, pr in zip(test_traces, test_p2_probs)}

        seed_profiles = {}
        seed_cis = {}
        for pname, base_cfg in profiles:
            c_p1 = cfg_with(base_cfg, staging_slots=16, deduct_predictor_slots=p1_deduct_slots)
            c_p2 = cfg_with(base_cfg, staging_slots=16, deduct_predictor_slots=p2_deduct_slots)
            c_p2_nostg = cfg_with(base_cfg, staging_slots=0, use_staging_buffer=False, deduct_predictor_slots=p2_deduct_slots)
            c_evict_only = cfg_with(base_cfg, staging_slots=0, deduct_predictor_slots=p2_deduct_slots)

            tau1, k1 = best_p1_hp
            tau0, k0, taum, km = best_p2_hp

            def evict_score_fn(d):
                _, pr1, pr2 = p2_map[id(d)]
                return 0.65 * pr1 + 0.35 * pr2

            arms = {}
            arms_pd = {}
            for aname, acfg, apol, sfn, efn in [
                ("p1_crosslayer_h0", c_p1, "lfu_decay", lambda d: probs_to_schedule_p1(p1_map[id(d)], tau1, k1), None),
                ("p2_pre0_curr_only", c_p2, "lfu_decay", lambda d: probs_to_schedule_p2(*p2_map[id(d)], tau0=tau0, k0=k0, tau_mtp=1.1, k_mtp=0), None),
                ("p2_pre0_plus_mtp", c_p2, "lfu_decay", lambda d: probs_to_schedule_p2(*p2_map[id(d)], tau0=tau0, k0=k0, tau_mtp=min(0.70, taum), k_mtp=4), None),
                ("p3_evict_only", c_evict_only, "pred_evict_lfu", None, evict_score_fn),
                ("p3_full_navigator", c_p2, "pred_evict_lfu", lambda d: probs_to_schedule_p2(*p2_map[id(d)], tau0=tau0, k0=k0, tau_mtp=taum, k_mtp=km), evict_score_fn),
                ("p3_no_staging_pollution", c_p2_nostg, "pred_evict_lfu", lambda d: probs_to_schedule_p2(*p2_map[id(d)], tau0=tau0, k0=k0, tau_mtp=taum, k_mtp=km), evict_score_fn),
            ]:
                pd, summ = eval_docs(test_traces, acfg, policy=apol, sched_fn=sfn, evict_fn=efn)
                arms[aname] = summ
                arms_pd[aname] = pd

            seed_profiles[pname] = arms

            # Find best non-ML baseline on this profile by mean_stall_ms
            non_ml_names = ["lru", "lfu_decay", "static_lfu", "naive_router_1l", "naive_router_h0", "markov_coact"]
            best_non_ml = min(non_ml_names, key=lambda n: stage0a[pname][n]["all"]["mean_stall_ms"])
            base_stalls = [r["mean_stall_ms"] for r in stage0a_per_doc[pname][best_non_ml]]
            base_stalls_ood = [r["mean_stall_ms"] for r in stage0a_per_doc[pname][best_non_ml] if r["domain"] == "finance_ood"]
            lfu_mib_all = stage0a[pname]["lfu_decay"]["all"]["ssd_mib_per_tok"]

            cis_p = {"best_non_ml": best_non_ml}
            for aname in ["p1_crosslayer_h0", "p2_pre0_curr_only", "p2_pre0_plus_mtp", "p3_evict_only", "p3_full_navigator"]:
                st_all = [r["mean_stall_ms"] for r in arms_pd[aname]]
                st_ood = [r["mean_stall_ms"] for r in arms_pd[aname] if r["domain"] == "finance_ood"]
                ci_all = paired_bootstrap_ci(base_stalls, st_all)
                ci_ood = paired_bootstrap_ci(base_stalls_ood, st_ood)
                ra = arms[aname]["all"]["ssd_mib_per_tok"] / max(1e-9, lfu_mib_all)
                cis_p[aname] = {
                    "stall_vs_best_non_ml_all": ci_all,
                    "stall_vs_best_non_ml_ood": ci_ood,
                    "read_amp_vs_lfu": ra,
                }
            seed_cis[pname] = cis_p

            # Print summary line for headline profile
            if "cpu_970evo_20pct_perlayer" in pname or "gpu_4070s_3gb" in pname:
                best_arm = min(["p1_crosslayer_h0", "p2_pre0_curr_only", "p2_pre0_plus_mtp", "p3_full_navigator"], key=lambda a: arms[a]["all"]["mean_stall_ms"])
                cinfo = cis_p[best_arm]
                print(
                    f"[0B seed={seed} {pname}] best_non_ml={best_non_ml}({stage0a[pname][best_non_ml]['all']['mean_stall_ms']:.2f}ms) "
                    f"vs {best_arm}({arms[best_arm]['all']['mean_stall_ms']:.2f}ms): "
                    f"rel={cinfo['stall_vs_best_non_ml_all']['rel_reduction']*100:+.1f}% CI95={[round(x*100,1) for x in cinfo['stall_vs_best_non_ml_all']['rel_ci95']]}, "
                    f"OOD={cinfo['stall_vs_best_non_ml_ood']['rel_reduction']*100:+.1f}%, RA={cinfo['read_amp_vs_lfu']:.3f}x"
                )

        stage0b["seeds"][str(seed)] = {
            "raw_recall_id": rec_id,
            "raw_recall_ood": rec_ood,
            "dev_hp_p1": best_p1_hp,
            "dev_hp_p2": best_p2_hp,
            "profiles": seed_profiles,
            "paired_ci": seed_cis,
        }

    out = {
        "meta": {
            "model_id": MODEL_ID,
            "commit_hash": commit_hash,
            "load_mode": load_mode,
            "gpu_name": gpu_name,
            "vram_gb": round(vram_gb, 2),
            "elapsed_sec": round(time.time() - t_start, 1),
            "train_docs": len(train_docs),
            "train_tokens": int(sum(train_traces["doc_lens"])),
            "dev_docs": len(dev_traces),
            "test_docs": len(test_traces),
            "prompt_len": PROMPT_LEN,
            "decode_len": DECODE_LEN,
            "warmup_tokens": WARMUP_TOKS,
            "best_lfu_decay_period": best_decay,
            "prefill_lfu_miss_rate_20pct": prefill_lfu,
            "mean_test_uniq_tok_ratio": float(np.mean([d["uniq_tok_ratio"] for d in test_traces])),
        },
        "stage0a": stage0a,
        "stage0b": stage0b,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved full results to {OUT_JSON} in {out['meta']['elapsed_sec']}s")


if __name__ == "__main__":
    main()
