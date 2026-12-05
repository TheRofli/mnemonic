"""Colab A100 40GB Experiment: Qwen3.6-35B-A3B-FP8 Autoregressive Traces + Fixed KEEP / AdapSkip Quality Eval.

Loads Qwen/Qwen3.6-35B-A3B-FP8 text-only (40 layers, 256 experts + 1 shared, top-8, hybrid Gated DeltaNet + Gated Attention)
100% resident in A100 40GB VRAM (~35.5 GB) via exact block-128x128 FP8 on-the-fly batched expert dequantization (zero CPU offload!).

Outputs:
- /content/qwen36_traces.npz: dev (12) + test (32 incl. 8 Finance OOD) autoregressive decode traces
  (topk, topw, naive_1l_topk, naive_05l_topk, prefill_topk)
- /content/qwen36_summary.json: sanity check, raw Naive1L/Naive0.5L recall (by layer & attn type),
  and real Qwen3.6 ΔPPL for FIXED KEEP (50%/37.5%/25%) and AdapSkip (top-6/5/4 of 8).
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.activations import ACT2FN
from transformers.integrations.finegrained_fp8 import _dequantize_fp8_weight
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeTextModel,
    Qwen3_5MoeTextRotaryEmbedding,
)

MODEL_ID = "Qwen/Qwen3.6-35B-A3B-FP8"
OUT_TRACES = Path("/content/qwen36_traces.npz")
OUT_JSON = Path("/content/qwen36_summary.json")

DEV_DOCS_PER_DOMAIN = 4     # 3 ID * 4 = 12 dev docs
TEST_DOCS_PER_DOMAIN = 8    # 3 ID * 8 + 8 OOD Finance = 32 test docs
TRAIN_SKIP = 40             # Match exact OLMoE split indices (dev=[40:44], test=[44:52])!
PROMPT_LEN = 128
DECODE_LEN = 256
WARMUP_TOKS = 64


def doc_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8", errors="ignore")).hexdigest()


def load_domain_texts() -> dict[str, list[str]]:
    domains: dict[str, list[str]] = {}

    def collect_unique(iterable, min_chars=500, target=60):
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

    print("[data] Loading Salesforce/wikitext...", flush=True)
    articles = []
    ds_wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    buf = []
    for row in ds_wiki:
        line = row["text"].strip()
        if line.startswith("= ") and line.endswith(" =") and buf:
            joined = "\n".join(buf)
            if len(joined) >= 800:
                articles.append(joined)
            buf = [line]
            if len(articles) >= 120:
                break
        elif line:
            buf.append(line)
    domains["wiki"] = collect_unique(articles, min_chars=700, target=60)

    print("[data] Loading openai/gsm8k...", flush=True)
    ds_math = load_dataset("openai/gsm8k", "main", split="train")
    math_texts = [f"Math Problem:\n{r['question']}\n\nStep-by-step Solution:\n{r['answer']}" for r in ds_math]
    math_docs = [f"{math_texts[i]}\n\n{math_texts[i+1]}" for i in range(0, min(300, len(math_texts) - 1), 2)]
    domains["math"] = collect_unique(math_docs, min_chars=500, target=60)

    print("[data] Loading Python code...", flush=True)
    code_texts = []
    ds_c = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
    for idx, r in enumerate(ds_c):
        code_texts.append(f"# Task: {r.get('instruction','')}\n{r.get('output','')}")
        if idx >= 300:
            break
    domains["code"] = collect_unique(code_texts, min_chars=500, target=60)

    print("[data] Loading Finance OOD...", flush=True)
    fin_texts = []
    ds_f = load_dataset("gbharti/finance-alpaca", split="train", streaming=True)
    for idx, r in enumerate(ds_f):
        fin_texts.append(f"Financial Question: {r.get('instruction','')}\n{r.get('input','')}\nAnswer: {r.get('output','')}")
        if idx >= 200:
            break
    domains["finance_ood"] = collect_unique(fin_texts, min_chars=450, target=20)
    return domains


def split_domains(domains: dict[str, list[str]]):
    dev_docs, test_docs = [], []
    for dom in ["wiki", "math", "code"]:
        docs = domains[dom]
        dev_docs.extend((dom, d) for d in docs[TRAIN_SKIP : TRAIN_SKIP + DEV_DOCS_PER_DOMAIN])
        test_docs.extend((dom, d) for d in docs[TRAIN_SKIP + DEV_DOCS_PER_DOMAIN : TRAIN_SKIP + DEV_DOCS_PER_DOMAIN + TEST_DOCS_PER_DOMAIN])
    for d in domains["finance_ood"][:TEST_DOCS_PER_DOMAIN]:
        test_docs.append(("finance_ood", d))
    h_dv = {doc_hash(d) for _, d in dev_docs}
    h_te = {doc_hash(d) for _, d in test_docs}
    assert len(h_dv & h_te) == 0, "LEAK between dev and test!"
    print(f"[split] Verified ZERO overlap: dev={len(dev_docs)}, test={len(test_docs)}", flush=True)
    return dev_docs, test_docs


class FP8OnTheFlyExperts(nn.Module):
    """Stores 256 MoE experts natively in FP8 e4m3fn + 128x128 float32 block scales on A100 40GB.
    Dequantizes ONLY active experts on the fly (zero extra VRAM, exact Qwen FP8 math!).
    """

    def __init__(self, num_experts: int, hidden_dim: int, inter_dim: int, act_name: str, device: torch.device):
        super().__init__()
        assert inter_dim % 128 == 0 and hidden_dim % 128 == 0
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.inter_dim = inter_dim
        self.act_fn = ACT2FN[act_name]

        self.register_buffer("gate_up_proj", torch.empty((num_experts, 2 * inter_dim, hidden_dim), dtype=torch.float8_e4m3fn, device=device))
        self.register_buffer("gate_up_scale", torch.empty((num_experts, (2 * inter_dim) // 128, hidden_dim // 128), dtype=torch.float32, device=device))
        self.register_buffer("down_proj", torch.empty((num_experts, hidden_dim, inter_dim), dtype=torch.float8_e4m3fn, device=device))
        self.register_buffer("down_scale", torch.empty((num_experts, hidden_dim // 128, inter_dim // 128), dtype=torch.float32, device=device))

    @staticmethod
    def _deq_block128(w_fp8: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        # w_fp8: [..., R, C], scale: [..., R//128, C//128]
        *lead, R, C = w_fp8.shape
        w = w_fp8.to(out_dtype).view(*lead, R // 128, 128, C // 128, 128)
        s = scale.to(out_dtype).view(*lead, R // 128, 1, C // 128, 1)
        return (w * s).reshape(*lead, R, C)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        # hidden_states: [N, H], top_k_index: [N, K], top_k_weights: [N, K]
        N, H = hidden_states.shape
        dt = hidden_states.dtype

        if N == 1:
            # Ultra-fast batched path for autoregressive batch=1 decode (ZERO Python loop!)
            ids = top_k_index[0]  # [K]
            w_gu = self._deq_block128(self.gate_up_proj[ids], self.gate_up_scale[ids], dt)  # [K, 2I, H]
            gu = torch.bmm(hidden_states.expand(ids.shape[0], 1, H), w_gu.transpose(1, 2)).squeeze(1)  # [K, 2I]
            g, u = gu.chunk(2, dim=-1)
            mid = (self.act_fn(g) * u).unsqueeze(1)  # [K, 1, I]
            w_dn = self._deq_block128(self.down_proj[ids], self.down_scale[ids], dt)  # [K, H, I]
            out = torch.bmm(mid, w_dn.transpose(1, 2)).squeeze(1)  # [K, H]
            return (out * top_k_weights[0].unsqueeze(-1).to(dt)).sum(dim=0, keepdim=True)

        # Prefill / eval sequence path (N > 1): iterate only over active experts
        final_out = torch.zeros_like(hidden_states)
        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)  # [E, K, N]
        active_ids = torch.nonzero(expert_mask.sum(dim=(-1, -2)) > 0, as_tuple=False).squeeze(-1)
        for e_t in active_ids:
            e = int(e_t.item())
            k_pos, tok_idx = torch.where(expert_mask[e])
            x = hidden_states[tok_idx]
            w_gu = self._deq_block128(self.gate_up_proj[e], self.gate_up_scale[e], dt)
            g, u = F.linear(x, w_gu).chunk(2, dim=-1)
            mid = self.act_fn(g) * u
            w_dn = self._deq_block128(self.down_proj[e], self.down_scale[e], dt)
            y = F.linear(mid, w_dn) * top_k_weights[tok_idx, k_pos, None].to(dt)
            final_out.index_add_(0, tok_idx, y)
        return final_out


def load_qwen36_text_fp8_on_a100(device: torch.device):
    t0 = time.time()
    cfg = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=False)
    tcfg = cfg.text_config
    L, E, H, I = tcfg.num_hidden_layers, tcfg.num_experts, tcfg.hidden_size, tcfg.moe_intermediate_size

    # Fetch index JSON and determine ONLY text shards (skip purely visual/mtp shards!)
    idx_path = hf_hub_download(MODEL_ID, "model.safetensors.index.json")
    wmap = json.loads(Path(idx_path).read_text(encoding="utf-8"))["weight_map"]
    needed_shards = sorted({
        fname for k, fname in wmap.items()
        if k.startswith("model.language_model.") or k == "lm_head.weight"
    })
    print(f"[load] Need {len(needed_shards)}/{len(set(wmap.values()))} safetensors shards for text-only Qwen3.6...", flush=True)

    # Instantiate text model skeleton on meta, replace experts FIRST before materializing on GPU!
    with torch.device("meta"):
        text_model = Qwen3_5MoeTextModel(tcfg)
        lm_head = nn.Linear(H, tcfg.vocab_size, bias=False)

    # Detach meta FP32 experts BEFORE to_empty() so we don't allocate 128 GiB of FP32 experts!
    for l in range(L):
        text_model.layers[l].mlp.experts = nn.Identity()

    # Materialize ONLY non-expert params directly in bf16 (~3.5 GiB) on GPU (avoid FP32 peak!)
    text_model.to_empty(device="cpu")
    lm_head.to_empty(device="cpu")
    text_model.to(device=device, dtype=torch.bfloat16)
    lm_head.to(device=device, dtype=torch.bfloat16)

    # Re-initialize rotary_emb buffers properly on GPU
    text_model.rotary_emb = Qwen3_5MoeTextRotaryEmbedding(config=tcfg).to(device)

    # Now attach compact FP8OnTheFlyExperts (30.0 GiB FP8 + 8 MiB scales directly on GPU -> ~33.5 GiB total!)
    for l in range(L):
        text_model.layers[l].mlp.experts = FP8OnTheFlyExperts(E, H, I, tcfg.hidden_act, device)
    torch.cuda.empty_cache()

    param_dict = dict(text_model.named_parameters())
    param_dict["lm_head.weight"] = lm_head.weight
    loaded_regular = set()
    expert_loaded_cnt = 0
    exp_re = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$")

    # Download & stream shards sequentially (using HF cache)
    from concurrent.futures import ThreadPoolExecutor

    def dl_shard(fname):
        return fname, hf_hub_download(MODEL_ID, fname)

    print("[load] Downloading shards (8 threads)...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        shard_paths = list(pool.map(dl_shard, needed_shards))
    print(f"[load] Shards ready in {time.time()-t0:.1f}s. Streaming into A100 VRAM...", flush=True)

    t_load = time.time()
    for si, (fname, fpath) in enumerate(shard_paths):
        with safe_open(fpath, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for k in sorted(keys):
                if k.startswith("model.visual.") or k.startswith("mtp."):
                    continue
                if k.endswith(".weight_scale_inv"):
                    # Handled together with its paired .weight
                    continue

                m_exp = exp_re.match(k)
                if m_exp:
                    l_i, e_i, proj, _ = int(m_exp.group(1)), int(m_exp.group(2)), m_exp.group(3), m_exp.group(4)
                    w = f.get_tensor(k)
                    sk = k + "_scale_inv"
                    s = f.get_tensor(sk)
                    ex_mod = text_model.layers[l_i].mlp.experts
                    if proj == "gate_proj":
                        ex_mod.gate_up_proj[e_i, :I, :].copy_(w, non_blocking=True)
                        ex_mod.gate_up_scale[e_i, : I // 128, :].copy_(s, non_blocking=True)
                    elif proj == "up_proj":
                        ex_mod.gate_up_proj[e_i, I:, :].copy_(w, non_blocking=True)
                        ex_mod.gate_up_scale[e_i, I // 128 :, :].copy_(s, non_blocking=True)
                    else:
                        ex_mod.down_proj[e_i].copy_(w, non_blocking=True)
                        ex_mod.down_scale[e_i].copy_(s, non_blocking=True)
                    expert_loaded_cnt += 1
                    continue

                # Regular non-expert parameter
                pname = "lm_head.weight" if k == "lm_head.weight" else k[len("model.language_model."):]
                assert pname in param_dict, f"Unexpected key {k} -> {pname}"
                t = f.get_tensor(k)
                sk = k + "_scale_inv"
                if sk in keys:
                    s = f.get_tensor(sk)
                    t = _dequantize_fp8_weight(t.to(device), s.to(device), [128, 128], torch.bfloat16)
                else:
                    # Keep native float32 for A_log / dt_bias if stored in float32, else bf16
                    target_dt = torch.float32 if t.dtype == torch.float32 else torch.bfloat16
                    t = t.to(device=device, dtype=target_dt)
                param_dict[pname].data = t
                loaded_regular.add(pname)
        if (si + 1) % 10 == 0 or (si + 1) == len(shard_paths):
            vram = torch.cuda.memory_allocated() / 1e9
            print(f"  [shard {si+1}/{len(shard_paths)}] VRAM={vram:.2f} GB ({time.time()-t_load:.1f}s)", flush=True)

    # Strict 100% weight verification!
    expected_reg = set(param_dict.keys())
    missing_reg = expected_reg - loaded_regular
    assert len(missing_reg) == 0, f"MISSING regular params: {missing_reg}"
    expected_exp = L * E * 3
    assert expert_loaded_cnt == expected_exp, f"Expert mismatch: {expert_loaded_cnt} != {expected_exp}"
    for bname, buf in text_model.named_buffers():
        assert buf.device.type == "cuda", f"Buffer {bname} not on CUDA!"

    text_model.eval()
    lm_head.eval()
    vram_gb = torch.cuda.memory_allocated() / 1e9
    print(f"[load] VERIFIED 100% loaded ({len(loaded_regular)} reg params + {expert_loaded_cnt} FP8 expert mats), VRAM={vram_gb:.2f} GB in {time.time()-t0:.1f}s!", flush=True)
    return text_model, lm_head, tcfg


@torch.no_grad()
def sanity_check_generation(text_model, lm_head, tokenizer, device):
    prompts = ["The capital of France is", "Question: What is 17 * 23? Answer briefly:"]
    outs = {}
    for pr in prompts:
        ids = tokenizer(pr, return_tensors="pt")["input_ids"].to(device)
        out = text_model(input_ids=ids, use_cache=True)
        cache = out.cache
        next_tok = lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1)
        gen = [int(next_tok.item())]
        for _ in range(24):
            step = text_model(input_ids=next_tok, cache=cache, use_cache=True)
            cache = step.cache
            next_tok = lm_head(step.last_hidden_state[:, -1:, :]).argmax(dim=-1)
            gen.append(int(next_tok.item()))
        txt = tokenizer.decode(gen, skip_special_tokens=True)
        outs[pr] = txt
        print(f"[sanity] '{pr}' -> {txt!r}", flush=True)
    return outs


@torch.no_grad()
def collect_autoregressive_traces(text_model, lm_head, tokenizer, tcfg, docs, device, tag: str):
    L, K = tcfg.num_hidden_layers, tcfg.num_experts_per_tok
    router_mods = [(layer.post_attention_layernorm, layer.mlp.gate.weight) for layer in text_model.layers]

    # Attach lightweight hooks capturing per-layer input hidden_states and gate outputs
    cur_layer_in: list[torch.Tensor | None] = [None] * L
    cur_gate_out: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * L
    handles = []

    def make_layer_pre_hook(li):
        def pre_hook(mod, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            cur_layer_in[li] = h
        return pre_hook

    def make_gate_hook(li):
        def post_hook(mod, inp, out):
            # out = (router_logits, router_scores, router_indices)
            cur_gate_out[li] = (out[1], out[2])
        return post_hook

    for l in range(L):
        handles.append(text_model.layers[l].register_forward_pre_hook(make_layer_pre_hook(l), with_kwargs=True))
        handles.append(text_model.layers[l].mlp.gate.register_forward_hook(make_gate_hook(l)))

    results = []
    t0 = time.time()
    try:
        for idx, (dom, text) in enumerate(docs):
            td = time.time()
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=PROMPT_LEN)
            prompt_ids = enc["input_ids"].to(device)
            if prompt_ids.shape[1] < 16:
                continue

            # 1. Prefill
            out = text_model(input_ids=prompt_ids, use_cache=True)
            cache = out.cache
            T_pre = prompt_ids.shape[1]
            prefill_topk = np.zeros((T_pre, L, K), dtype=np.uint8)
            for l in range(L):
                _, r_idx = cur_gate_out[l]
                prefill_topk[:, l, :] = r_idx.to(torch.uint8).cpu().numpy()

            logits0 = lm_head(out.last_hidden_state[0, -1])
            gen = torch.Generator(device=device)
            gen.manual_seed(20261205 + idx * 97)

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
                return si[torch.multinomial(sp, 1, generator=gen)].view(1, 1)

            recent_ids = prompt_ids[0].tolist()
            next_tok = sample_next(logits0, recent_ids)

            dec_topk = np.zeros((DECODE_LEN, L, K), dtype=np.uint8)
            dec_topw = np.zeros((DECODE_LEN, L, K), dtype=np.float16)
            naive_1l = np.zeros((DECODE_LEN, L, K), dtype=np.uint8)
            naive_05l = np.zeros((DECODE_LEN, L, K), dtype=np.uint8)
            gen_toks = []

            for step in range(DECODE_LEN):
                tid = int(next_tok.item())
                gen_toks.append(tid)
                recent_ids.append(tid)

                step_out = text_model(input_ids=next_tok, cache=cache, use_cache=True)
                cache = step_out.cache
                step_logits = lm_head(step_out.last_hidden_state[0, -1])

                for l in range(L):
                    r_sc, r_idx = cur_gate_out[l]
                    dec_topk[step, l] = r_idx[0].to(torch.uint8).cpu().numpy()
                    dec_topw[step, l] = r_sc[0].to(torch.float16).cpu().numpy()

                    ln_l, w_l = router_mods[l]
                    # 0.5L lookahead: hidden_states[l] = input to Layer l (ready right after Layer l-1, BEFORE Layer l Attn/DeltaNet!)
                    h05 = cur_layer_in[l][0, 0]
                    h05_n = ln_l(h05.unsqueeze(0)).squeeze(0)
                    naive_05l[step, l] = torch.topk(F.linear(h05_n, w_l), k=K).indices.to(torch.uint8).cpu().numpy()

                    # 1L lookahead: hidden_states[l-1] = input to Layer l-1 (ready right after Layer l-2, 1 full layer early!)
                    if l >= 1:
                        h1 = cur_layer_in[l - 1][0, 0]
                        h1_n = ln_l(h1.unsqueeze(0)).squeeze(0)
                        naive_1l[step, l] = torch.topk(F.linear(h1_n, w_l), k=K).indices.to(torch.uint8).cpu().numpy()

                next_tok = sample_next(step_logits, recent_ids)

            uniq_ratio = len(set(gen_toks)) / len(gen_toks)
            results.append({
                "domain": dom,
                "prefill_topk": prefill_topk,
                "topk": dec_topk,
                "topw": dec_topw,
                "naive_1l_topk": naive_1l,
                "naive_05l_topk": naive_05l,
                "uniq_tok_ratio": uniq_ratio,
            })
            if idx == 0 or (idx + 1) % 4 == 0 or (idx + 1) == len(docs):
                per_doc_s = (time.time() - t0) / (idx + 1)
                rem_s = per_doc_s * (len(docs) - idx - 1)
                print(
                    f"[{tag}] {idx+1}/{len(docs)} ({dom}, uniq={uniq_ratio:.2f}, {time.time()-td:.1f}s/doc) "
                    f"| elapsed={time.time()-t0:.1f}s, ETA={rem_s:.0f}s",
                    flush=True,
                )
    finally:
        for h in handles:
            h.remove()
    return results


@torch.no_grad()
def eval_keep_and_adapskip(text_model, lm_head, tokenizer, tcfg, test_docs, device):
    """Real Qwen3.6-35B-A3B ΔPPL for FIXED KEEP (proper renormalization matching Qwen3_5MoeTopKRouter!) & AdapSkip."""
    L, E, K = tcfg.num_hidden_layers, tcfg.num_experts, tcfg.num_experts_per_tok
    by_dom = {}
    for dom, txt in test_docs:
        by_dom.setdefault(dom, []).append(txt)
    eval_pairs = []
    for dom in ["wiki", "math", "code", "finance_ood"]:
        for txt in by_dom[dom][:4]:
            ids = tokenizer(txt, return_tensors="pt", truncation=True, max_length=256)["input_ids"]
            if ids.shape[1] >= 160:
                eval_pairs.append((dom, ids))
    print(f"[quality] Evaluating real Qwen3.6 ΔPPL on {len(eval_pairs)} docs (4 domains incl. OOD)...", flush=True)

    def compute_nll(hook_factory=None):
        handles = []
        if hook_factory is not None:
            for l in range(L):
                handles.append(text_model.layers[l].mlp.gate.register_forward_hook(hook_factory(l)))
        nlls = {}
        try:
            for doc_i, (dom, ids) in enumerate(eval_pairs):
                if hook_factory is not None:
                    hook_factory.set_doc(doc_i)
                inp = ids.to(device)
                out = text_model(input_ids=inp, use_cache=False)
                logits = lm_head(out.last_hidden_state[0, 127:-1]).float()
                targets = inp[0, 128:]
                nlls.setdefault(dom, []).append(F.cross_entropy(logits, targets).item())
        finally:
            for h in handles:
                h.remove()
        av = [v for vs in nlls.values() for v in vs]
        iv = [v for d, vs in nlls.items() if d != "finance_ood" for v in vs]
        ov = nlls.get("finance_ood", [])
        return {
            "nll_all": float(np.mean(av)), "ppl_all": float(np.exp(np.mean(av))),
            "ppl_id": float(np.exp(np.mean(iv))), "ppl_ood": float(np.exp(np.mean(ov))),
        }

    base = compute_nll()
    print(f"  Baseline FP8: PPL_all={base['ppl_all']:.3f} (ID={base['ppl_id']:.3f}, OOD={base['ppl_ood']:.3f})", flush=True)

    # Collect per-doc prefix router probability rankings (tokens 0..127 -> eval continuation 128..)
    prefill_ranks = []
    cov50, cov37, cov25 = [], [], []
    cur_rlogits = [None] * L
    r_handles = [text_model.layers[l].mlp.gate.register_forward_hook(lambda m, i, o, li=l: cur_rlogits.__setitem__(li, o[0].detach())) for l in range(L)]
    try:
        for doc_i, (dom, ids) in enumerate(eval_pairs):
            _ = text_model(input_ids=ids.to(device), use_cache=False)
            ranks_doc = []
            for l in range(L):
                probs = F.softmax(cur_rlogits[l].float(), dim=-1)  # [T, 256]
                order = np.argsort(-probs[:128].sum(dim=0).cpu().numpy())
                ranks_doc.append(order)
                cont_tk = torch.topk(probs[128:], k=K, dim=-1).indices.cpu().numpy()
                cov50.append(np.mean(np.isin(cont_tk, order[:128])))
                cov37.append(np.mean(np.isin(cont_tk, order[:96])))
                cov25.append(np.mean(np.isin(cont_tk, order[:64])))
            prefill_ranks.append(ranks_doc)
    finally:
        for h in r_handles:
            h.remove()

    keep_res = {
        "decode_cov_top50pct": float(np.mean(cov50)),
        "decode_cov_top37.5pct": float(np.mean(cov37)),
        "decode_cov_top25pct": float(np.mean(cov25)),
    }
    print(f"  KEEP prefill coverage: top50%={keep_res['decode_cov_top50pct']:.3f}, top37.5%={keep_res['decode_cov_top37.5pct']:.3f}, top25%={keep_res['decode_cov_top25pct']:.3f}", flush=True)

    for keep_k, label in [(128, "keep_50pct"), (96, "keep_37.5pct"), (64, "keep_25pct")]:
        cur_doc = [0]

        def make_keep_factory(kk):
            def factory(li):
                def hook(mod, inp, out):
                    r_logits, r_scores, r_idx = out
                    # Exact Qwen3_5MoeTopKRouter logic: softmax over allowed set + normalize top-k sum to 1.0!
                    logits = r_logits.clone()
                    drop = torch.tensor(prefill_ranks[cur_doc[0]][li][kk:], device=logits.device, dtype=torch.long)
                    logits[128:, drop] = -1e4
                    probs = F.softmax(logits.float(), dim=-1)
                    new_w, new_idx = torch.topk(probs, k=K, dim=-1)
                    new_w = new_w / new_w.sum(dim=-1, keepdim=True)
                    # Keep prefix [0:128] 100% untouched!
                    out_w = r_scores.clone()
                    out_i = r_idx.clone()
                    out_w[128:] = new_w[128:].to(r_scores.dtype)
                    out_i[128:] = new_idx[128:]
                    return (r_logits, out_w, out_i)
                return hook
            factory.set_doc = lambda i: cur_doc.__setitem__(0, i)
            return factory

        rk = compute_nll(make_keep_factory(keep_k))
        rk["delta_ppl_pct"] = 100.0 * (rk["ppl_all"] - base["ppl_all"]) / base["ppl_all"]
        rk["delta_ood_pct"] = 100.0 * (rk["ppl_ood"] - base["ppl_ood"]) / base["ppl_ood"]
        keep_res[label] = rk
        print(f"  KEEP {label:12s}: PPL={rk['ppl_all']:.3f} ({rk['delta_ppl_pct']:+.2f}%), OOD={rk['ppl_ood']:.3f} ({rk['delta_ood_pct']:+.2f}%)", flush=True)

    # AdapSkip (top-6/5/4 of 8 routed experts, renormalized vs unrenormalized; shared expert untouched!)
    adap_res = {}
    for km, label in [(6, "top6_of_8"), (5, "top5_of_8"), (4, "top4_of_8")]:
        def make_skip_factory(k_keep):
            def factory(li):
                def hook(mod, inp, out):
                    r_logits, r_scores, r_idx = out
                    nw = r_scores.clone()
                    nw[128:, k_keep:] = 0.0
                    nw[128:] = nw[128:] / nw[128:].sum(dim=-1, keepdim=True).clamp(min=1e-6)
                    return (r_logits, nw, r_idx)
                return hook
            factory.set_doc = lambda i: None
            return factory
        ra = compute_nll(make_skip_factory(km))
        ra["delta_ppl_pct"] = 100.0 * (ra["ppl_all"] - base["ppl_all"]) / base["ppl_all"]
        ra["delta_ood_pct"] = 100.0 * (ra["ppl_ood"] - base["ppl_ood"]) / base["ppl_ood"]
        adap_res[label] = ra
        print(f"  AdapSkip {label:10s}: PPL={ra['ppl_all']:.3f} ({ra['delta_ppl_pct']:+.2f}%), OOD={ra['ppl_ood']:.3f} ({ra['delta_ood_pct']:+.2f}%)", flush=True)

    return {"n_eval_docs": len(eval_pairs), "baseline_fp8": base, "keep": keep_res, "adap_skip": adap_res}


def summarize_recalls(test_traces, layer_types):
    def calc(sub, key, start_l):
        vals_all, vals_lin, vals_full = [], [], []
        per_l = []
        L = len(layer_types)
        for l in range(L):
            if l < start_l:
                per_l.append(0.0)
                continue
            h_l = []
            for d in sub:
                tk = d["topk"][WARMUP_TOKS:, l, :]
                pr = d[key][WARMUP_TOKS:, l, :]
                matches = [len(set(pr[t]) & set(tk[t])) / tk.shape[1] for t in range(tk.shape[0])]
                h_l.append(float(np.mean(matches)))
            ml = float(np.mean(h_l))
            per_l.append(round(ml, 4))
            vals_all.append(ml)
            if layer_types[l] == "linear_attention":
                vals_lin.append(ml)
            else:
                vals_full.append(ml)
        return {
            "mean": round(float(np.mean(vals_all)), 4),
            "linear_attn_mean": round(float(np.mean(vals_lin)), 4),
            "full_attn_mean": round(float(np.mean(vals_full)), 4),
            "per_layer": per_l,
        }

    id_sub = [d for d in test_traces if d["domain"] != "finance_ood"]
    ood_sub = [d for d in test_traces if d["domain"] == "finance_ood"]
    return {
        "naive_1l_id": calc(id_sub, "naive_1l_topk", 1),
        "naive_1l_ood": calc(ood_sub, "naive_1l_topk", 1),
        "naive_05l_id": calc(id_sub, "naive_05l_topk", 0),
        "naive_05l_ood": calc(ood_sub, "naive_05l_topk", 0),
    }


def main():
    t0 = time.time()
    device = torch.device("cuda:0")
    commit_sha = HfApi().model_info(MODEL_ID).sha
    print(f"[start] {MODEL_ID} sha={commit_sha} GPU={torch.cuda.get_device_name(0)}", flush=True)

    domains = load_domain_texts()
    dev_docs, test_docs = split_domains(domains)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
    text_model, lm_head, tcfg = load_qwen36_text_fp8_on_a100(device)

    sanity = sanity_check_generation(text_model, lm_head, tokenizer, device)

    print("\n[phase 1] Collecting DEV autoregressive traces (12 docs)...", flush=True)
    dev_traces = collect_autoregressive_traces(text_model, lm_head, tokenizer, tcfg, dev_docs, device, tag="dev")

    print("\n[phase 2] Collecting TEST autoregressive traces (32 docs incl. 8 Finance OOD)...", flush=True)
    test_traces = collect_autoregressive_traces(text_model, lm_head, tokenizer, tcfg, test_docs, device, tag="test")

    np.savez_compressed(
        OUT_TRACES,
        layer_types=np.array(tcfg.layer_types),
        dev_domains=np.array([d["domain"] for d in dev_traces]),
        dev_topk=np.stack([d["topk"] for d in dev_traces]),
        dev_topw=np.stack([d["topw"] for d in dev_traces]),
        dev_naive1l=np.stack([d["naive_1l_topk"] for d in dev_traces]),
        dev_naive05l=np.stack([d["naive_05l_topk"] for d in dev_traces]),
        dev_prefill_topk=np.array([d["prefill_topk"] for d in dev_traces], dtype=object),
        test_domains=np.array([d["domain"] for d in test_traces]),
        test_topk=np.stack([d["topk"] for d in test_traces]),
        test_topw=np.stack([d["topw"] for d in test_traces]),
        test_naive1l=np.stack([d["naive_1l_topk"] for d in test_traces]),
        test_naive05l=np.stack([d["naive_05l_topk"] for d in test_traces]),
        test_prefill_topk=np.array([d["prefill_topk"] for d in test_traces], dtype=object),
    )
    print(f"[save] Saved {OUT_TRACES} ({OUT_TRACES.stat().st_size / 1024**2:.2f} MiB)", flush=True)

    recalls = summarize_recalls(test_traces, tcfg.layer_types)
    print(
        f"[recall] Naive1L  ID={recalls['naive_1l_id']['mean']:.4f} (lin={recalls['naive_1l_id']['linear_attn_mean']:.4f}, full={recalls['naive_1l_id']['full_attn_mean']:.4f}) "
        f"| OOD={recalls['naive_1l_ood']['mean']:.4f}",
        flush=True,
    )
    print(
        f"[recall] Naive0.5L ID={recalls['naive_05l_id']['mean']:.4f} (lin={recalls['naive_05l_id']['linear_attn_mean']:.4f}, full={recalls['naive_05l_id']['full_attn_mean']:.4f}) "
        f"| OOD={recalls['naive_05l_ood']['mean']:.4f}",
        flush=True,
    )

    print("\n[phase 3] Running real Qwen3.6 ΔPPL eval for FIXED KEEP & AdapSkip...", flush=True)
    quality = eval_keep_and_adapskip(text_model, lm_head, tokenizer, tcfg, test_docs, device)

    summary = {
        "meta": {
            "model_id": MODEL_ID,
            "commit_sha": commit_sha,
            "gpu": torch.cuda.get_device_name(0),
            "num_layers": tcfg.num_hidden_layers,
            "num_experts": tcfg.num_experts,
            "top_k": tcfg.num_experts_per_tok,
            "hidden_size": tcfg.hidden_size,
            "moe_intermediate_size": tcfg.moe_intermediate_size,
            "shared_expert_intermediate_size": tcfg.shared_expert_intermediate_size,
            "layer_types": tcfg.layer_types,
            "dev_docs": len(dev_traces),
            "test_docs": len(test_traces),
            "mean_test_uniq_tok_ratio": float(np.mean([d["uniq_tok_ratio"] for d in test_traces])),
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "sanity_gen": sanity,
        "raw_recall": recalls,
        "quality_eval": quality,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON} in {summary['meta']['elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
