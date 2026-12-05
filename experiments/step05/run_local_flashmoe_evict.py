"""Train & evaluate tiny FlashMoE-style (~100 KB) eviction MLP on saved train traces (2 seeds: 42, 1337)
using REAL measured Samsung 970 EVO Plus QD4 + Ryzen 7 5800XT timings."""
from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from step05_sim import SimConfig05, simulate_doc_05

BASE = Path(__file__).resolve().parent
TR_PATH = BASE / "step05_train_traces.npz"
TE_PATH = BASE / "step05_traces.npz"
SIM_PATH = BASE / "step05_local_sim_results.json"
OUT_JSON = BASE / "step05_flashmoe_evict.json"

WARMUP = 64


class FlashMoEEvictNet(nn.Module):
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


def build_eviction_dataset(tr_topk, tr_topw, L=16, E=64, max_samples=120000):
    feats, targets = [], []
    rng = np.random.default_rng(20261204)
    for tk, tw in zip(tr_topk, tr_topw):
        T = tk.shape[0]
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
                for l in range(L):
                    seen_e = np.where(uses[l] > 0)[0]
                    if len(seen_e) == 0:
                        continue
                    pick = rng.choice(seen_e, size=min(10, len(seen_e)), replace=False)
                    for e in pick:
                        rec = t - int(last_t[l, e])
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
    return np.asarray(feats[:max_samples], dtype=np.float32), np.asarray(targets[:max_samples], dtype=np.float32)


def train_net(X, Y, seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(8)
    m = FlashMoEEvictNet(in_dim=X.shape[1], hidden=160)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
    N, bs = len(X), 2048
    m.train()
    for _ in range(15):
        perm = torch.randperm(N)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            loss = F.mse_loss(m(Xt[idx]), Yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    m.eval()
    return m


def to_numpy_scorer(m: FlashMoEEvictNet):
    lins = [x for x in m.net if isinstance(x, nn.Linear)]
    W1, b1 = lins[0].weight.detach().numpy().T, lins[0].bias.detach().numpy()
    W2, b2 = lins[1].weight.detach().numpy().T, lins[1].bias.detach().numpy()
    W3, b3 = lins[2].weight.detach().numpy().T, lins[2].bias.detach().numpy()

    def scorer(t, l, cands, last_used_t, lfu_scores, total_uses, ema_weight):
        n = len(cands)
        X = np.empty((n, 7), dtype=np.float32)
        for i, cand in enumerate(cands):
            cl, ce = cand >> 10, cand & 1023
            rec = max(0, t - int(last_used_t[cl, ce]))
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
        return cands[int(np.argmax((h2 @ W3 + b3).ravel()))]
    return scorer


def make_naive1l_sched(doc):
    arr = doc["naive_1l_topk"]
    T, L, K = arr.shape
    sched = {}
    for t in range(T):
        for l in range(1, L):
            il = max(-1, l - 2)
            items = sched.setdefault((t, il), [])
            for k in range(K):
                items.append((t, l, int(arr[t, l, k]), 1.0 - 0.05 * k))
    return sched


def main():
    t0 = time.time()
    ztr = np.load(TR_PATH, allow_pickle=True)
    zte = np.load(TE_PATH, allow_pickle=True)
    sim_info = json.loads(SIM_PATH.read_text(encoding="utf-8"))
    hw = sim_info["hw_calibrated"]

    test_docs = [
        {"domain": str(zte["test_domains"][i]), "topk": zte["test_topk"][i], "topw": zte["test_topw"][i], "naive_1l_topk": zte["test_naive1l"][i]}
        for i in range(len(zte["test_domains"]))
    ]
    dev_w = np.concatenate([zte["dev_topw"][i][WARMUP:].ravel().astype(np.float32) for i in range(len(zte["dev_domains"]))])
    w_p75 = float(np.percentile(dev_w, 75))

    X, Y = build_eviction_dataset(ztr["train_topk"], ztr["train_topw"])
    params = sum(p.numel() for p in FlashMoEEvictNet().parameters())
    print(f"[evict] Built {X.shape[0]} samples in {time.time()-t0:.1f}s; params={params} ({params*4/1024:.1f} KiB fp32 / {params*2/1024:.1f} KiB fp16)")

    out = {"params": params, "size_kib_fp32": round(params * 4 / 1024, 1), "seeds": {}}
    for seed in [42, 1337]:
        ts = time.time()
        net = train_net(X, Y, seed)
        sc = to_numpy_scorer(net)
        print(f"[seed={seed}] Trained in {time.time()-ts:.1f}s")
        s_res = {}
        for slots, dp_key, tag in [(208, "dp_caps_208_lfu", "ram_20pct_208slots"), (256, "dp_caps_256_lfu", "ram_25pct_256slots")]:
            dp_caps = tuple(sim_info[dp_key])
            c_uni = SimConfig05(total_ram_slots=slots, expert_mib_q4=3.50, expert_mib_q2=1.75, nvme_bw_mib_per_ms=hw["qd4_bw_mib_ms"], nvme_seek_ms=hw["qd4_seek_ms"], layer_compute_ms=hw["cpu_layer_ms"], warmup_tokens=WARMUP)
            c_pf = SimConfig05(total_ram_slots=slots, layer_caps=dp_caps, staging_slots=16, expert_mib_q4=3.50, expert_mib_q2=1.75, nvme_bw_mib_per_ms=hw["qd4_bw_mib_ms"], nvme_seek_ms=hw["qd4_seek_ms"], layer_compute_ms=hw["cpu_layer_ms"], warmup_tokens=WARMUP)
            c_pf_q2 = SimConfig05(total_ram_slots=slots, layer_caps=dp_caps, staging_slots=16, expert_mib_q4=3.50, expert_mib_q2=1.75, nvme_bw_mib_per_ms=hw["qd4_bw_mib_ms"], nvme_seek_ms=hw["qd4_seek_ms"], layer_compute_ms=hw["cpu_layer_ms"], warmup_tokens=WARMUP, cold_q2_weight_thresh=w_p75)

            s_res[tag] = {}
            for name, cfg, use_pf in [
                ("flashmoe_evict_only_QD4", c_uni, False),
                ("flashmoe_plus_naive1l_dp_QD4", c_pf, True),
                ("flashmoe_plus_naive1l_dp_q2_75_QD4", c_pf_q2, True),
            ]:
                all_r, ood_r = [], []
                for d in test_docs:
                    r = simulate_doc_05(d["topk"], cfg, policy="flashmoe_evict", router_weights=d["topw"], prefetch_schedule=(make_naive1l_sched(d) if use_pf else None), evict_scorer=sc)
                    all_r.append(r)
                    if d["domain"] == "finance_ood":
                        ood_r.append(r)
                agg = {
                    "mean_stall_ms": round(float(np.mean([x["mean_stall_ms"] for x in all_r])), 2),
                    "ood_stall_ms": round(float(np.mean([x["mean_stall_ms"] for x in ood_r])), 2),
                    "sim_tok_s": round(float(np.mean([x["sim_tok_s"] for x in all_r])), 2),
                    "demand_miss_rate": round(float(np.mean([x["demand_miss_rate"] for x in all_r])), 4),
                    "ssd_mib_per_tok": round(float(np.mean([x["ssd_mib_per_tok"] for x in all_r])), 1),
                }
                s_res[tag][name] = agg
                print(f"  [s={seed} {tag}] {name:34s} | stall={agg['mean_stall_ms']:5.2f}ms (OOD={agg['ood_stall_ms']:5.2f}) | tok/s={agg['sim_tok_s']:5.2f} | miss={agg['demand_miss_rate']:.3f} | SSD={agg['ssd_mib_per_tok']:5.1f}MiB")
        out["seeds"][str(seed)] = s_res
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {OUT_JSON} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
