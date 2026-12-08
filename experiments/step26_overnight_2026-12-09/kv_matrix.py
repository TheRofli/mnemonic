"""Offline: pairwise KLD/top1 between all saved arms (kv_ablation_raw), vs any chosen reference."""
import json, sys, math
from pathlib import Path
sys.path.insert(0, r"D:\Research\moe-ssd-cpu\experiments\step24_v41_scientific_audit")
import bench_deep_kld_audit as B
raw = Path(__file__).parent / "kv_ablation_raw"
arms = {p.stem: json.loads(p.read_text()) for p in sorted(raw.glob("*.json"))}
for a in arms.values(): a["dists"] = [{int(k): v for k, v in d.items()} for d in a["dists"]]
refs = sys.argv[1:] or ["llama_f32_nofa", "llama_fp16"]
eval_n = len(next(iter(arms.values()))["dists"])
out = {}
for r in refs:
    if r not in arms: continue
    out[r] = {}
    for n, a in arms.items():
        kls = []; t1 = 0
        for i in range(eval_n):
            kl, _, _ = B.compute_kld_pair(arms[r]["dists"][i], a["dists"][i], 0)
            kls.append(kl); t1 += arms[r]["top1s"][i] == a["top1s"][i]
        out[r][n] = {"kld_mean": round(sum(kls)/len(kls), 5), "kld_p95": round(sorted(kls)[int(.95*len(kls))], 5), "top1": round(100*t1/eval_n, 2)}
print(json.dumps(out, indent=1))
(Path(__file__).parent / "kv_matrix.json").write_text(json.dumps(out, indent=1))
