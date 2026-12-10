"""plans_mtp_self.json: the v6.8.7 Qwen4 + MTP plans (plans_mtp.json) with the separate draft model removed, so draft-mtp
runs against the target model's own MTP block (blk.40) and shares its embeddings and output head."""
import json
from pathlib import Path
S32 = Path(r"D:\Research\moe-ssd-cpu\experiments\step32_partial_offload_2026-12-10")
D = Path(__file__).parent
plans = json.load(open(S32 / "plans_mtp.json", encoding="utf-8-sig"))["plans"]
out = []
for p in plans:
    a = list(p["args"])
    for k in ("-md", "-devd", "-ngld", "-td"):
        if k in a:
            i = a.index(k); del a[i:i + 2]
    assert "--spec-type" in a and a[a.index("--spec-type") + 1] == "draft-mtp"
    q = dict(p); q["args"] = a; q["name"] = p["name"].replace("_mtp", "_self")
    out.append(q)
    print(q["name"], " ".join(a[a.index("-ngl"):a.index("-ngl") + 2]), " ".join(a[a.index("--spec-type"):a.index("--spec-type") + 6]))
    for dub in (64, 128):   # a smaller physical batch for the MTP context: its compute buffer took ~500 MiB of VRAM at ub 512
        r = dict(q); r["args"] = a + ["--spec-draft-n-ubatch", str(dub)]; r["name"] = q["name"] + f"_dub{dub}"
        out.append(r)
json.dump({"plans": out}, open(D / "plans_mtp_self.json", "w", encoding="utf-8"), indent=1)
