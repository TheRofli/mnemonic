"""plans_mtp_self_noff.json: the plans of plans_mtp_self.json with LLAMA_MTP_OP_OFFLOAD=0 (the MTP context keeps its ops where
their weights are), names suffixed _noff."""
import json
from pathlib import Path
D = Path(__file__).parent
src = json.load(open(D / "plans_mtp_self.json", encoding="utf-8-sig"))
out = []
for p in src["plans"]:
    q = json.loads(json.dumps(p))
    q["name"] = p["name"] + "_noff"
    q["env"]["LLAMA_MTP_OP_OFFLOAD"] = "0"
    out.append(q)
src["plans"] = out
json.dump(src, open(D / "plans_mtp_self_noff.json", "w", encoding="utf-8"), indent=1)
print(len(out), "plans")
