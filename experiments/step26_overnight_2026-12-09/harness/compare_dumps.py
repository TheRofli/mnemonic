"""Compare the last two normalized requests dumped by mnemo_gateway --dump-dir: which part breaks the shared prefix?
Prints sizes, hashes and a short context around the first difference of each part (local debugging only)."""
import json, hashlib, sys, glob, os
d = sys.argv[1] if len(sys.argv) > 1 else r"D:\mnemonic-models\_harness_scratch\gw_dump"
files = sorted(glob.glob(os.path.join(d, "*.json")))
print(len(files), "dumps")
a, b = [json.load(open(f, encoding="utf-8")) for f in files[-2:]]
H = lambda x: hashlib.md5(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:8]
def fd(x, y):
    n = min(len(x), len(y)); i = 0
    while i < n and x[i] == y[i]: i += 1
    return i
for part in ("system", "tools", "messages"):
    x, y = a.get(part) or [], b.get(part) or []
    print(f"== {part}: {len(x)} vs {len(y)} items, hash {H(x)} vs {H(y)}")
    for i in range(max(len(x), len(y))):
        xi = x[i] if i < len(x) else None; yi = y[i] if i < len(y) else None
        if H(xi) != H(yi):
            sx = json.dumps(xi, ensure_ascii=False); sy = json.dumps(yi, ensure_ascii=False); k = fd(sx, sy)
            name = (xi or {}).get("name") if part == "tools" else (xi or {}).get("role", "") if isinstance(xi, dict) else ""
            print(f"  item {i} ({name}) differs at char {k}/{len(sx)} vs {len(sy)}:\n    A: {sx[max(0,k-60):k+80]!r}\n    B: {sy[max(0,k-60):k+80]!r}")
            if part == "tools": continue
            break
if a.get("tools") and b.get("tools"):
    na = [t.get("name") for t in a["tools"]]; nb = [t.get("name") for t in b["tools"]]
    print("tool names only in A:", sorted(set(na) - set(nb))[:20], " only in B:", sorted(set(nb) - set(na))[:20], " order equal:", [n for n in na if n in nb] == [n for n in nb if n in na])
