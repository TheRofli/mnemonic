"""CFG labels: mnemo-kv v5.0, and no claim of the 2-level superblock scan (the app runs the flat scan since step29)."""
from pathlib import Path
R = Path(r"D:\Research\moe-ssd-cpu\app\wwwroot")
for name, edits in {
    "app.js": [("mnemo-kv v4.3 K8V4 (${tierShort}) auto-activates", "mnemo-kv v5.0 K8V4 (${tierShort}) auto-activates"),
               ("mnemo-kv v4.3 K8V4 ${tierShort} active (2-Level Hier Quest + FreeKV · O(1) 32K–256K)",
                "mnemo-kv v5.0 K8V4 ${tierShort} active (sparse pages · constant RAM 32K–256K)")],
    "index.html": [("mnemo-kv v4.3 TIER", "mnemo-kv v5.0 TIER"), ("mnemo-kv v4.3 K8V4 (20/80", "mnemo-kv v5.0 K8V4 (20/80")],
}.items():
    p = R / name
    raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
    t = (raw[3:] if bom else raw).decode("utf-8")
    for a, b in edits:
        assert t.count(a) == 1, (name, a)
        t = t.replace(a, b)
    p.write_bytes((b"\xef\xbb\xbf" if bom else b"") + t.encode("utf-8"))
    print("ok", name)
