"""v6.8.9 docs: UPDATES entry; HOW_IT_WORKS says the separate draft is no longer downloaded either; version bump 6.8.8 -> 6.8.9."""
import re
from pathlib import Path
R = Path(r"D:\Research\moe-ssd-cpu")

def load(p):
    raw = p.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    t = (raw[3:] if bom else raw).decode("utf-8")
    crlf = "\r\n" in t
    return t.replace("\r\n", "\n"), bom, crlf

def save(p, t, bom, crlf):
    if crlf: t = t.replace("\n", "\r\n")
    p.write_bytes((b"\xef\xbb\xbf" if bom else b"") + t.encode("utf-8"))

ENTRY = """## v6.8.9 — honest GPU Assist forecasts; Qwen4 downloads 2 GB less

*2026-12-11*

- **The CFG forecasts match the measured speeds.** The GPU Assist forecasts were 10-20% low with the faster v6.8.8 engine,
  so CFG showed MiniCPM5's `GENERATE` above `MAX` at 32K (32.9 vs 31.9 tok/s) while `MAX` measured 39.7 and `GENERATE`
  34.1. Recalibrated on the v6.8.8 measurements. The KV cache now counts at its stored size (`q8_0` is half of `f16`),
  and Qwen4 gains more per GPU layer the more layers are there. Forecast against measured, tok/s:

| | Forecast | Measured |
| --- | ---: | ---: |
| MiniCPM5 `GENERATE` / `MAX`, 8K | 39.6 / 39.6 | 39.5 / 39.5 |
| MiniCPM5 `GENERATE` / `MAX`, 32K | 32.9 / **38.4** | 34.1 / 39.7 |
| Qwen4 `GENERATE` / `MAX`, 8K | 16.3 / 27.0 | 16.2 / 27.7 |
| Qwen4 `GENERATE` / `MAX`, 128K | 15.6 / 24.1 | 16.4 / 24.9 |

- **Qwen4's download no longer includes the separate MTP draft (2.0 GB).** The model file carries its own MTP block,
  and since v6.8.8 the app drafts with that block, so the 2.0 GB `mtp-Qwen4-35B-A3B-Q8_0.gguf` was never used.
  Download: 32.8 GB instead of 34.6; disk after optimization: 32.2 GB. If you installed Qwen4 before, its model folder
  may still hold `mtp-Qwen4-35B-A3B-Q4_0.gguf` (1.1 GB) or the `Q8_0` file. Neither is used; you can delete them.
"""

p = R / "UPDATES.md"; t, bom, crlf = load(p)
assert "## v6.8.9" not in t
a = t.index("## v6.8.8")
t = t[:a] + ENTRY + "\n" + t[a:]
save(p, t, bom, crlf); print("UPDATES")

p = R / "docs" / "HOW_IT_WORKS.md"; t, bom, crlf = load(p)
old = "A separate 1.1 GB draft model is\nno longer loaded."
assert t.count(old) == 1
t = t.replace(old, "A separate draft model (1.1-2.0 GB)\nis no longer downloaded or loaded.")
save(p, t, bom, crlf); print("HOW_IT_WORKS")

FILES = ["app/Core/AppSettings.cs", "app/Installer/InstallerEngine.cs", "app/Scripts/package_portable.ps1", "app/wwwroot/app.js",
         "app/wwwroot/index.html", "app/Mnemonic.App.csproj"]
TESTS = ["app/Tests/V56FeaturesTests.cs"]
for rel in FILES + TESTS:
    p = R / rel
    t, bom, crlf = load(p)
    new = re.sub(r'"v6\.8\.8"', '"v6.8.9"', t) if rel in TESTS else \
        t.replace("v6.8.8", "v6.8.9").replace('"6.8.8"', '"6.8.9"').replace("<Version>6.8.8</Version>", "<Version>6.8.9</Version>")
    n = sum(1 for x, y in zip(t.splitlines(), new.splitlines()) if x != y)
    save(p, new, bom, crlf)
    print(f"{rel}: {n} lines")
