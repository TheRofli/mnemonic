"""Version 6.8.7 -> 6.8.8 in the app files, keeping each file's encoding and BOM exactly as it was."""
import re
from pathlib import Path
R = Path(r"D:\Research\moe-ssd-cpu")
FILES = ["app/Core/AppSettings.cs", "app/Installer/InstallerEngine.cs", "app/Scripts/package_portable.ps1", "app/wwwroot/app.js",
         "app/wwwroot/index.html", "app/Mnemonic.App.csproj"]
TESTS = ["app/Tests/V56FeaturesTests.cs"]
for rel in FILES + TESTS:
    p = R / rel
    raw = p.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw[3:].decode("utf-8") if bom else raw.decode("utf-8")
    if rel in TESTS:   # only the version assertions
        new = re.sub(r'"v6\.8\.7"', '"v6.8.8"', text)
    else:
        new = text.replace("v6.8.7", "v6.8.8").replace('"6.8.7"', '"6.8.8"').replace("<Version>6.8.7</Version>", "<Version>6.8.8</Version>")
    n = sum(1 for a, b in zip(text.splitlines(), new.splitlines()) if a != b)
    p.write_bytes((b"\xef\xbb\xbf" if bom else b"") + new.encode("utf-8"))
    print(f"{rel}: {n} lines changed, bom={bom}")

