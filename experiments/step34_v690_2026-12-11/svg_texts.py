"""Print the visible text of the README diagrams, to check them against what the code does."""
import re, sys
from pathlib import Path
for f in sys.argv[1:]:
    t = Path(f).read_text(encoding="utf-8")
    texts = [re.sub(r"<[^>]+>", "", m).strip() for m in re.findall(r"<text[^>]*>(.*?)</text>", t, flags=re.S)]
    texts = [x for x in texts if x]
    print(f"=== {Path(f).name} ({len(t)} bytes, {len(texts)} texts)")
    print(" | ".join(texts))
