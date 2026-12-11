"""Release notes for mnemo-kv v5.0.0: the UPDATES entry without its heading and date line."""
from pathlib import Path
t = Path(r"D:\Research\mneme-kv\UPDATES.md").read_text(encoding="utf-8").replace("\r\n", "\n")
a = t.index("## v5.0.0"); b = t.index("\n## ", a + 5)
body = t[a:b].split("\n", 3)[3].strip()
notes = (body + "\n\nFull history: [UPDATES.md](https://github.com/TheRofli/mnemo-kv/blob/main/UPDATES.md).\n\n"
         "Files: `mnemo-kv-v5.0.0-win64.zip` (`bin/mnemo_kv.dll`, `bench_mnemo_kv.exe`, `bench_prefill.exe`; "
         "`lib/mnemo_kv.lib`, `mnemo_kv_static.lib`; `include/mnemo_kv/`; `python/mnemo_kv.py`), `SHA256SUMS.txt`.\n")
out = Path(__file__).parent / "notes_mnemokv_v500.md"
out.write_text(notes, encoding="utf-8", newline="\n")
print(notes)
