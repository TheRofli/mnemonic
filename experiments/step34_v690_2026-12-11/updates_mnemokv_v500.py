"""mnemo-kv UPDATES.md: the v5.0.0 entry (the rename)."""
from pathlib import Path
p = Path(r"D:\Research\mneme-kv\UPDATES.md")
t = p.read_text(encoding="utf-8").replace("\r\n", "\n")
old_intro = ("[Releases](https://github.com/TheRofli/mnemo-kv/releases) page; v4.2 and v4.3 are on `main` and ship inside\n"
             "[`mnemonic`](https://github.com/TheRofli/mnemonic).")
assert old_intro in t
t = t.replace(old_intro, "[Releases](https://github.com/TheRofli/mnemo-kv/releases) page; v5.0.0 is the first binary release with the v4.2\n"
                         "and v4.3 work, which shipped inside [`mnemonic`](https://github.com/TheRofli/mnemonic) before.")
LEGACY = "mn" + "eme"
entry = f"""## v5.0.0 - {LEGACY}-kv is now mnemo-kv

*2026-12-11 · breaking: names only; the algorithm and the saved-state format are unchanged*

The library takes the name of the app it was written for. Everything that carried the old name was renamed:

| Before | Now |
| --- | --- |
| `TheRofli/{LEGACY}-kv` | `TheRofli/mnemo-kv` *(GitHub redirects the old address)* |
| `include/{LEGACY}_kv/{LEGACY}_kv.h` | `include/mnemo_kv/mnemo_kv.h` |
| `{LEGACY}_kv_*` functions and types, `{LEGACY.upper()}_KV_*` constants | `mnemo_kv_*`, `MNEMO_KV_*` |
| `{LEGACY}_kv.dll`, `{LEGACY}_kv_static.lib`, `python/{LEGACY}_kv.py`, `bench_{LEGACY}_kv.exe` | `mnemo_kv.dll`, `mnemo_kv_static.lib`, `python/mnemo_kv.py`, `bench_mnemo_kv.exe` |
| CMake options `{LEGACY.upper()}_KV_BUILD_TESTS` / `_BENCH` | `MNEMO_KV_BUILD_TESTS` / `_BENCH` |
| `LLAMA_{LEGACY.upper()}_KV*` variables of the `llama.cpp` integration | `LLAMA_MNEMO_KV*` |
| KV slab files `{LEGACY}_kv_slab_*.bin` | `mnemo_kv_slab_*.bin` |

- A state saved by v4.2 / v4.3 still loads: it starts with the same `MNKV` header.
- [`mnemonic` v6.9.0](https://github.com/TheRofli/mnemonic/releases/tag/v6.9.0) uses the new names. It reads the KV
  settings saved under the old names, keeps the prompt caches made before (same folders), and still removes old slab
  files.
- First binary release since v4.1.0: it includes state save / load (v4.2) and the prompt tiles for prefill (v4.3).

"""
anchor = "## The KV cache in three tiers in mnemonic v6.8.8"
assert t.count(anchor) == 1
t = t.replace(anchor, entry + anchor)
p.write_text(t, encoding="utf-8", newline="\n")
print("ok")
