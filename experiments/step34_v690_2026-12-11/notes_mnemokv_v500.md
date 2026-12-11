The library takes the name of the app it was written for. Everything that carried the old name was renamed:

| Before | Now |
| --- | --- |
| `TheRofli/mneme-kv` | `TheRofli/mnemo-kv` *(GitHub redirects the old address)* |
| `include/mneme_kv/mneme_kv.h` | `include/mnemo_kv/mnemo_kv.h` |
| `mneme_kv_*` functions and types, `MNEME_KV_*` constants | `mnemo_kv_*`, `MNEMO_KV_*` |
| `mneme_kv.dll`, `mneme_kv_static.lib`, `python/mneme_kv.py`, `bench_mneme_kv.exe` | `mnemo_kv.dll`, `mnemo_kv_static.lib`, `python/mnemo_kv.py`, `bench_mnemo_kv.exe` |
| CMake options `MNEME_KV_BUILD_TESTS` / `_BENCH` | `MNEMO_KV_BUILD_TESTS` / `_BENCH` |
| `LLAMA_MNEME_KV*` variables of the `llama.cpp` integration | `LLAMA_MNEMO_KV*` |
| KV slab files `mneme_kv_slab_*.bin` | `mnemo_kv_slab_*.bin` |

- A state saved by v4.2 / v4.3 still loads: it starts with the same `MNKV` header.
- [`mnemonic` v6.9.0](https://github.com/TheRofli/mnemonic/releases/tag/v6.9.0) uses the new names. It reads the KV
  settings saved under the old names, keeps the prompt caches made before (same folders), and still removes old slab
  files.
- First binary release since v4.1.0: it includes state save / load (v4.2) and the prompt tiles for prefill (v4.3).

Full history: [UPDATES.md](https://github.com/TheRofli/mnemo-kv/blob/main/UPDATES.md).

Files: `mnemo-kv-v5.0.0-win64.zip` (`bin/mnemo_kv.dll`, `bench_mnemo_kv.exe`, `bench_prefill.exe`; `lib/mnemo_kv.lib`, `mnemo_kv_static.lib`; `include/mnemo_kv/`; `python/mnemo_kv.py`), `SHA256SUMS.txt`.
