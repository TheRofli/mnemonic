## v6.9.0 - mneme-kv is now mnemo-kv; LFM2.5 leaves the list; README numbers on a filled context

*2026-12-11*

- **`mneme-kv` is renamed `mnemo-kv`, in the code too:** the library ([`TheRofli/mnemo-kv`](https://github.com/TheRofli/mnemo-kv),
  v5.0.0), the engine sources and patches (`engine/llama-mnemo-kv.*`, `engine/mnemo_kv/`, `mnemo_kv_state.patch`) and the
  variables (`LLAMA_MNEMO_KV*`). Nothing to do after updating: the KV settings saved under the old names are read, the
  prompt caches made before stay valid (same folders), and old KV slab files are still cleaned up.
- **LFM2.5-24B-A2B is no longer in the model list.** Three curated models remain: MiniCPM5, Qwen4 and Flint. Files
  already downloaded are not deleted, and the engine still runs the model if you open the file with `+ LOCAL GGUF`.
- **The README numbers were measured again**, with the app's own plans, on a context really filled to 32K and 128K
  (before, long-context columns used short prompts). Generation, tok/s, `Balanced`:

| | Short | 32K | 128K |
| --- | ---: | ---: | ---: |
| MiniCPM5, SSD ({{M_ssd|ws_range}} GB RAM) | {{M_ssd@short|gen}} | {{M_ssd@32|gen}} | {{M_ssd@128|gen}} |
| MiniCPM5, GPU Assist `MAX` | {{M_max@short|gen}} | {{M_max@32|gen}} | {{M_max@128|gen}} |
| Qwen4, SSD ({{Q_ssd|ws_range}} GB RAM) | {{Q_ssd@short|gen}} | {{Q_ssd@32|gen}} | {{Q_ssd@128|gen}} |
| Qwen4, GPU Assist `MAX` | {{Q_max@short|gen}} | {{Q_max@32|gen}} | {{Q_max@128|gen}} |

- CFG no longer says the KV cache uses a 2-level scan: the app runs the flat page scan.

