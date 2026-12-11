mneme-kv is now mnemo-kv; LFM2.5 leaves the model list; README numbers measured on a filled context.

- **`mneme-kv` is renamed `mnemo-kv`, in the code too:** the library ([`TheRofli/mnemo-kv`](https://github.com/TheRofli/mnemo-kv),
  v5.0.0), the engine sources and patches (`engine/llama-mnemo-kv.*`, `engine/mnemo_kv/`, `mnemo_kv_state.patch`) and the
  variables (`LLAMA_MNEMO_KV*`). Nothing to do after updating: the KV settings saved under the old names are read, the
  prompt caches made before stay valid (same folders), and old KV slab files are still cleaned up.
- **LFM2.5-24B-A2B is no longer in the model list.** Three curated models remain: MiniCPM5, Qwen4 and Flint. Files
  already downloaded are not deleted, and the engine still runs the model if you open the file with `+ LOCAL GGUF`.
- **The README numbers were measured again**, with the app's own plans, on a context really filled to 32K and 128K
  (the GPU Assist table of v6.8.x used 2.4K-token prompts in 32K and 128K context windows). Generation, tok/s, `Balanced`:

| | Short | 32K | 128K |
| --- | ---: | ---: | ---: |
| MiniCPM5, SSD (5.9–6.0 GB RAM) | 20.8 | 11.9 | 11.1 |
| MiniCPM5, GPU Assist `MAX` | 40.4 | 31.6 | 13.1 |
| Qwen4, SSD (10.9–15.2 GB RAM) | 12.3 | 12.3 | 10.5 |
| Qwen4, GPU Assist `MAX` | 29.8 | 10.2 | 4.0 |

- CFG no longer says the KV cache uses a 2-level scan: the app runs the flat page scan.

Every run: [docs/BENCHMARKS.md, section 11](https://github.com/TheRofli/mnemonic/blob/main/docs/BENCHMARKS.md). Full history: [UPDATES.md](https://github.com/TheRofli/mnemonic/blob/main/UPDATES.md).

Files: mnemonic-setup-v6.9.0.exe (installer), mnemonic-win64-v6.9.0.zip (portable), SHA256SUMS.txt.
