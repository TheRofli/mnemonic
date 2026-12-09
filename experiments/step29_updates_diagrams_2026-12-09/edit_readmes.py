"""Replace the 'New in' sections of both READMEs with a How-it-works section; add Updates links."""
import re

def pic(name, alt):
    return (f'<picture>\n  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/{name}-dark.svg">\n'
            f'  <img src="assets/diagrams/{name}-light.svg" alt="{alt}" width="100%">\n</picture>')

def edit(path, start_pat, end_pat, section, repl):
    raw = open(path, "rb").read().decode("utf-8")
    crlf = "\r\n" in raw
    s = raw.replace("\r\n", "\n")
    a = s.index(start_pat)
    b = s.index(end_pat, a)
    s = s[:a] + section.strip("\n") + "\n\n" + s[b:]
    for old, new in repl:
        assert s.count(old) == 1, (path, old, s.count(old))
        s = s.replace(old, new)
    if crlf:
        s = s.replace("\n", "\r\n")
    open(path, "wb").write(s.encode("utf-8"))
    print("edited", path, "crlf" if crlf else "lf")

MNEMONIC = f"""
## How it works

A MoE model uses only a few of its experts for each token. `mnemonic` keeps what every token needs in RAM, keeps the
experts it used recently in a fixed RAM pool, and reads the rest straight from the unmodified GGUF file on NVMe. GPU Assist
is optional and never takes more than 2 GB of VRAM.

{pic("mnemonic-where-it-lives", "Where mnemonic keeps the model: optional GPU Assist up to 2 GB; dense weights, expert pool, KV cache and CPU threads in RAM; the GGUF file, cold KV pages and the prompt cache on NVMe")}

For every token, each layer attends over the KV pages that matter, the router picks experts, the mode decides which of
them run, and the CPU computes them from the RAM pool; a miss reads that one expert from NVMe.

{pic("mnemonic-one-token", "One layer of one token: hidden state, attention with mneme-kv, router, mode; then the expert pool in RAM, CPU compute, weighted sum and the next layer; misses are read from the GGUF file on NVMe")}

What changed in each version: [Updates](UPDATES.md). More detail: [How it works](docs/HOW_IT_WORKS.md).
"""

edit(r"D:\Research\moe-ssd-cpu\README.md", "## New in v6.8", "## Modes", MNEMONIC, [
    ('<a href="#modes">Modes</a> · <a href="#models">Models</a>',
     '<a href="#how-it-works">How it works</a> · <a href="#modes">Modes</a> · <a href="#models">Models</a>'),
    ('<a href="#benchmarks">Benchmarks</a> · <a href="#docs">Docs</a>',
     '<a href="#benchmarks">Benchmarks</a> · <a href="UPDATES.md">Updates</a> · <a href="#docs">Docs</a>'),
    ("[Benchmarks](docs/BENCHMARKS.md) · [Models](docs/MODELS.md)",
     "[Updates](UPDATES.md) · [Benchmarks](docs/BENCHMARKS.md) · [Models](docs/MODELS.md)"),
])

KV = f"""
## How it works

Long contexts need a lot of KV cache, but each new token attends strongly to only a small part of it. `mneme-kv` keeps a
small index and a fixed set of 32-token pages per layer in RAM, finds the pages that matter for each query, and leaves
the rest on NVMe. The page pool is capped, so going from 64K to 256K context adds only the small index.

{pic("mneme-kv-where-it-lives", "Where mneme-kv keeps the KV cache: page index, pinned pages, hot page pool and the attention kernel in RAM; cold pages and saved state on NVMe")}

Each decode step reuses the last selection while the query barely changes, otherwise scores every page against its
index, picks pages until each head is covered, fetches the missing ones and attends exactly over them. Numbers shown are
the Balanced profile.

{pic("mneme-kv-decode-step", "One decode step: q, reuse check, page scoring, selection; then fetch, exact attention, prefetch for the next layer and output")}

What changed in each version: [Updates](UPDATES.md).
"""

edit(r"D:\Research\mneme-kv\README.md", "## New on `main`", "## Profiles", KV, [
    ('<a href="#profiles">Profiles</a> · <a href="#models">Models</a>',
     '<a href="#how-it-works">How it works</a> · <a href="#profiles">Profiles</a> · <a href="#models">Models</a>'),
    ('<a href="docs/BENCHMARKS.md">Full Report</a>',
     '<a href="UPDATES.md">Updates</a> · <a href="docs/BENCHMARKS.md">Full Report</a>'),
    ("powering [`TheRofli/mnemonic v6.4`](https://github.com/TheRofli/mnemonic)",
     "powering [`TheRofli/mnemonic`](https://github.com/TheRofli/mnemonic)"),
    ("[Benchmarks](docs/BENCHMARKS.md) · [`TheRofli/mnemonic`]",
     "[Updates](UPDATES.md) · [Benchmarks](docs/BENCHMARKS.md) · [`TheRofli/mnemonic`]"),
])
