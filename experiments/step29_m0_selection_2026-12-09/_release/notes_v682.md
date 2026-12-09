## mnemonic v6.8.2 - better answers at long contexts

`mneme-kv` now scores every KV page when it picks what to attend to. Before, from 32K on, it first scored groups of 8 pages and only looked inside the best groups, and that dropped pages that mattered.

MiniCPM5-15B-A2.5B at 128K (125K-token context, the app's Balanced setup), 495 tokens of held-out text and of recalling facts placed in the context, compared with an uncompressed KV cache:

| | v6.8.1 | v6.8.2 |
| --- | ---: | ---: |
| KL divergence from the uncompressed cache | 0.378 | **0.119** |
| same top token, all / recall part | 82.0 / 82.4% | **89.1 / 95.8%** |
| perplexity vs uncompressed | +45% | **+8%** |
| generation / prompt speed (tok/s, Ryzen 7 5800XT) | 11.2 / 162 | 10.8 / 164 |

- Contexts below 32K are unchanged.
- Prompt states saved by earlier versions for long-context sessions are not reused (the KV settings are part of their key), so the first long prompt after the update is read again once.

All changes: [UPDATES.md](https://github.com/TheRofli/mnemonic/blob/main/UPDATES.md). Update from the app (CFG -> UPDATES -> CHECK UPDATES) or with the installer below.
