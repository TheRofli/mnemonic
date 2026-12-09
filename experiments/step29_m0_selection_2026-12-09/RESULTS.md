# M0 — page selection with GPU numerics vs the CPU selector (MiniCPM5, 2026-12-09)

Question (design doc *mneme-kv: three-tier KV cache*, milestone M0): if the GPU picks KV pages itself, with an FP16
min/max index, FP32 dot products and an exact `exp`, does it pick the same pages as mneme-kv on the CPU (Q8 index,
two-level superblock index at ≥ 1024 pages, `fast_exp`) — and if not, does quality change?

## Setup

- Engine: `build-mnemo-noomp` llama-server, MiniCPM5-15B-A2.5B Q4_K, CPU only, `-t 6 -tb 12`, Full-RAM experts,
  mneme-kv env exactly as the app's Balanced plan (`preset_plans_v681.json`, plan `M_cpu`: K8V4, Hadamard, max 96 →
  expand 144 pages, coverage 0.90, reuse 4 steps at cos ≥ 0.85 / head ≥ 0.70, RAM fraction 1.0).
- Shadow selector (`m0_shadow.patch`, measurement only, env-gated): after each fresh CPU selection in decode, the same
  selection code runs again with `force_exact` (flat scoring of every page from the FP16 index, FP32, `std::exp`), and
  both sets are logged per layer. `MNEME_KV_SELECT_EXACT=1` makes the engine *use* that selector everywhere.
- Agreement runs (`m0_run.py`): llama.cpp docs + sources as the prompt, 32,448 tokens at 32K and 130,752 tokens at
  128K, then 256 greedy decode tokens. Logs `shadow_c32k.csv` (4,902 selections), `shadow_c128k.csv` (5,095).
- Quality run (`m0_kld.py`): the step24 teacher-forced deep-KLD harness at 32K, 26,000-token prefix with three planted
  notes, 128 eval tokens (64 text + 64 retrieval), experts lossless in every arm; arms `dense_fp16` (reference),
  `mkv_cpu`, `mkv_gpu`. Per-token KL in `m0_kld_tokens.json`, summaries in `m0_kld.jsonl`.

## Agreement of the page sets

`mass` = mean over the group's query heads of the selected pages' share of the exact-index softmax (the GPU-style
estimate, so it is not unbiased toward the CPU set).

| | 32K | 128K |
| --- | ---: | ---: |
| complete pages | 1014–1021 | 4086–4093 |
| CPU uses the two-level index | no | yes |
| fresh selections / (positions × layers) | 0.69 | 0.71 |
| identical sets | 8.8% | 0.2% |
| Jaccard mean (p5) | 0.962 (0.892) | 0.687 (0.477) |
| pages differing, median (p95) | 4 (14) | 50 (97) |
| pages selected, CPU / GPU | 136.9 / 136.9 | 141.5 / 138.1 |
| mass, CPU / GPU | 0.8355 / 0.8356 | 0.7108 / 0.7616 |
| mass GPU − CPU, mean [95% CI, by position] | +0.00005 [+0.00001, +0.00010] | +0.051 [+0.043, +0.059] |
| GPU mass ≥ CPU mass | 56% | 93% |

- 32K: the sets differ only at the selection boundary (Q8 vs FP16 index, `fast_exp` vs `exp`); estimated coverage is
  the same.
- 128K: the CPU's superblock pass drops candidates before page scoring; flat scoring of all ~4K pages covers about 5
  points more of the estimated mass (uncovered 0.279 → 0.238). This is the GPU selector's own estimate, so it favours
  the GPU set; quality at 128K is not measured yet.

## Quality at 32K (teacher-forced, 128 tokens, vs dense FP16 KV)

| arm | KLD mean (median) | top-1 match | perplexity vs dense |
| --- | ---: | ---: | ---: |
| mkv_cpu | 0.150 (0.054) | 89.1% | +4.6% |
| mkv_gpu | 0.161 (0.028) | 87.5% | −1.6% |
| mkv_gpu vs mkv_cpu | 0.070 | 94.5% | |

- Paired per-token difference (GPU − CPU), bootstrap over tokens: all +0.011 [−0.010, +0.035]; text +0.035
  [+0.0004, +0.079]; retrieval −0.013 [−0.034, +0.010]. GPU lower on 73 of 128 tokens (sign test p = 0.13).
- No difference overall within the noise of 128 tokens; the text half leans toward the CPU and the retrieval half
  toward the GPU, neither strongly. The two selectors differ from each other by about half of what sparse attention
  costs against dense (0.070 vs 0.150), so boundary pages matter per token but neither choice is better on average.

## Quality at 128K (teacher-forced, 128 tokens, vs dense FP16 KV on the GPU) — `m0_kld128.py`

- Arms in the Vulkan build: `dense_gpu128` (`-ngl 99 -ot exps=CPU -fa on`, FP16 KV in VRAM: a dense CPU reference at
  128K would take hours), `mkv_cpu128` and `mkv_gpu128` exactly as the app's 128K plan `M128k_p3` (PROMPT streaming,
  ub 1024, 20% of pages in RAM with a 256-page cap, the rest on NVMe, budget 12.5%); 125,000-token prefix.
- Reference control at 32K: the GPU dense reference against the CPU dense reference of the 32K run: KLD 0.032 (median
  0.005), top-1 96.1%, about a quarter of the 0.125 between the two selectors at 128K; both selectors are compared
  with the same reference, so the paired difference is unaffected.
- Caveat: the step24 corpus is 324K characters, so the 128K prefix repeats it 1.6 times (the second half is a verbatim
  copy of the first); the three planted notes appear once each.

| arm (vs dense_gpu) | KLD mean (median) | text | retrieval | top-1 all / text / retrieval | perplexity |
| --- | ---: | ---: | ---: | ---: | ---: |
| mkv_cpu128 | 0.575 (0.119) | 0.452 | 0.699 | 79.7 / 75.0 / 84.4% | +54.1% |
| mkv_gpu128 | 0.504 (0.142) | 0.485 | 0.524 | 84.4 / 78.1 / 90.6% | +45.3% |
| mkv_gpu vs mkv_cpu | 0.125 | 0.122 | 0.128 | 85.9% | |

- Paired GPU − CPU: all −0.071 [−0.194, +0.023]; text +0.033 [−0.022, +0.108]; retrieval −0.175 [−0.407, −0.006].
  The GPU selection is lower on 55 of 128 tokens (sign test p = 0.13): slightly worse on many tokens, much better on a
  few retrieval tokens (e.g. 5.16 → 0.17, 4.89 → 0.74, 1.53 → 0.41). Without the single largest difference: −0.032
  [−0.119, +0.036].
- Both sparse arms are far from dense at 128K: KLD 0.50–0.58, perplexity +45–54%, top-1 80–84%, against 0.15 and
  +4.6% at 32K. 18 of 128 tokens have KL > 1 in at least one arm. This is the app's current 128K Balanced setup on this
  (partly repeated) text; it needs its own look.

## Recheck at 128K on non-repeated text, 495 tokens — `m0_kld128b.py` (2026-12-10)

- Prefix: llama.cpp docs and sources interleaved, no file repeated, 125,000 tokens with 8 planted notes at 5–89%.
  Eval: 256 tokens of held-out prose (`docs/HOW_IT_WORKS.md`, not in the prefix) + 239 tokens restating the notes.
- Arms as in the first 128K run (Vulkan build, app plan `M128k_p3`, GPU dense FP16 reference), plus `mkv_cpu_flat`:
  the shipped CPU selector with `LLAMA_MNEME_KV_HIER=0` (flat scan of the Q8 index).

| arm (vs dense_gpu) | KLD all (median) | text | retrieval | KL > 1 | top-1 all / text / retrieval | perplexity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mkv_cpu (shipped, two-level index) | 0.378 (0.053) | 0.138 | 0.634 | 50 | 82.0 / 81.6 / 82.4% | +45.4% |
| mkv_cpu_flat (`HIER=0`) | 0.119 (0.024) | 0.104 | 0.136 | 7 | 89.1 / 82.8 / 95.8% | +8.1% |
| mkv_gpu (FP16 index, exp, flat) | 0.148 (0.029) | 0.114 | 0.185 | 9 | 88.7 / 82.4 / 95.4% | +10.8% |

Paired differences of KLD vs dense (bootstrap 95% CI; sign test):

| B − A | all | text | retrieval |
| --- | ---: | ---: | ---: |
| cpu_flat − cpu | −0.258 [−0.362, −0.166], lower on 353 / 495, p ≈ 1e-21 | −0.034 [−0.051, −0.019] | −0.499 [−0.711, −0.318] |
| gpu − cpu | −0.229 [−0.328, −0.142], lower on 336 / 495, p ≈ 1e-15 | −0.024 [−0.040, −0.011] | −0.449 [−0.648, −0.276] |
| gpu − cpu_flat | +0.029 [+0.005, +0.062], lower on 199 / 495, p ≈ 2e-5 | +0.010 [+0.001, +0.020] | +0.049 [+0.002, +0.117] |

- The large 128K loss is real and comes from the two-level index: the flat scan cuts KLD to a third, retrieval KLD to a
  fifth, and the perplexity gap from +45% to +8%. With 1,021–4,093 complete pages the two-level index is active only
  from 1,024 pages (≥ 32K), which is why 32K looked fine.
- Cost in this run: CPU attention 10.86 ms/token flat vs 10.96 ms/token two-level (LIVE line during the teacher-forced
  steps, 28 layers); NVMe wait ~21 ms/token in both (77% RAM hits with the 256-page cap). Steady free-running decode
  speed was not measured.
- The GPU-style selector (FP16 index, `exp`) is slightly worse than the flat Q8 CPU scan (+0.029). For the GPU tier,
  the Q8 mid/radius index (also 1.9× smaller) is the better choice; only the two-level pass has to go.

## Verdict

- The design doc's criterion "same page sets on ≥ 99% of steps" does not hold and is the wrong test: even at 32K,
  where both selectors score the same pages, the sets differ at the boundary on 91% of steps. Replace it with quality:
  KLD vs dense equal within noise.
- At 32K a GPU selector with an FP16 index, FP32 math and flat scoring matches the CPU selector's quality (the 128K
  recheck below later favours keeping the Q8 index).
- At 128K flat scoring (cheap on a GPU) picks clearly different pages than the CPU's two-level index, covers more
  estimated mass, and is not worse for quality: overall −0.071 [−0.194, +0.023], better on retrieval tokens
  (−0.175 [−0.407, −0.006]), slightly worse on more tokens than it is better on. M0 passes: the GPU selector can use a
  flat scan. The recheck on non-repeated text (495 tokens) makes this clear-cut (−0.229) and shows that the Q8 index
  is slightly better than FP16 (+0.029 for FP16), so the GPU tier should keep the Q8 index and drop only the two-level
  pass.
- Recheck finding for the shipped CPU path: at 128K the two-level index causes most of the quality loss
  (KLD 0.378 → 0.119 with `LLAMA_MNEME_KV_HIER=0`, perplexity gap +45% → +8%) at the same attention time.
- Side findings for the CPU path: (1) the two-level index at 128K leaves ~5 points of estimated mass that a flat scan
  finds, and the flat scan helped retrieval tokens here; (2) the app's 128K Balanced setup is far from dense on this
  test (KLD 0.50–0.58, perplexity +45–54%), much further than at 32K. Both were rechecked on non-repeated text with
  495 tokens (section above): confirmed, and the two-level index is the main cause.

## Incidents

- First quality attempt: in the `mkv_cpu` arm the server stopped answering after 81 teacher-forced requests (client
  connect timeout, no error in the server log, last request completed normally). Rerun from scratch with retries:
  all 128 requests passed without a retry. Cause unknown; logs kept as `kld_mkv_cpu_attempt1.log`,
  `m0_kld_stderr_attempt1.txt`.
- 128K `mkv_gpu128` prefill slowed from ~180 to ~4–11 tok/s for two ubatches (around 102K–106K tokens) while total CPU
  load was 97%, then recovered; it does not affect the logits. Prefill speeds of these arms are not a benchmark.
- The greedy decode in the agreement runs became repetitive (same backend name repeated); the selections are still
  real decode steps over the real context, but the decoded text is not a typical answer.

## Files

`m0_shadow.patch` (engine change, env-gated, not shipped), `build_noomp.bat`, `m0_run.py`, `shadow_c32k.csv`,
`shadow_c128k.csv`, `run_c32k.json`, `run_c128k.json`, `server_c32k.log`, `server_c128k.log`, `m0_kld.py`,
`arm_*.json`, `m0_kld.jsonl`, `m0_kld_tokens.json`, `kld_*.log`, `m0_kld128.py`, `build_vulkan.bat`,
`m0_shadow_rel.patch`, `m0_kld128.jsonl`, `m0_kld128_tokens.json`, `m0_kld_ref_control*.json*`. Both engine builds were
rebuilt without the M0 code afterwards.
