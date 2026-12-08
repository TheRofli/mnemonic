# step26 overnight — 2026-12-09 (MiniCPM5-15B-A2.5B Q4_K_exps, Ryzen 7 5800XT, DDR4-3200, Win11)

All numbers below trace to files in this folder. One machine. Screening runs unless stated.

## P0a — KV ablation, 16K depth (13.8K prefix, 128 teacher-forced tokens), Full-RAM, -t 6 -tb 14
Raw: `kv_ablation_raw/*.json`, summaries `kv_ablation.jsonl`, pairwise matrix `kv_matrix.json` (`kv_matrix.py`).
Determinism: llama_fp16 repeated -> KLD 0.00000 (noise floor is exactly 0).

KLD vs gold reference (llama.cpp, F32 KV, no flash-attn):

| arm | KLD mean | top-1 | decode tok/s @13.8K | prefill tok/s |
|---|---:|---:|---:|---:|
| llama F16 KV, no FA | 0.0254 | 96.1% | 10.34 | 60.3 |
| llama F16 KV + FA (old "stock" reference) | 0.0295 | 95.3% | 8.48 | 75.7 |
| **mneme-kv FP16 dense** | 0.0282 | 95.3% | 12.31 | 71.0 |
| llama q8_0/q8_0 + FA | 0.0314 | 96.9% | 6.64 | 27.8 |
| **mneme-kv K8V8 dense** | 0.0328 | 96.1% | **13.49** | 74.5 |
| llama q8_0/q4_0 + FA | 0.0573 | 93.0% | 5.26 | **19.9** |
| **mneme-kv K8V4 dense** | 0.0551 | 90.6% | 13.54 | 74.7 |
| **mneme-kv K8V4 dense + Hadamard** | 0.0495 | 91.4% | 13.53 | 74.2 |

Findings:
1. No mneme-kv kernel bug: mneme-kv is as accurate as llama.cpp in every matched pair (FP16 0.0282 vs 0.0295; K8V4 0.0551 vs 0.0573).
   The "10x worse than PR #7412" claim is refuted: PR #7412 numbers are short-context; at 14K depth stock q8_0/q4_0 = 0.057.
2. FP16 KV storage itself costs ~0.025 KLD at 14K depth for this model (F16-noFA vs F32-noFA). This is the practical floor.
3. K8 is nearly free (+0.002..0.005 over FP16). V4 is the expensive part (+0.025). Hadamard cuts K8V4 error by ~10% (flag works; step25 had0==had1 was a script artifact).
4. Speed: llama.cpp quantized KV on CPU is a trap (q8/q4: decode 5.3, prefill 19.9 tok/s vs F16 8.5/75.7).
   mneme-kv dense K8V8 = 13.5 tok/s decode at 14K (1.59x over stock F16+FA, 2.56x over stock q8/q4) with ~F16 quality.
Decision (proposed): default KV = mneme-kv dense **K8V8** (quality mode, 1.88x smaller than F16); K8V4+Hadamard = memory mode; sparse = opt-in >64K.

## P0b — prefill profile (where TTFT goes). `prefill_profile.jsonl`, MiniCPM5 Q4_K_exps, -t 6, FA on, F16 KV unless noted
pp tok/s for a 2048-token chunk at depth 0 and at depth 8K (identical tokens per config; one run each = screening).

| config | pp @0 | pp 2K->8K | pp @8K | @0/@8K |
|---|---:|---:|---:|---:|
| tb6 ub512 (≈ app default: -tb = zero-lag threads) | 107.8 | 66.2 | 47.2 | 2.28 |
| tb8 ub512 | 129.6 | 83.7 | 60.8 | 2.13 |
| tb16 ub512 (SMT) | 141.7 | 91.3 | 63.4 | 2.23 |
| **tb8 ub2048** | 137.2 | 84.3 | 63.1 | 2.18 |
| tb8 ub2048, repack (no -nr) | 112.3 | 75.7 | 57.0 | 1.97 |
| tb8 ub2048, OpenMP build | 142.5 | 88.5 | 59.8 | 2.38 |
| tb8 ub2048, KV q8_0/q4_0 | 65.4 | 21.1 | 12.5 | 5.24 |
| SSD 4600M, tb8 ub512 | 103.6 | 70.0 | 53.5 | 1.94 |
| **SSD 4600M, tb8 ub2048** | 122.9 | 79.2 | 58.1 | 2.12 |
| SSD 4600M, tb8 ub4096 | 123.9 | 79.2 | 58.2 | 2.13 |

Findings:
1. Attention dominates long prompts: per-token prefill cost is ~2.2x higher at 8K depth than at 0 (O(n^2)); at 24K the
   average depth is 12K -> TTFT is minutes no matter how fast the MoE GEMMs are. => the #1 TTFT lever is not recomputing
   prefixes (P1), not faster expert kernels.
2. Cheap, free wins applied to the app (RunPlanCalculator): -tb = physical cores (+20% @0, +29% @8K vs -tb 6),
   -ub/-b 2048 (+6% Full-RAM, +19% SSD-mode vs 512; 4096 adds nothing), keep -nr (repack -18%).
3. llama.cpp quantized KV on CPU: prefill 5x slower at 8K depth. Removed from the app's non-mneme fallback.
4. Load-to-ready: 5.1 s Full-RAM (8.5 GB), 2.3 s SSD-mode.

## P1 — persistent prefix KV for mneme-kv (new C++), `prefix_snapshot.jsonl`, `snapshot_mneme_console.log`
Problem found: with LLAMA_MNEME_KV=1 llama-server keeps 32-row scratch K/V tensors but full-size cell metadata, so
`/slots?action=save` would read past the tensors (save/restore of slots was unusable with mneme-kv).
Fix (engine/mneme_kv + engine/step26_mneme_kv_state.patch): MnemeKVEngine::save_state/load_state (pages from RAM pool or
NVMe slab + tail pages + Quest min/max, Q8 summaries rebuilt; restore replays the append-time pin/unpin order), C API
mneme_kv_save_state/load_state, bridge state_save/state_load, and llama_kv_cache::state_write_data/state_read_data branch.

MiniCPM5, 16,000-token prefix, mneme-kv dense K8V8, Full-RAM, server restarted between phases:

| | cold (full prefill) | after restart + restore |
|---|---:|---:|
| P+S1 wall | 229.9 s | 2.45 s (prompt_n = 1) |
| P+S2 (new suffix) wall | 228.8 s | **2.94 s** (prompt_n = 13) -> 78x |
| output identical to cold | — | **yes (S1 and S2, greedy 32 tok)** |
| snapshot size / save / restore | — | 302.5 MB / 0.57 s / 0.25 s |

=> TTFT for any repeated prefix (harness system prompt + tools, previously read files, resumed sessions) drops from
minutes to ~seconds, bit-exactly. GO.

## P1 — llama-mode snapshots (F16 + FA, stock kernels), same protocol
| | mneme-kv K8V8 | llama F16 + FA |
|---|---:|---:|
| snapshot size (16K tok) | 302.5 MB | 460.6 MB |
| restore | 0.25 s | 0.21 s |
| new-suffix TTFT after restart (vs cold) | 2.94 s (vs 228.8 s) | 6.23 s (vs 240.1 s) |
| bit-identical to cold run | S1 yes, S2 yes | **S1 NO**, S2 yes |
llama.cpp's CPU flash-attn output depends on batch composition (the restored run re-evaluates the last token alone);
mneme-kv dense attention was batch-invariant here. Determinism is a real advantage for an agent cache.

## Real harness: Claude Code CLI 2.1.312 against the LOCAL model only (no cloud, $0), via mnemo-gateway
- One `claude -p` turn = one /v1/messages request with a **15,960-token** prompt (system + tool schemas); cold prefill 302.6 s
  (52.7 tok/s, -tb 8 ub 2048 mneme-kv K8V8) -> 309 s wall for a one-word answer. This is the agent TTFT problem in one number.
- The per-request billing header (`x-anthropic-billing-header: ...`) is present in the system prompt; the gateway normalizer
  stripped it (normalized=1) — without that every request is a full re-prefill (as reported for Claude Code + llama.cpp).
- Gateway snapshot after run 0 failed with a connection reset: test-harness race (the script stopped the server while the
  gateway was still saving). Reproduced save via gateway + streaming /v1/messages in isolation: OK (3,872 tok, 161 ms).

## Native NVMe tier for llama-server's prompt cache (no gateway, no Python): engine/step26_prompt_cache_disk.patch
`--cache-disk DIR --cache-disk-gb N --cache-disk-min-new N`: prompt-cache states are written through to DIR (blob .kv + token
list .tok; the .tok marks a complete entry), indexed at startup, and searched together with the RAM tier by longest common
token prefix in server_prompt_cache::load(); superseded prefixes are deleted, LRU eviction by size. Slots that computed
>= min-new prompt tokens are persisted when the task finishes, so a restart resumes them. Only plain-text prompts without
LoRA / draft model / checkpoints are persisted. The app now passes these flags (keyed dir per model+KV format) only when the
engine binary advertises `--cache-disk-min-new` (old engines would refuse unknown flags).

## Incident (my mistake, 03:55)
While stopping my own test processes I used a regex filter (`claude.exe.*-p`, case-insensitive) that also matched child
processes of the Claude desktop app; they were terminated and the app restarted them (the device bridge reconnected).
Process cleanup from now on is by exact PID / exact command line of processes this session started.

### Native --cache-disk result (`disk_tier.jsonl`, `_disk_A/B/C.log`), MiniCPM5, mneme-kv K8V8, -tb 8 -ub 2048
A cold 16,023-token prefill 298.1 s -> auto-persisted 16,054 tokens, 288.5 MiB in 282 ms.
B fresh server: disk tier indexed 1 entry; first request restored it in 193 ms, computed 13 tokens; **3.25 s** total.
C fresh server, empty cache dir (reference): 299.5 s. **B == C output (bit-exact), TTFT ratio 0.0108 (92x).** GO.

## P3 / P4 decisions
- KV default (applied in RunPlanCalculator): Lossless -> mneme-kv dense **K8V8** (q8_0); Balanced/Turbo keep K8V4 (+Hadamard).
  Sparse page selection stays where the app already uses it (Balanced/Turbo at >=16K); recommendation: make sparse opt-in
  above 64K only, after the multi-hop fix (top-p page budget + dense fallback for retrieval heads), since agents are
  multi-turn shared-context workloads (SCBench) where fixed top-k pages fail.
- Disk: shared GGUF splits are already hard-linked by the author (qwen4 part 2: e5 == e6_q3k, verified with fsutil).
  Real duplication = Q3 variants (MiniCPM5 7.5 GB, Qwen4 16.5 GB part 1). Lossless GGUF compression is a dead end
  (Q4_K_M compresses ~1.02-1.04x). Nothing deleted; keeping one variant per model is the owner's call.
- Prefill attention roofline: at ~9K depth mneme-kv spends ~9 ms/token on attention = ~2.06 GFLOP/token -> ~230 GFLOPS,
  ~20% of Zen3 8-core FP32 peak. A tiled prefill attention kernel (Q-tile x K-page blocking, int8 QK with K8, fp32 PV)
  is the next big lever for every agent turn's new tokens (est. 2-3x on attention-dominated prefill). Not started tonight.

## P2 — draft-free n-gram speculation (`spec_bench.jsonl`), MiniCPM5 Full-RAM, -t 4 -tb 8, greedy
Workloads: (edit) rewrite a ~1.5K-token C++ file with one rename, full-file output (1,400 tokens); (answer) 400-token prose.

| spec | edit tok/s | edit wall | answer tok/s | output identical |
|---|---:|---:|---:|---|
| none | 16.6 | 97.4 s | 23.7 | — |
| ngram-simple | 36.0 (2.16x) | 52.2 s | 23.5 | yes |
| ngram-mod | **37.9 (2.28x)** | 50.1 s | — | yes |
(draft acceptance on edit: simple 1107/1197, mod 1059/1197.) GO for Full-RAM: the app now adds `--spec-type ngram-mod`
when no draft model is configured and the pool is Full-RAM (engine-capability gated). SSD mode pending measurement.

## mneme-kv prefill vs ubatch (`mneme_prefill_ub_console.log`), K8V8 dense Full-RAM, -tb 8
ub 512: 113.8 / 69.1 / 51.8 tok/s (@0 / 2K->8K / @8K); ub 1024: 111.1 / 69.9 / 52.0; ub 2048: 97.7 / 63.8 / 48.9.
Opposite of llama.cpp's FA path (ub 2048 best there): the mneme-kv attention path prefers ub 512 in Full-RAM.

## Real Claude Code, product path (engine `--cache-disk`, no gateway, CLAUDE_CODE_ATTRIBUTION_HEADER=0), `real_harness.jsonl`
| | wall | prompt computed |
|---|---:|---:|
| run 0, cold (first ever session) | 325.0 s | 15,960 tok (50.0 tok/s), persisted 287.3 MiB in 287 ms |
| run 1, server restarted, NEW session with a different question | **172.4 s** | 5,206 tok (restored 15,979 tok from disk in 197 ms, LCP 10,755) |
Captured requests (`harness/capture_claude.py`, fake endpoint, no generation) show why only 10,755 tokens matched:
system 5,669 chars + 16 tools (35,642 chars JSON) form the stable prefix, but this Claude Code setup sends a
**role=system "SessionStart hook additional context" message (21,570 chars, ~5.2K tokens) AFTER the user's prompt**
(a plugin's SessionStart hook). It is constant but sits behind the per-session text, so it is re-prefilled every session.
Fix: gateway rule `hoist_constant_context` moves such messages into the top-level system blocks (cacheable prefix).
Alternative without gateway: disable that hook for local-model sessions. Expected new-session TTFT after the fix:
~restore + user text (~100 tokens) instead of 136 s. (gwnative arm queued to measure.)

## Prefill-only expert tail-skip (LLAMA_MOE_TAIL_PREFILL_ONLY, step26 build), 16K deep-KLD protocol (`kv_ablation.jsonl`)
| arm | KLD vs llama F16+FA ref | top-1 | prefill tok/s (13.8K) |
|---|---:|---:|---:|
| step26 build, mneme K8V8 dense (control; == noomp build 0.03188, build is numerically identical) | 0.0319 | 97.7% | 72.8 |
| + prefill-only skip top_p 0.85 / min_k 8 | 0.0435 | 97.7% | 78.7 (+8%) |
| + prefill-only skip top_p 0.75 / min_k 6 | 0.0826 | 94.5% | 81.2 (+12%) |
Verdict: small TTFT gain, real quality cost baked into the KV cache (and into persisted snapshots). Not a default; kept as
an experiment flag. Prompt caching is worth ~100x more TTFT than this.

## Codex CLI capture: not done in the first attempt. Root cause found later: `subprocess.run(capture_output=True)` with an
inherited stdin (codex exec waits on a piped stdin) and pipes held by grandchildren. real_harness.py now closes stdin, writes
output to files, uses an isolated CODEX_HOME (no user MCP servers/auth) and kills only the exact PID tree on timeout.

## Prefill threads on the mneme-kv path (`mneme_prefill_ub.jsonl`), K8V8 dense, ub 512, Full-RAM
| -tb | @0 | 2K->8K | @8K | attn slowdown |
|---:|---:|---:|---:|---:|
| 8 | 113.8 | 69.1 | 51.8 | 2.20 |
| 12 | 121.3 | 80.2 | 61.5 | 1.97 |
| 16 | **123.0** | **85.0** | **65.5** | 1.88 |
SMT helps the mneme-kv attention kernel far more than llama.cpp's FA path (+23..26% vs +4..9% for -tb 16 over 8): the
kernel is latency-bound (scalar online-softmax steps, fp16->fp32 conversions), SMT hides that latency. At 8K depth the
mneme-kv path is now faster than stock llama.cpp FA at the same -tb (65.5 vs 63.4 tok/s).
Rough roofline at -tb 16: d0 = 8.1 ms/token, of which MoE matmuls ~7.2 ms (~5 GFLOP/token, ~0.6 TFLOPS);
going 1K -> 9K average depth adds 7.1 ms/token for 3.8 GFLOP of attention (~0.53 TFLOPS, ~45% of FP32 peak).
So a rewritten attention kernel can give at most ~1.3-1.5x at depth, not the 2-3x estimated earlier from the -tb 8 data.
App: `-tb` = all logical CPUs of the engine's zero-lag affinity mask (was: physical cores of the whole CPU).

## mneme-kv prefill vs ubatch in SSD mode (4.6 GB expert pool), -tb 8 (`mneme_prefill_ub.jsonl`)
ub 512: 90.9 / 60.1 / 45.4 tok/s; ub 2048: 81.4 / 55.2 / 43.4. Same direction as Full-RAM (its intra-ubatch causal block is
O(ub^2) scalar work). App: mneme-kv path uses ub 512 in both modes; llama.cpp FA path keeps ub 2048.

## P2 in SSD mode (`spec_bench.jsonl`, 4.6 GB pool), greedy, bit-identical outputs in every arm
| spec | edit tok/s | answer tok/s |
|---|---:|---:|
| none | 13.9 | 18.6 |
| ngram-simple | 26.7 | 18.5 |
| ngram-mod | **28.9 (2.08x)** | 18.5 |
| ngram-map-k | 26.7 | (see jsonl) |
Verification batches widen the expert union read from NVMe, but accepted drafts (1059/1197) still win 2x. App: ngram-mod
enabled in SSD mode too (still only when no draft model is configured and the engine supports it).

## MCP v0 end-to-end (`mcp_e2e.py` through `gateway/mnemo_mcp.py`, stdio JSON-RPC, local MiniCPM5, `mcp_delegations.jsonl`)
First attempt: empty answers (MiniCPM5's template opens `<think>` by default and the whole max_tokens budget went to
reasoning) and a JSON-RPC error on the 2nd call although the delegation itself succeeded (logged). Most likely cause, not
proven (the failed answer text was not kept): the result is written with ensure_ascii=False to a Windows pipe whose encoding
is the ANSI code page; a character outside it raises UnicodeEncodeError and the handler at mnemo_mcp.py:174 turns it into
an error response. Fixes: `chat_template_kwargs.enable_thinking=false` for worker
answers (+ reasoning_content fallback), UTF-8 stdio. Second run (fresh server process, engine `--cache-disk`):
| question over engine/llama-mneme-kv.cpp (9.8K-token prompt) | wall | prompt computed | answer |
|---|---:|---:|---|
| which function loads a saved mneme-kv state, what does it log on failure | 6.6 s | 3 tok (9,781 restored from NVMe) | correct, cites :470 / :476 |
| which env var selects the KV quant mode, accepted values | 5.8 s | 23 tok (9,758 cached) | correct, cites :296-305 |
The 1st delegation of the night on the same file cost 158 s of prefill; every later question about it costs ~6 s, also
after an engine restart. That is the economic core of the MCP: the frontier model sends paths, not file contents; the local
model reads them once per file version.

## Bug found: prompt cache never consulted for an EMPTY slot pinned with id_slot (upstream llama-server logic)
Real Claude Code through mnemo-gateway in `gwnative` mode (gateway only normalizes/hoists, engine `--cache-disk` persists):
run 0 cold 321 s (15,816 tok), run 1 after restart **349 s, all 15,956 tokens re-prefilled** although the 15,836-token state
was on disk. Cause: the gateway pins `id_slot`; in `server_slot_sched::select` an empty pinned slot gives
f_keep = 0/0 = NaN, `NaN < 0.5` is false, so `update_cache` stays false and neither the RAM nor the NVMe tier is looked up
(the native arm worked because without id_slot the empty slot is taken via the LRU branch, which sets update_cache).
Fix: `engine/step26_slot_pin_cache_fix.patch` (f_keep = 0 for an empty slot). Logs kept as `*_pinbug.*`; rebuild + rerun queued.

## Real Codex CLI 0.160.1 against the LOCAL model only (`real_harness.py codex native`, engine `--cache-disk`, no gateway)
`codex exec --skip-git-repo-check -s read-only -c model_provider="mnemo" -c model_providers.mnemo={...wire_api="responses"}`,
isolated CODEX_HOME, stdin closed. Server restarted between the runs (= new session on another day):
| | wall | prompt computed | answer |
|---|---:|---:|---|
| run 0, cold | 105.5 s | 6,758 tok (70.6 tok/s), persisted 6,902 tok / 124 MiB in 116 ms | "OK" |
| run 1, restart, NEW session, different prompt | **2.9 s** | 9 tok (restored 6,902 from NVMe in 75 ms, LCP 6,750) | "DONE" |
Codex's request prefix is stable across sessions (instructions + tools first, session id not in the prefix), so the
native NVMe tier alone gives 36x on its TTFT; no gateway needed. The earlier "Codex untested" was a harness bug
(codex exec waits on a piped stdin), not a Codex/llama-server incompatibility: /v1/responses works with wire_api="responses".

## P5 — "policy tax": what the app's zero-lag process policy costs (`policy_tax.jsonl`, `policy_tax.py`)
The app starts llama-server with -t 4 (HardwareProbe on 8 cores), IDLE_PRIORITY_CLASS, affinity = upper 4 cores / 8 logical
CPUs (0xFF00) and Windows 11 EcoQoS. All earlier step26 speeds were measured without that. Same Win32 calls as the app,
mneme-kv K8V8 dense, Full-RAM, ub 512, desktop idle. Prefill tok/s @0 / 2K->8K / @8K; decode tok/s at depth 10K / 256.
| arm | prefill | decode |
|---|---|---|
| **shipped**: mask 0xFF00 + idle + EcoQoS, -t 4 -tb 8 | 90.3 / 56.5 / 42.1 | 12.66 / 22.99 |
| shipped, repeat (noise check) | 89.9 / 56.3 / 42.0 | 12.72 / 22.88 |
| mask + idle, EcoQoS off | 90.1 / 56.5 / 42.1 | 13.80 / 24.17 |
| no policy, -t 4 -tb 8 (= idle-boost state) | 111.9 / 69.5 / 52.1 | 14.13 / 24.10 |
| no policy, -t 4 -tb 16 | 124.5 / 85.5 / 66.5 | 14.30 / 24.30 |
| no policy, -t 6 -tb 16 | 124.1 / 84.5 / 65.4 | 14.51 / 23.49 |
| no policy + EcoQoS, -t 6 -tb 16 | 122.9 / 85.3 / 65.8 | 14.15 / 23.36 |
| mask + idle + EcoQoS, -t 4 **-tb 16** (2 batch threads per allowed CPU) | 65.5 / 41.2 / 30.2 | 12.74 / 22.97 |
Reading (repeat differs by <0.5%, so these are real effects):
- The mask costs ~20% of prefill (4 physical cores instead of 8); EcoQoS costs 5-9% of decode under the mask, ~0-3% without.
- -t 4 is right for decode (-t 6: +1.5% at 10K, -3% at 256): decode is memory-bound.
- Oversubscribing batch threads is a trap (-27%): -tb must equal the CPUs the engine may use -> app `PrefillThreads` =
  logical CPUs of the mask (8 here, unchanged; 8 instead of 6 on a 6-core/12-thread CPU).
- New in the app: `IdleBoost` — after 4 s without keyboard/mouse input the engine gets all cores and EcoQoS off; the first
  input restores the zero-lag policy within 150 ms. Expected while the user waits for an agent: prefill +24%, decode +5..11%.
  The remaining gap to -tb 16 (another +11..28% prefill) needs runtime-adjustable batch threads (llama_set_n_threads via a
  server endpoint); not done tonight.

## Why Claude Code + hoist still re-prefilled everything (`harness/compare_dumps.py` on `--dump-dir` requests)
After the slot-pin fix the engine did consult the NVMe tier, yet run 1 re-prefilled 15,956 tokens again (gwnative2: 324 s
/ 323 s; gwnative3 run 0: 320 s). Diff of the two normalized requests: tools identical (16, same order), base system
identical, but the hoisted SessionStart-hook block differs at char 5,184 of ~21.3K: it embeds Claude Code's per-session
MCP status ("The following MCP servers are still connecting ..." vs "... require authentication before their tools can be
used: plugin:figma:figma"). Hoisting therefore moved the first difference from the END of the prompt (native arm: LCP
10,755 tokens, restored, 172 s) to ~2.7K tokens in (estimate from char counts), below the cache's f_keep >= 0.25 rule -> nothing restored.
Decision: hoisting is now opt-in (`--hoist`), off by default; the native path (no gateway) is the better one for Claude
Code today. Proper fix (not done): split the hook text into lines common to previous sessions (hoist) and volatile lines
(leave after the prompt) — needs 3 sessions to verify, ~16 min of runs. Practical lever now: a local-model Claude Code
profile with few MCP servers (the volatile part is their connection status).
