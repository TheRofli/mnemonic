# Connecting agent harnesses to mnemonic (step26 draft, 2026-12-09)

Two ways to use the local model. Both rely on the engine's persistent prompt cache (`--cache-ram` + `--cache-disk`,
see `engine/step26_prompt_cache_disk.patch`): without it every agent turn re-reads a 15-25K-token system prompt
(Claude Code: 15,960 tokens = ~5 min of CPU prefill). With it, a repeated prefix is restored from NVMe in ~0.2-0.3 s.

## A. Delegation (recommended): frontier model orchestrates, mnemonic is an MCP worker
The frontier decides what to delegate from the tool descriptions (no trained router). Pass file paths, not contents.

Server: `python gateway/mnemo_mcp.py` (stdio). Env: `MNEMO_URL` (engine or gateway, default `http://127.0.0.1:11435`),
`MNEMO_ROOTS` (allowed folders, `;`-separated on Windows), `MNEMO_DELEGATION_LOG` (jsonl dataset of every delegation).

- **Claude Code**: `claude mcp add mnemonic --env MNEMO_ROOTS=D:\work -- python D:\Research\moe-ssd-cpu\gateway\mnemo_mcp.py`
- **Codex CLI** (`%USERPROFILE%\.codex\config.toml`):
  ```toml
  [mcp_servers.mnemonic]
  command = "python"
  args = ['D:\Research\moe-ssd-cpu\gateway\mnemo_mcp.py']
  env = { MNEMO_ROOTS = 'D:\work', MNEMO_URL = "http://127.0.0.1:11435" }
  ```
- **OpenCode** (`opencode.json`): `"mcp": { "mnemonic": { "type": "local", "command": ["python", "D:/Research/moe-ssd-cpu/gateway/mnemo_mcp.py"] } }`
- **ZCode**, **DeepSeek Harness (dsh)**: both list MCP support (dsh: "Everything is a Plugin", mcp package); register the same
  stdio command in their MCP settings. Exact config keys not verified yet (both are desktop apps on this PC; not driven
  unattended). The `deepseek` command on this PC is `hermes -p deepseek` (Hermes agent profile): same stdio command.

Verified 2026-12-09 (`experiments/step26_overnight_2026-12-09/mcp_e2e.py`): two questions about a 9.8K-token source file,
answers correct with `path:line` citations, 6.6 s and 5.8 s per question once the file's prefix is cached (also after an
engine restart, via `--cache-disk`). The worker disables the model's thinking (`enable_thinking=false`): short factual
answers, no reasoning budget burnt.

Suggested line for the frontier's instructions (CLAUDE.md / AGENTS.md):
> For read-heavy lookups (where is X implemented, what does this log say, list call sites) call `mnemo_ask` with file paths
> instead of reading large files yourself; verify its `path:line` citations before acting.

## B. Local model as the main model (fully offline)
- **Claude Code** (`~/.claude/settings.json` -> `env`): `ANTHROPIC_BASE_URL=http://127.0.0.1:11435`, `ANTHROPIC_AUTH_TOKEN=local`,
  `ANTHROPIC_MODEL` / `ANTHROPIC_DEFAULT_{OPUS,SONNET,HAIKU}_MODEL=<alias>`, and **`CLAUDE_CODE_ATTRIBUTION_HEADER=0`**
  (the per-request billing header otherwise changes the system prompt every turn and defeats any prefix cache).
  Tested 2026-12-09 with CLI 2.1.312 against the local engine: works (`/v1/messages`, streaming).
- **Codex CLI**: only `wire_api = "responses"` is accepted since 0.95.0; the engine serves `/v1/responses`.
  Tested 2026-12-09 with codex-cli 0.160.1: cold 105 s (6,758-token prefix), new session after an engine restart **2.9 s**
  (prefix restored from `--cache-disk` in 75 ms). A profile keeps your normal provider untouched: `codex -p mnemonic`.
  ```toml
  [model_providers.mnemonic]
  name = "mnemonic"
  base_url = "http://127.0.0.1:11435/v1"
  wire_api = "responses"
  env_key = "MNEMONIC_API_KEY"

  [profiles.mnemonic]
  model = "minicpm5"            # the engine's --alias
  model_provider = "mnemonic"
  ```
  (tested with the same settings passed as `-c` overrides; `-c model_context_window=60000` silences the
  "model metadata not found" fallback.)
- **OpenCode / ZCode / dsh**: add an OpenAI-compatible provider with base URL `http://127.0.0.1:11435/v1`.

## Optional: mnemo-gateway (`gateway/mnemo_gateway.py`)
For harnesses that cannot be configured to keep their prefix stable. Strips known per-request dynamic lines (Claude Code
billing header), optionally (`--hoist`, off by default) moves SessionStart-hook context placed after the user turn into
the system prefix, pins requests to slots, and logs the first divergent position of consecutive prompts
(LCP logger) so new cache breakers can be found. Pinning needs `engine/step26_slot_pin_cache_fix.patch` (without it an
empty pinned slot never consults the prompt cache). Not needed for Codex. Claude Code: run the engine with `--cache-disk`
and `CLAUDE_CODE_ATTRIBUTION_HEADER=0`; do not hoist: its SessionStart-hook message embeds the per-session MCP connection
status ("servers still connecting / require authentication"), so it is not constant (measured 2026-12-09). Fewer MCP
servers in the local-model profile = a more stable prompt.
