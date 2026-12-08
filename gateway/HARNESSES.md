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
  stdio command in their MCP settings. Exact config keys not verified yet.

Suggested line for the frontier's instructions (CLAUDE.md / AGENTS.md):
> For read-heavy lookups (where is X implemented, what does this log say, list call sites) call `mnemo_ask` with file paths
> instead of reading large files yourself; verify its `path:line` citations before acting.

## B. Local model as the main model (fully offline)
- **Claude Code** (`~/.claude/settings.json` -> `env`): `ANTHROPIC_BASE_URL=http://127.0.0.1:11435`, `ANTHROPIC_AUTH_TOKEN=local`,
  `ANTHROPIC_MODEL` / `ANTHROPIC_DEFAULT_{OPUS,SONNET,HAIKU}_MODEL=<alias>`, and **`CLAUDE_CODE_ATTRIBUTION_HEADER=0`**
  (the per-request billing header otherwise changes the system prompt every turn and defeats any prefix cache).
  Tested 2026-12-09 with CLI 2.1.312 against the local engine: works (`/v1/messages`, streaming).
- **Codex CLI**: only `wire_api = "responses"` is accepted since 0.95.0; the engine serves `/v1/responses`.
  ```toml
  [model_providers.mnemonic]
  name = "mnemonic"
  base_url = "http://127.0.0.1:11435/v1"
  wire_api = "responses"
  env_key = "MNEMONIC_API_KEY"
  ```
- **OpenCode / ZCode / dsh**: add an OpenAI-compatible provider with base URL `http://127.0.0.1:11435/v1`.

## Optional: mnemo-gateway (`gateway/mnemo_gateway.py`)
For harnesses that cannot be configured to keep their prefix stable. Strips known per-request dynamic lines (Claude Code
billing header), pins requests to slots, and logs the first divergent position of consecutive prompts (LCP logger) so new
cache breakers can be found. Not needed when the engine runs with `--cache-disk` and the harness is configured as above.
