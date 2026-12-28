# omp-mistral-acp

Native Mistral Vibe ACP provider extension for [Oh My Pi (OMP)](https://github.com/can1357/oh-my-pi) using Mistral subscription auth and OMP host tools.

## Features

- Registers `mistral-acp/*` models directly in `/model`.
- Supports `/thinking` and `Shift+Tab` effort levels mapped to Vibe ACP reasoning modes.
- Loads dynamic models from `~/.vibe/model_catalog_cache.json` with built-in fallbacks.
- Routes tool execution through OMP host tools over a loopback HTTP MCP bridge (`127.0.0.1`).
- Strips `MISTRAL_API_KEY` and `MISTRAL_API_KEYS` from the child `vibe-acp` environment so requests use your Vibe subscription quota.
- Isolates subagent sessions and replays transcript digests cleanly on fresh or resumed turns.

## Prerequisites

- `vibe-acp` available on `PATH` (or configured via `VIBE_ACP_BIN` / `OMP_VIBE_ACP_AGENT`).
- Authenticated Mistral Vibe subscription (`vibe` login).

## Install

1. Install as an OMP plugin from GitHub:

   ```bash
   omp install github:bihius/omp-mistral-acp
   ```

2. Or copy `mistral-acp.ts` into `~/.omp/agent/extensions/`.

3. Or load the directory directly for a single run:

   ```bash
   omp -e /path/to/omp-mistral-acp
   ```

## Environment Variables

- `VIBE_ACP_BIN` — explicit path to the `vibe-acp` binary.
- `OMP_VIBE_ACP_AGENT` — fallback explicit path to the `vibe-acp` binary if `VIBE_ACP_BIN` is unset.

## Known Limits

- Vibe ACP enforces a 60s MCP tool timeout. This extension detaches long-running tool holds at 50s, cancels cleanly, and resumes on the next turn with `<tool_result>`.
