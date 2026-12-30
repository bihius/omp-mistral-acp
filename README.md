# omp-mistral-acp

Native Mistral Vibe ACP provider extension for [Oh My Pi (OMP)](https://github.com/can1357/oh-my-pi) using Mistral subscription auth and OMP host tools.

[![Release](https://img.shields.io/badge/release-v0.1.0-blue)](https://github.com/bihius/omp-mistral-acp/releases)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## Why

- **Subscription auth, not API keys.** Strips `MISTRAL_API_KEY` and `MISTRAL_API_KEYS` from the child `vibe-acp` environment so requests use your Vibe subscription quota.
- **Native OMP host tools.** Routes tool execution through a local loopback HTTP Model Context Protocol (MCP) server (`127.0.0.1`), keeping OMP's built-in tools available inside Vibe sessions.
- **No 60s tool timeout.** Vibe ACP enforces a 60s MCP tool timeout. This extension detaches long-running calls at 50s, cancels cleanly, and resumes on the next turn with `<tool_result>`.

## Quick Start

1. Log in to Mistral Vibe:

   ```bash
   vibe login
   ```

2. Install the plugin:

   ```bash
   omp install github:bihius/omp-mistral-acp
   ```

3. Start `omp`, pick a `mistral-acp/*` model with `/model`, and set effort with `/thinking` or `Shift+Tab`.

### Alternative installs

- Copy `mistral-acp.ts` into `~/.omp/agent/extensions/`.
- Load the directory for a single run: `omp -e /path/to/omp-mistral-acp`.

## Example Session

Illustrative terminal flow:

```text
$ omp

/model
> mistral-acp/mistral-5-0-flash

/thinking
> high

You: Read package.json and summarize the dependencies.

[tool] read(package.json)
[tool_result] { "peerDependencies": { "@oh-my-pi/pi-ai": "*", ... } }

Assistant: The extension peer-depends on @oh-my-pi/pi-ai and
@oh-my-pi/pi-coding-agent, both pinned to "*".
```

## Models

Models load dynamically from `~/.vibe/model_catalog_cache.json`. When the cache is missing, these 8 built-in fallbacks from `MODELS` in `mistral-acp.ts` are used:

| id | name | contextWindow | maxTokens | input | efforts | defaultLevel |
|---|---|---|---|---|---|---|
| `mistral-5-0-flash` | Mistral 5 Flash (Preview) | 1,048,576 | 64,000 | text, image | low, high, max | high |
| `mistral-large-4-0` | Mistral Large 4 | 1,048,576 | 64,000 | text, image | low, medium, high | medium |
| `mistral-5-0-nano` | Mistral 5 Nano (Preview) | 1,048,576 | 64,000 | text, image | low, high, max | low |
| `mistral-medium-latest` | Mistral Medium 3.5 | 262,144 | 64,000 | text, image | high | high |
| `deepseek-v4-1-flash-1017` | DeepSeek V4.1 Flash (Mistral Hosted) | 1,048,576 | 64,000 | text, image | low, high, max | high |
| `zai-glm-5-3` | GLM 5.3 (Mistral Hosted) | 1,048,576 | 64,000 | text | low, high, max | high |
| `zai-glm-5-3-flash` | GLM 5.3 Flash (Mistral Hosted) | 1,048,576 | 64,000 | text, image | low, high, max | high |
| `zai-glm-5-3-flash-vibe-free` | GLM 5.3 Flash Vibe Free (Mistral Hosted) | 262,144 | 64,000 | text, image | low, high, max | high |

## Prerequisites & Environment Variables

- **`vibe-acp` on `PATH`** — or set `VIBE_ACP_BIN` / `OMP_VIBE_ACP_AGENT` to an explicit binary path.
- **Authenticated `vibe` subscription** — run `vibe login` first.
- **OMP / Bun runtime** — the extension uses `Bun.serve` for the loopback HTTP Model Context Protocol (MCP) server and `Bun.which` to locate `vibe-acp`.
- **`MISTRAL_API_KEY` / `MISTRAL_API_KEYS` are stripped** from the child `vibe-acp` process so it uses subscription quota instead of API keys.

## Known Limits & Troubleshooting

- **60s `vibe-acp` MCP tool timeout.** Long-running tool calls detach at 50s, cancel cleanly, and resume on the next turn with `<tool_result>`.
- **`vibe-acp binary not found`.** Check that `vibe-acp` is on your `PATH`, or set `VIBE_ACP_BIN` / `OMP_VIBE_ACP_AGENT` to the full binary path.

## Disclaimer

This is an independent community project, not affiliated with Mistral AI. Using it with a `vibe` account is subject to the provider's terms of service.
