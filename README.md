# gohan — FreeHand in Go

A Go port of the core of [microsoft/FreeHand](https://github.com/microsoft/FreeHand): **an agent harness that leaves
the decisions to the model.** The model gets a ~200-word runtime description, one `bash` tool, and control over its
own context (the transcript is a JSON file it may edit; an edit is adopted before the next call).

```
go build -o gohan ./cmd/gohan        # Go 1.26+
go test ./...                        # runtime, providers, auth, sessions, CLI
```

## Usage

```
gohan login                     # Continue with ChatGPT (Plus or Pro): browser sign-in with PKCE, tokens refreshed
gohan login openai|anthropic|openrouter|gemini|deepseek|kimi|qwen|zai|minimax|xai|groq|mistral [--default]
gohan status                    # which credentials there are
cd your/project
gohan                           # interactive session in this directory
gohan -c                        # continue the last session here (--resume ID to pick one)
gohan -p "fix the failing test" # headless: activity on stderr, the final reply on stdout
gohan -p "..." --json           # headless, one JSON event per line on stdout
git diff | gohan -p -           # the task is read from standard input
gohan --provider anthropic      # Claude through the Anthropic API (ANTHROPIC_API_KEY)
gohan --provider openai-chat --api-base https://openrouter.ai/api/v1 --model <id> --api-key-env OPENROUTER_API_KEY
gohan models [--sync]           # the models you can use (context windows and prices cached in models.json)
gohan sessions [list|export ID [-o page.md]|rm ID] [--all]
gohan check                     # small live requests that confirm the sign-in works
gohan doctor                    # offline environment self-check (no API calls)
gohan gc [--days 30] [--dry-run] # reclaim space under $GOHAN_HOME
```

Without a ChatGPT sign-in, the OpenAI API key is used: `OPENAI_API_KEY`, or the one saved with `gohan login openai`.
Every setting a session uses is in its `config.json` (each key documented in the file); user defaults live in
`$GOHAN_HOME/config.json`.

In an interactive session: Enter sends; while the model works, typed messages are queued for its next step and
Ctrl-C stops the turn (the model keeps what it had written). Ctrl-D quits. `!command` runs a command yourself and
shares its output with the model. `/help`, `/login` (interactive ChatGPT sign-in or API key setup), `/logout`,
`/model`, `/effort`, `/provider`, `/context` (edit the transcript in `$EDITOR`), `/compact`, `/copy`, `/status`.
When no credentials are configured yet, an interactive session launches `/login` setup automatically.

> **Alpha. gohan has no sandbox:** the model's commands run with your permissions and nothing asks first. Use a
> container or VM for code you do not trust, and read FreeHand's [security model](https://github.com/microsoft/FreeHand/blob/main/docs/security.md).

## What a session looks like on disk

`$GOHAN_HOME` (default `~/.gohan`) holds `auth.json` (0600), `config.json`, `models.json`, and one directory per
session under `sessions/<id>/`, laid out exactly as FreeHand's runtime directory:

```
prompt.md         system prompt; loaded once at startup
config.json       runtime settings; loaded once at startup
task.md           the task statement (first user message, with the <context> block)
transcript.json   what is sent to the model, rewritten after every turn; an edited file replaces the in-memory
                  transcript before the next call (reverted, with the error shown, if the API rejects it)
log/              journal.jsonl (every call/tool/note), harness.log, outputs/ (full tool outputs), result.md
.state/           meta.json (counters, hashes), transcript.last_good.json, last_error.txt
```

The call trace (every request as sent, every outcome, every context edit) is kept **beside** the session, in
`$GOHAN_HOME/trace/<id>/requests.jsonl`, where the model does not look for the context it removed.

## What is ported

| Area | Status |
|---|---|
| The loop (`runtime/agent.go`, `loop.go`) | one ReAct loop; stop conditions (`max_turns`, `max_cost_usd`), empty-reply retries, classifier refusals, cut-off replies, status line after every turn, queued messages |
| Model-controlled context | transcript edits adopted before each call and mid-turn (items appended this turn kept after the edit), token estimates that count images as images, rejected-edit rollback to the last accepted transcript, crash repair of unpaired tool calls |
| Providers | **OpenAI Responses** (SSE streaming and JSON, ChatGPT sign-in route), **Anthropic Messages** (plain HTTPS + SSE, thinking blocks with signatures, prompt-cache breakpoints, local image materialization, no SDK), **OpenAI-compatible Chat Completions** (per-vendor effort fields, reasoning round-trips, Mistral tool IDs, stream_options fallback); format conversion between all three |
| Retries | request retries (5xx, transport), stream retries, Retry-After, sign-in refresh on 401, unbounded waits for a lost network, actionable messages for refused local addresses and quota errors |
| Recovery | rejected images and rejected reasoning items stripped from the transcript instead of killing the run; context overflow → compaction |
| Compaction | opt-in rolling summaries (`compaction.enabled`), threshold from the context window, split summaries at a task boundary, archive of the replaced items |
| Auth | ChatGPT sign-in (dynamic client registration, PKCE, loopback callback, ID-token checks, rotating refresh tokens under a cross-process lock), API keys saved per environment variable, logout with revocation |
| Sessions | creation, continue/resume/fork/trash, titles, Markdown export, trust per folder, `<context>` block (environment, AGENTS.md/CLAUDE.md, Agent Skills) |
| CLI | interactive readline session (history, slash completion, interactive `/login` & `/logout` via `huh`, headless `-p` with `--json` events), `login/logout/status/models/check/sessions/doctor/gc` |

Deliberately **not** ported (they are interfaces around the same runtime): the rich terminal UI (prompt_toolkit),
the web interface and desktop app, ACP and MCP servers, GitHub Copilot and Vertex/Bedrock/Azure sign-ins, WebSocket
mid-turn steering, file snapshots and worktrees, HTML export, `stats`, `i18n`.

## Differences from the Python

- Home is `$GOHAN_HOME` (default `~/.gohan`), the session root env is `GOHAN_SESSION`, the sign-in service can be
  overridden with `GOHAN_AUTH_BASE`. Nothing reads or writes `~/.freehand`.
- Anthropic uses the Messages API directly over HTTPS with server-sent events (Go has no official SDK); the request
  body, cache breakpoints and stream assembly follow the Python provider.
- The bundled model-metadata catalog (1.4 MB) is not embedded: context windows come from a built-in table and from
  `models.json` (`gohan models --sync` also syncs prices and context windows from models.dev).
- `transcript.json` is written with sorted keys (Go maps); the Python preserves insertion order. Both are the same
  JSON value.
- The call trace stores each request in full instead of deduplicating items by hash.

## Layout

```
cmd/gohan/            the command: argument parsing, headless runner, JSON events, interactive session
internal/runtime/     the agent loop, bash tool, retry ladder, pricing, compaction, the three providers, auth glue
internal/auth/        auth.json store, ChatGPT sign-in and refresh, model listing
internal/session/     sessions on disk, user settings, the first message's context block
```

## License

MIT, as FreeHand. The prompt, the pricing table, the compaction design and the provider quirks are ported from
microsoft/FreeHand (Copyright (c) Microsoft Corporation); see `LICENSE` and `THIRD_PARTY_NOTICES.md`.
