---
name: chat-export
description: Export learning conversations from Notion AI, Codex, Cursor, or Antigravity, and convert saved Notion, Claude.ai, or ChatGPT HTML chats to Markdown. Use for exporting, saving, backing up, or converting chat transcripts.
---

# Chat export

Keep subprocess temporary files in the project cache:

```bash
mkdir -p .cache/tmp
export TMPDIR="$PWD/.cache/tmp"
```

Use the `ai-learning-gems` conda environment. The paths below are relative to the Git repository root. Store exports under `.cache/chat-export/<provider>/<session>/` unless the user chooses another location.

Run the relevant helper so source content goes directly to disk. Report the output paths, turn/event counts, and retrieval gaps in chat. Reading an exported conversation is a separate task with its requested scope.

## Select the source

| Source | Helper |
| --- | --- |
| Codex stored JSONL | `scripts/export_codex_chat.py` |
| Cursor stored JSONL | `scripts/export_cursor_chat.py` |
| Antigravity stored JSONL | `scripts/export_antigravity_chat.py` |
| Notion AI private session | `scripts/notion_mcp_export.py` |
| Saved Notion app HTML | `scripts/notion_scraper.py` |
| Saved shared Notion HTML | `scripts/notion_shared_chat_scraper.py` |
| Saved claude.ai HTML | `scripts/claude_chat_html_to_md.py` |
| Claude Code JSONL session logs | TODO; no reader implemented |
| Saved ChatGPT HTML | `scripts/chatgpt_chat_html_to_md.py` |

The existing Claude converter handles saved **claude.ai web pages**. Claude Code stores coding-agent sessions as JSONL logs; this skill does not currently convert those logs.

## TODO

- Add a Claude Code JSONL reader after its scope is approved. Keep this separate from the existing claude.ai HTML conversion.
- Record other proposed new capabilities here for review before implementing them.

## Codex

```bash
python .agents/skills/chat-export/scripts/export_codex_chat.py --most-recent 25
python .agents/skills/chat-export/scripts/export_codex_chat.py --list
python .agents/skills/chat-export/scripts/export_codex_chat.py --session-id UUID --most-recent 25
```

The helper selects the current session through `CODEX_THREAD_ID` or `CODEX_SESSION_ID` and verifies transcript metadata. Use an explicit ID or transcript when deliberately selecting another conversation. It rejects ambiguous transcript matches.

Default output is user and assistant messages with recorded compaction context. `--tools`, `--thinking`, and `--include-meta` add the corresponding stored records. `--out FILE` selects a new output file and preserves existing files. Exit status 2 identifies a partial export.

It prints a complete reading plan. When the user asks to read the export, use the plan and the project's context-reuse instructions. Recover missing context while preserving decisions already established.

## Cursor and Antigravity

```bash
python .agents/skills/chat-export/scripts/export_cursor_chat.py --chat-id UUID --turns 25
python .agents/skills/chat-export/scripts/export_antigravity_chat.py --chat-id UUID --turns 25
```

Both support `--list`, `--name`, `--out DIRECTORY`, and `--turns 0` for the whole conversation. Supply the known current chat ID when available. Use the existing Revisit skill for context recovery and its complete-reading procedure.

The export contains user/assistant turns and omits tool traffic. Cursor's `--keep-synthetic` and Antigravity's equivalent preserve injected user records when requested. Antigravity also supports `--prefer-compact` and `--include-subagents` for listing.

## Notion AI sessions

The MCP helper talks directly to `https://mcp.notion.com/mcp` and streams events to files. It requires optional `mcp>=2.3` and `keyring` packages. Install them into the chosen project environment when this mode is needed.

```bash
python .agents/skills/chat-export/scripts/notion_mcp_export.py status
python .agents/skills/chat-export/scripts/notion_mcp_export.py find "topic" --lookback 7d
python .agents/skills/chat-export/scripts/notion_mcp_export.py export "session://SESSION_ID"
```

It accepts `session://<spaceId>/<sessionId>` and `session://<sessionId>`. When several search results could match the request, ask which session to export.

Only `login` opens a browser. If authorization is missing, run `login` in the background, give the user its authorization URL, and let them approve the Notion page. The loopback callback waits up to 10 minutes. Other commands fail promptly when sign-in is required.

Credentials remain in the existing `notion-mcp-export` OS keychain entry, with the existing permission-restricted file fallback. Export relocation preserves that authentication storage.

MCP export writes `events.jsonl`, `transcript.md`, and `transcript_full.md`. Report the summary and read-error count. Retry transient failed event retrieval before claiming completion.

Large Notion tool results can be offloaded inside Notion's sandbox. MCP returns only their previews. Injected context and skipped sequence numbers can occur. State these gaps when relevant.

## Saved chat HTML

Use `notion_scraper.py` for `data-agent-service-find-row` or the older `data-agent-chat-user-step-id` layout. Use `notion_shared_chat_scraper.py` for `notion-shared-chat-markdown`. Choosing the wrong layout can produce an empty transcript even with exit status 0.

```bash
python .agents/skills/chat-export/scripts/notion_scraper.py "chat.html" -o ".cache/chat-export/notion-html/transcript.md"
python .agents/skills/chat-export/scripts/claude_chat_html_to_md.py "chat.html" -o ".cache/chat-export/claude-ai/transcript.md"
python .agents/skills/chat-export/scripts/chatgpt_chat_html_to_md.py "chat.html" -o ".cache/chat-export/chatgpt/transcript.md"
```

Create the output directory first. The converters retain their explicit `-o` argument and next-to-input default for direct callers. Check that output is nonempty and contains the expected roles. Saved HTML includes only what the page rendered, so virtualized earlier turns, collapsed tools, or attachments may be absent. Claude.ai supports `--no-status` for omitting status rows.
