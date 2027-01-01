---
name: chat-export
description: Export learning conversations from Notion AI, Codex, Claude Code, Cursor, or Antigravity, and convert saved Notion, Claude.ai, or ChatGPT HTML chats to Markdown. Use for exporting, saving, backing up, or converting chat transcripts.
---

# Chat export

Keep subprocess temporary files in the project cache:

```bash
mkdir -p .cache/tmp
export TMPDIR="$PWD/.cache/tmp"
```

Use the `ai-learning-gems` conda environment. The paths below are relative to the Git repository root. Store exports under `.cache/chat-exports/<provider>/<session>/` unless the user chooses another location.

Native exporters save the archive and print the requested turns in the same call. Use `--no-read` when only storage was requested. Saved HTML and Notion MCP can retain full exports while the shared reader returns only the requested turns. Report source gaps honestly.

## Turn convention

One turn is a real user prompt plus all assistant responses until the next real user prompt. Commentary and final replies remain in that same turn. Revisit defaults to **30 turns** on every surface unless the user specifies N; `--turns 0` means all turns.

New Markdown exports include a `.turns.json` companion with the full parsed conversation and exact message boundaries. The Markdown view can contain only the selected N turns. Keep both files for reliable later range reads; never infer boundaries from headings quoted inside message text.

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
| Claude Code JSONL session logs | `scripts/export_claude_code_chat.py` |
| Saved ChatGPT HTML | `scripts/chatgpt_chat_html_to_md.py` |

## TODO

- Record other proposed new capabilities here for review before implementing them.

## Codex

```bash
python .agents/skills/chat-export/scripts/export_codex_chat.py --turns 30
python .agents/skills/chat-export/scripts/export_codex_chat.py --list
python .agents/skills/chat-export/scripts/export_codex_chat.py --session-id UUID --turns 30
```

The helper selects the current session through `CODEX_THREAD_ID` or `CODEX_SESSION_ID` and verifies transcript metadata. It follows the recorded continuation/ancestor chain and exact record/byte cutoffs, excluding abandoned tails. It deduplicates proven copies without collapsing real repeated prompts. Use an explicit ID or transcript only when deliberately selecting another conversation or recorded branch. It does not choose a chat by file size or modification time.

Default output is user and assistant messages with recorded compaction context. `--tools`, `--thinking`, and `--include-meta` add the corresponding stored records. `--out FILE` selects a new output file and preserves existing files. Exit status 2 identifies a partial export.

For Codex, the exporter recognizes the user’s attachment list (including `# Files pasted by the user:`) and native file references. An attached `.txt` in the configured Codex `attachments/` directory is saved as part of that user message. Other attachment types stay as local path, filename, or recorded ID references. Plain paths mentioned in conversation do not trigger file reads. New structured exports retain the paste when the original file later moves or disappears. When reading older Codex archives, the reader can recover a pasted file from the recorded attachment list if the original still exists. A missing, unreadable, or unsupported-location paste is reported as a gap.

It prints all selected turns together, with a final coverage footer. There is no mandatory fixed-page plan. If the harness reports clipping, recover only unread turn ranges from the same archive using `chat_turns.py --from-turn A --to-turn B`; do not re-export or repeat complete turns already read. A footer is insufficient if the tool reports that it removed text from the middle.

## Claude Code

```bash
python .agents/skills/chat-export/scripts/export_claude_code_chat.py --turns 30
```

Use `--session-id UUID` to select a known session explicitly. By default the exporter uses `CLAUDE_CODE_SESSION_ID` and looks in `$CLAUDE_CONFIG_DIR/projects/` or `~/.claude/projects/`. If the ID is missing or several parent transcripts match it, identify the intended session or pass `--transcript /path/to/<session-id>.jsonl`. The reader checks embedded session IDs and excludes child-agent traffic.

The export preserves recorded order, user and assistant text, attachment references, local command records, compaction boundaries and summaries. Tools and thinking blocks are excluded. Recovery covers the chosen parent file; separate session IDs and unrecorded history are not joined. `--turns 0` selects the full session. `--no-read` saves without printing the conversation. `--out FILE` chooses a new output path. The default is `.cache/chat-exports/claude-code/<session-id>/`. Read the `.turns.json` companion with `chat_turns.py` for a different range. Damaged rows are reported as partial (exit 2).

Saved **claude.ai website chats** use the HTML converter in the section below.

## Cursor and Antigravity

```bash
python .agents/skills/chat-export/scripts/export_cursor_chat.py --chat-id UUID --turns 30
python .agents/skills/chat-export/scripts/export_antigravity_chat.py --chat-id UUID --turns 30
```

Both support `--list`, `--name`, `--out DIRECTORY`, and `--turns 0` for the whole conversation. Supply the known current chat ID when available. Use the existing Revisit skill for context recovery and its complete-reading procedure.

The default is the last 30 user turns, with all intervening assistant responses. The full parsed conversation is retained in the companion archive. The export omits tool traffic. Cursor's `--keep-synthetic` and Antigravity's equivalent preserve injected user records when requested. Antigravity also supports `--prefer-compact` and `--include-subagents` for listing.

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
python .agents/skills/chat-export/scripts/notion_scraper.py "chat.html"
python .agents/skills/chat-export/scripts/notion_shared_chat_scraper.py "shared-chat.html"
python .agents/skills/chat-export/scripts/claude_chat_html_to_md.py "chat.html"
python .agents/skills/chat-export/scripts/chatgpt_chat_html_to_md.py "chat.html"
```

By default each conversion creates a new directory under the repository’s `.cache/chat-exports/` in `notion-html/`, `notion-shared-html/`, `claude-ai/`, or `chatgpt/`. The directory name starts with the input stem and has a unique suffix. It contains `conversation.md` and `conversation.md.turns.json`. A repeated conversion preserves earlier exports. Local image and attachment links in the converted messages resolve back to the source HTML’s directory. To choose a destination, create its parent directory and pass `-o path/to/transcript.md`. Check that output is nonempty and contains the expected roles. Saved HTML includes only what the page rendered, so virtualized earlier turns, collapsed tools, or attachments may be absent. Claude.ai supports `--no-status` for omitting status rows.


## Read the last N turns from a full export

```bash
python .agents/skills/chat-export/scripts/chat_turns.py "chat.html" --turns 30
python .agents/skills/chat-export/scripts/chat_turns.py "transcript.md" --turns 30
python .agents/skills/chat-export/scripts/chat_turns.py ".cache/chat-exports/notion/SESSION/events.jsonl" --turns 30
```

The reader uses original HTML message structure, Notion event types, or the Markdown's structured companion. Older Markdown without its companion needs the original HTML/events or a fresh export. Saved pages can still omit virtualized or unsaved earlier messages; the reader cannot recover content absent from the source.

Read all selected turns. If a tool clips the response, use absolute `--from-turn` and `--to-turn` ranges on that same archive. The legacy Codex `--page` flag is retained only for old callers; it is not the Revisit workflow.
