---
name: export-notion-chat
description: >-
  Export a Notion AI chat (agent session) to local files in full: every saved
  event as JSONL plus Markdown transcripts. Calls the hosted Notion MCP server
  directly from a CLI script, so chat content never enters the agent's context.
  Also handles the fallback: converting an HTML file the user exported from the
  Notion app into a Markdown transcript. Use when the user asks to export,
  download, save, back up, or dump a Notion AI chat, conversation, thread, or
  session, to find one by topic, or hands over a Notion .html / saved-page file.
---

# Export Notion Chat

## Core rule: never route chat content through your context

Do **not** export by calling Notion MCP tools (`notion-read-session-event`, etc.)
in chat and copying the output into a file. That burns context and truncates.
Always run the script, which talks to `https://mcp.notion.com/mcp` itself and
streams everything to disk. Read only the summary it prints.

The script lives next to this file. Run it from the `AI-Learning-Gems` root:

```bash
PY="$(conda info --base)/envs/ai-learning-gems/bin/python"
S=".cursor/skills/export-notion-chat/scripts/notion_mcp_export.py"
```

Dependencies in the `ai-learning-gems` env: `mcp>=2.3` and `keyring`. If an
import fails, run `"$PY" -m pip install "mcp>=2.3" keyring` (can take minutes).

## Workflow

```
- [ ] 0. Does the user already have an exported .html file? -> use FALLBACK, not step 1-3
- [ ] 1. Check auth (sign in if needed)
- [ ] 2. Get the session URL
- [ ] 3. Export
- [ ] 4. Report the summary and gaps
```

The MCP export (steps 1-3) is the default: it also captures tool calls/results.
Use the HTML fallback when the user already saved the chat from the app, or when
the MCP export cannot see it (e.g. it is not a visible session, or it is a
shared-chat link).


### 1. Check auth

Sign-in is a one-time step. On macOS the script keeps its own OAuth tokens in the
Keychain (service `notion-mcp-export`); on Linux without a keyring backend it
falls back to a `0600` file. It silently refreshes the 8-hour access token with
the cached refresh token. Cursor's Notion token is not reusable by scripts.

```bash
"$PY" "$S" status      # prints SIGNED IN / NOT SIGNED IN; never prints secrets
```

Skip straight to step 2 when it says `SIGNED IN`. Only the `login` command
ever opens a browser. Every other command fails fast with
`ERROR: Notion sign-in required` (exit 1) instead of waiting.

If `NOT SIGNED IN`, or a command printed that error, run `"$PY" "$S" login`
**in the background**. It opens a browser and waits up to 10 minutes on
`127.0.0.1:53682`. Tell the user to approve the Notion page now, and give them
the printed `https://mcp.notion.com/authorize?...` link in case no tab opened.
Success prints `Signed in.` On timeout, ask before retrying, or suggest the
user run `login` in their own terminal.

### 2. Get the session URL

Accepted forms: `session://<spaceId>/<sessionId>` or `session://<sessionId>`.
A bare session ID (UUID) also works if you prefix it with `session://`.

If the user describes the chat instead, search by topic:

```bash
"$PY" "$S" find "explicit songs like WAP" --lookback 2d
```

Output: one tab-separated line per chat (URL, last edited, title). Choose the
match yourself if exactly one title clearly fits; otherwise show the user the
titles and dates and ask which one. Topic search is a periodically refreshed
index, so a chat from the last few minutes may be missing. If nothing fits,
reword the query or widen `--lookback`, then ask the user for the chat URL.

### 3. Export

```bash
"$PY" "$S" export "session://<id>" 2>/dev/null          # default: ~/notion-exports/<sessionId>/
"$PY" "$S" export "session://<id>" -o "/path/out" 2>/dev/null
```

Keep `2>/dev/null`: stderr carries a per-event progress counter that wastes context.
Takes ~30 s for ~400 events. Re-running overwrites, which is how you refresh a
chat that has continued since the last export.

The default output is deliberately **outside any git repo**: Notion AI chats
are often private. Only write inside a repo if the user asks, and then warn
them it is not git-ignored unless you check `git check-ignore`.

| File | Contents |
|---|---|
| `transcript.md` | User and Notion AI messages only. Open this first. |
| `transcript_full.md` | Same, plus every tool call/result in `<details>` blocks |
| `events.jsonl` | One JSON object per event: `seq`, `type`, `tool_name`, `body` |

## Fallback: converting an HTML file the user exported

Two scripts in `AI-Learning-Gems/scripts/` turn a Notion chat saved as HTML
into a Markdown transcript. Both need `beautifulsoup4` in the
`ai-learning-gems` env (`"$PY" -m pip install beautifulsoup4` if the import
fails). Each prints a `Wrote N chars → PATH` line; keep it visible.

**Pick the script by the file's markers.** There are two scripts; each
reads a different page layout. Check before running:

```bash
F="path/to/chat.html"
for m in data-agent-service-find-row notion-shared-chat-markdown data-agent-chat-user-step-id; do
  printf "%-30s %s\n" "$m" "$(grep -Eo -- "$m" "$F" | wc -l)"; done
```

| Marker found | Layout | Script |
|---|---|---|
| `data-agent-service-find-row` | Chat saved from the logged-in app (**File → Save Page As…**; first line has `saved from url=...app.notion.com/chat?t=...`) | `scripts/notion_scraper.py` (**tested**) |
| `notion-shared-chat-markdown` | Public shared-chat page ("shared by ...") | `scripts/notion_shared_chat_scraper.py` (not yet tested on a shared page) |
| `data-agent-chat-user-step-id` | Older shared-chat DOM | `scripts/notion_scraper.py` claims support (not yet tested) |
| none | Not a chat save | Ask the user to re-save the chat tab, or give the chat link for the MCP export |

**Do not run `notion_shared_chat_scraper.py` on an app-page save.** On
`NeurIPS 2026 Sydney visa steps _ Notion.html` it exits 0 but writes a
1-byte empty file: it looks for a shared-chat container that app saves lack.
Always check the output size; `Wrote 1 chars` means wrong script.

```bash
"$PY" scripts/notion_scraper.py "path/to/chat.html" -o ~/notion-exports/<name>/transcript.md
```

(Both scripts take the same `FILE.html -o OUT.md` arguments. Omit `-o` to
write `<basename>.md` next to the `.html`.) Output: turns as
`# User (October 4 at 10:01 PM)` and `# Assistant` headings, with formatting,
tables, code and links preserved.

**Verify, don't assume.** Check that turn counts are non-zero, and spot-check
that visible text survived:

```bash
grep -c '^# User' OUT.md; grep -c '^# Assistant' OUT.md; tail -20 OUT.md
```

Tested result (`notion_scraper.py`, visa chat, 1.5 MB app save): 135k chars,
34 user / 68 assistant turns, ~1 s. Comparing every visible text chunk of 40+
chars in the HTML against the transcript: 670 of 674 present.

**Limitations to tell the user:**

- **Only what the page rendered.** Turns Notion never rendered (scrolled out
  of the DOM), collapsed tool output, and file attachments are absent. There
  is no JSONL / tool-traffic variant, and no completeness summary like the MCP
  export prints.
- **Stale if re-saved.** Assume the file reflects the moment it was saved.
  Re-export from the app for the current version.
- **Edit-reference cards are dropped** by `notion_scraper.py`. When the
  assistant edited a Notion page, the one-line card summarizing the edit
  (e.g. "Recorded your confirmed Sydney registration and receipt details") is
  missing. These were the 4 missing chunks in the test. The surrounding reply
  text is kept.
- **Noise:** inline "Worked for Xm Xs" status lines appear as their own
  assistant turns (24 of the 68 in the test). Harmless.
- Do not modify either script to fix these without the user's go-ahead.

## Report (MCP export)

The script ends with an `=== EXPORT SUMMARY ===` block. Report from it; do not
open the export files just to verify. Tell the user:

- the output folder and the event count;
- whether `read errors` is 0 (if not, re-run; failures are per-event and transient);
- the **known gaps** below that apply.

To answer questions about the chat afterwards, `grep`/`Read` targeted parts of
`transcript.md`. Never read `transcript_full.md` or `events.jsonl` whole.

## Known gaps (state these to the user)

- **Offloaded tool results.** Large tool outputs (web crawls, bash) were saved
  as files inside Notion's agent sandbox. The API returns only a ~2,000-char
  preview. The summary counts these. They cannot be recovered via MCP.
- **Injected context.** Early `user.message` events (setup instructions,
  timestamps, skill text) were added by Notion, not typed by the user. The
  user's first real message usually follows them.
- **Sequence gaps** (e.g. 1, 2, 3, 5) are normal: uncommitted events are skipped.
- **Access.** Only sessions the signed-in Notion user can see are exportable.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `OAuth failed: timed out` | User did not approve in time. Re-run `login`. |
| `Address already in use` on login | An old `login` is still running. Find it with `lsof -i :53682` and stop it. |
| `ERROR: Notion sign-in required` | Refresh token expired or revoked (e.g. after long disuse). Run `login`. |
| Sign-in keeps failing oddly | `"$PY" "$S" logout` (clears Keychain entry + client registration), then `login`. |
| `No keychain` in `status` | `keyring` is missing: `"$PY" -m pip install keyring`. Without it, tokens fall back to a 0600 file. |
| `No tool matching '...'` | Notion renamed a tool. Run `"$PY" "$S" tools` and update `resolve(...)` in the script. |
| Event listing parses 0 events | Response format changed. Run `"$PY" "$S" call list-session-events '{"session_url":"...","count":3}'` and fix `EVENT_LINE` in the script. |
| HTML file has no chat markers | Not a chat export, or a new Notion layout. Ask the user to re-export (Save Page As / Share). |
| `ModuleNotFoundError: bs4` | `"$PY" -m pip install beautifulsoup4`. |
| HTML output has 0 turns | The file may be a plain Notion page export. Ask the user for a chat save. |

`call TOOL '{json}'` invokes any Notion MCP tool directly. Use it for one-off
debugging; do not use it to export content.
