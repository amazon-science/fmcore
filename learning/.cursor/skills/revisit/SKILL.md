---
name: revisit
description: >-
  Export a Cursor or Antigravity chat (current or any other) to the project cache as
  user+assistant turns only, then force-read the entire export. Use when the
  user says revisit, /revisit, export this chat, re-read the last N turns, or
  asks the agent to reload conversation history from JSONL transcripts.
disable-model-invocation: true
---

# Revisit

Export a Cursor chat from the on-disk JSONL transcripts, then read every line of that export. Tool calls are omitted. One user + assistant pair is one turn.

## Outline

- The user's command (verbatim)
- What this skill does
- Workflow (chat id, export, LINE_COUNT)
- Full-read mandate (1000, fallback 500, sequential)
- Exporting any other chat
- Verification

## The user's command (verbatim)

This is the user's command. Treat it as absolutely non-negotiable. These are the user's words, almost exactly as said:

> the current cursor chat it should export it into like a temp folder in slash TMP or whatever. It should export it. [...] the current chat, the absolute colon chat which is running. It should export it. [...] only the user. The turns and the assistant turns [...] pick it up from like wherever it's stored in uh the you know JSON lines or whatever in the true cursor directory [...] It should be configurable that I can say how many turns back it should go. The default should be 25 turns. And then you should export that and then you should write an instruction forcing the LLM to read it. As in whatever agent is there, absolutely must treat it. must make it very very very explicit that is absolutely non-negotiable that it must see the entire thing. It should read it with 1000 lines at a time. If that is too much, then it should fall back to 500 lines at a time, okay? And it should make those calls sequentially until every single damn line is Z. [...] It should work for any chat in uh cursor by the way, not just like your chat [...] I don't want the tool calls. only want the user whatever the user said and then the assistant response for like twenty five turns. So you know one user and assistant pair is like one turn. Put some delimiters also between the you know uh user and uh e between each turn put some sort of delimiter also

"Every single damn line is Z" means every single damn line is **read**. Sequential Read calls. No skimming. No sampling. No "I got the gist from the first page."

The read-mandate sentences again, with no ellipses, because this is the part that agents skip:

> whatever agent is there, absolutely must treat it. must make it very very very explicit that is absolutely non-negotiable that it must see the entire thing. It should read it with 1000 lines at a time. If that is too much, then it should fall back to 500 lines at a time, okay? And it should make those calls sequentially until every single damn line is Z.

## What this skill does

1. Find the JSONL transcript for the requested chat under `~/.cursor/projects/*/agent-transcripts/`.
2. Run `.agents/skills/chat-export/scripts/export_cursor_chat.py` to write user+assistant turns (default last **25**) to `.cache/chat-export/cursor/<chat-id>/conversation.md`.
3. **Read that file end to end** at 1000 lines per call, falling back to 500 if 1000 fails, sequentially, until the last line.

A **turn** is one user message plus the assistant reply that followed it. Consecutive assistant JSONL lines from tool-call rounds are merged into one assistant reply. `tool_use` blocks are dropped. Cursor-injected subagent follow-up bubbles are dropped unless `--keep-synthetic` is passed.

Do not paste the export into chat. Read it with the Read tool. The point is that the agent has actually seen every line.

Storage details: [reference.md](reference.md)

## Workflow

Copy this checklist and actually tick it:

```
Revisit Progress:
- [ ] Step 1: Resolve chat id (current store UUID, or --chat-id / --name)
- [ ] Step 2: Run scripts/export_chat.py (default --turns 25)
- [ ] Step 3: Read EXPORT_PATH and LINE_COUNT from stdout
- [ ] Step 4: Sequential Read of conversation.md, 1000 lines, fallback 500
- [ ] Step 5: Confirm last line number reached LINE_COUNT
- [ ] Step 6: Continue the user's actual request using that history
```

**Step 1 — chat id.** For the chat that is running right now, take the UUID from this session's "Current agent's store" path:

`.../Cursor/AgentStores/cursor_agent_stores/<CHAT-ID>/files`

That UUID is the chat id. Pass it as `--chat-id`. Do not guess from "newest jsonl mtime"; another Cursor window can have a newer file.

If the store path is missing, omit `--chat-id` and the script falls back to the newest AgentStores UUID that has a JSONL transcript and is not a subagent.

If the user named a different chat, use `--chat-id <uuid>` or `--name "substring"`. `--list` prints recent chats.

**Step 2 — export.** From the Git repository root (or via an absolute helper path):

```bash
python3 .agents/skills/chat-export/scripts/export_cursor_chat.py --chat-id <CHAT-ID> --turns 25
```

If the user said how many turns back, use that number. If they did not, use **25**. `--turns 0` exports the whole transcript.

Stdout looks like:

```
EXPORT_PATH=.cache/chat-export/cursor/<chat-id>/conversation.md
META_PATH=.cache/chat-export/cursor/<chat-id>/meta.json
LINE_COUNT=1209
TURN_COUNT=25
CHAT_ID=...
CHAT_NAME=...
SOURCE=...
```

Use the project Python if you are already in that env (`$(conda info --base)/envs/ai-learning-gems/bin/python`). The script is stdlib-only, so `python3` is enough.

**Step 3 — parse LINE_COUNT.** You need it for Step 4. If stdout is messy, read `meta.json`.

## Full-read mandate (absolutely non-negotiable)

This is the user's command. Whatever agent is there, absolutely must treat it. It is absolutely non-negotiable that it must see the entire thing. Read it with 1000 lines at a time. If that is too much, fall back to 500 lines at a time. Make those calls sequentially until every single damn line is Z (read).

Procedure:

1. `wc -l` the export (or use `LINE_COUNT` from stdout). That is `N`.
2. First Read: `path=EXPORT_PATH`, `offset=1`, `limit=1000`.
3. If that Read fails because 1000 is too much, immediately retry the **same offset** with `limit=500`. Then keep 500 as the page size for the rest of the file.
4. If 1000 worked, keep 1000 as the page size.
5. Next Read: `offset = previous_offset + page_size`. Same `limit`. **Do not parallelize.** Each Read must complete before the next starts.
6. Repeat until `offset > N`.
7. You are not permitted to start the user's actual follow-up work until the last page has been read. Reading is cheap. Pretending you read it is not allowed.

Worked example for a 1209-line export at page size 1000:

- Read offset=1, limit=1000
- Read offset=1001, limit=1000
- Stop (1001+1000 > 1209)

Worked example if 1000 failed, falling back to 500 on a 1209-line file:

- Read offset=1, limit=1000 → fail
- Read offset=1, limit=500
- Read offset=501, limit=500
- Read offset=1001, limit=500
- Stop

Forbidden:

- Reading only the first 100 lines
- Grep as a substitute for a full read
- Summarizing from `meta.json` without reading `conversation.md`
- Parallel Read calls of different offsets (the user said sequentially)
- Declaring the file "too long to read"

**Step 5 — confirm.** After the last page, you have seen every turn in the export. Then do whatever else the user asked (answer, continue work, hand off). If they only said "revisit", confirm chat name, turn count, export path, and that the full file was read. Do not dump the 25 turns back into chat.

## Exporting any other chat

This must work for **any** Cursor chat, not only the running one.

```bash
python3 .agents/skills/chat-export/scripts/export_cursor_chat.py --list
python3 .agents/skills/chat-export/scripts/export_cursor_chat.py --chat-id <UUID> --turns 25
python3 .agents/skills/chat-export/scripts/export_cursor_chat.py --name "IOAI-Report" --turns 10
python3 .agents/skills/chat-export/scripts/export_cursor_chat.py --turns 25
```

`--list` scans every `~/.cursor/projects/*/agent-transcripts/` folder, so chats from other windows and other workspaces show up. `--name` matches the sidebar title from Cursor's `composerHeaders` table.

## Exporting in Antigravity

For Antigravity chats (CLI or app), run `.agents/skills/chat-export/scripts/export_antigravity_chat.py` instead of `export_cursor_chat.py`. It reads `~/.gemini/antigravity-cli/brain/<chat-id>/.system_generated/logs/transcript_full.jsonl` (falling back to `transcript.jsonl` and `~/.gemini/antigravity/brain/`), auto-detects the running chat via `$ANTIGRAVITY_CONVERSATION_ID`, and writes `.cache/chat-export/antigravity/<chat-id>/conversation.md` + `meta.json` with the exact same delimiters.

```bash
python3 .agents/skills/chat-export/scripts/export_antigravity_chat.py --turns 0
python3 .agents/skills/chat-export/scripts/export_antigravity_chat.py --turns 25
python3 .agents/skills/chat-export/scripts/export_antigravity_chat.py --list
python3 .agents/skills/chat-export/scripts/export_antigravity_chat.py --chat-id <UUID> --turns 25
python3 .agents/skills/chat-export/scripts/export_antigravity_chat.py --name "substring" --turns 10
```

Only `USER_INPUT` (`<USER_REQUEST>` body, `USER_EXPLICIT` by default) and `PLANNER_RESPONSE` visible `content` are kept. Tool calls, tool results (`GENERIC`), `thinking`, `SYSTEM_MESSAGE`, and `CHECKPOINT` records are dropped.

The exact same **Full-read mandate** applies: read `EXPORT_PATH` end to end, sequentially, 1000 lines per call (fallback 500 if 1000 fails), until `offset > LINE_COUNT`.

## Verification

After export, before reading:

- `TURN_COUNT` matches the requested N (or all turns if the chat is shorter)
- `conversation.md` has `TURN k / n` banners and `USER` / `ASSISTANT` delimiters
- The file does not contain `"type": "tool_use"` (Cursor) or tool-call JSON payloads
- `SOURCE` is a real `.jsonl` under `~/.cursor/projects/` (Cursor) or `~/.gemini/antigravity*/brain/` (Antigravity)

## Files

- `.agents/skills/chat-export/scripts/export_cursor_chat.py` — Cursor exporter; stdlib only
- `.agents/skills/chat-export/scripts/export_antigravity_chat.py` — Antigravity exporter; stdlib only
- [reference.md](reference.md) — JSONL layouts, AgentStores, composerHeaders, flush lag
