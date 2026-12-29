# Cursor chat storage (revisit)

Where Cursor actually keeps chats, and what `export_cursor_chat.py` reads.

## Primary source: agent-transcripts JSONL

Every agent chat writes:

```
~/.cursor/projects/<project-slug>/agent-transcripts/<chat-id>/<chat-id>.jsonl
```

`<project-slug>` is the workspace folder with `/` replaced by `-`, e.g. `projects-AI-Learning-Gems`.

Subagent transcripts live at:

```
.../agent-transcripts/<parent-id>/subagents/<subagent-id>.jsonl
```

The exporter searches **all** project slugs. `--list` and `--chat-id` work for any workspace, not only the one that is open.

**Flush lag:** Cursor often does not append mid-turn assistant JSONL lines until the turn ends. Exporting the *running* chat therefore includes the latest user message and whatever assistant text has been flushed; later tool-round bubbles from the same in-progress turn may be missing. Completed prior turns are complete.

## JSONL record shapes

Each line is one JSON object.

**User (human turn):**

```json
{"role":"user","message":{"content":[{"type":"text","text":"<timestamp>...</timestamp>\n<user_query>\n...\n</user_query>"}]}}
```

The exporter pulls the inner `<user_query>` text and the `<timestamp>` value. Wrapper tags are not written to the markdown.

**Assistant (may repeat many times per turn):**

```json
{"role":"assistant","message":{"content":[{"type":"text","text":"...visible reply..."},{"type":"tool_use","name":"Read","input":{}}]}}
```

Only `type=="text"` is kept. `tool_use` is dropped. Several assistant lines between two user lines are concatenated; they are still one turn.

**Turn end (ignored):**

```json
{"type":"turn_ended","status":"success"}
```

**Synthetic user bubbles (skipped by default):** Cursor injects follow-ups like "The beginning of the above subagent result is already visible..." and "Briefly inform the user about the task result...". These are not something the human typed. `--keep-synthetic` keeps them.

## Identifying the current chat

Best signal, in order:

1. **This session's agent store UUID**, shown in the system prompt as:
   `Current agent's store: .../AgentStores/cursor_agent_stores/<chat-id>/files`
   That directory is:
   `~/Library/Application Support/Cursor/AgentStores/cursor_agent_stores/<chat-id>/`
2. **Newest AgentStores directory** whose name is a UUID, that has a JSONL transcript, and whose `composerHeaders.isSubagent` is not 1. This is the script's auto-detect. It correctly prefers the running agent over some other window's jsonl mtime.
3. **Do not** pick "newest jsonl by mtime" as the first choice. A chat in another workspace can be larger and get fsync'd later even when it is not the chat you are in.

Sidebar titles and recency live in SQLite:

```
~/Library/Application Support/Cursor/User/globalStorage/state.vscdb
table composerHeaders (composerId PRIMARY KEY, isSubagent, recency, value JSON)
```

`value` includes `name`, `lastUpdatedAt`, `workspaceIdentifier`. `--list` and `--name` use this. Lookup is by primary key; it is fast.

Workspace `state.vscdb` files under `User/workspaceStorage/<hash>/` also have `composer.composerData` with `lastFocusedComposerIds`. Those IDs can be stale in multi-root workspaces. The exporter does not use them.

## What we do not read

`cursorDiskKV` in the same global `state.vscdb` stores composer bubbles as keys like `bubbleId:<chat-id>:<bubble-id>`. There are millions of rows. Prefix scans are too slow to use in this skill. The JSONL transcripts are the live agent conversation and are the source of truth.

Do not query `cursorDiskKV` from `export_cursor_chat.py`.

## Export layout

Default output:

```
.cache/chat-export/cursor/<chat-id>/conversation.md
.cache/chat-export/cursor/<chat-id>/meta.json
```

`conversation.md` delimiters:

```
========================================================================
TURN k / n
========================================================================

------------------------------------------------------------------------
USER
------------------------------------------------------------------------

...user text...

------------------------------------------------------------------------
ASSISTANT
------------------------------------------------------------------------

...assistant text...

========================================================================
END TURN k / n
========================================================================
```

`meta.json` has `chat_id`, `name`, `source`, `export_path`, `turns_in_transcript`, `turns_exported`, `line_count`.

## Antigravity chat storage (`export_antigravity_chat.py`)

Antigravity writes per-conversation JSONL logs under:

```
~/.gemini/antigravity-cli/brain/<chat-id>/.system_generated/logs/transcript_full.jsonl
~/.gemini/antigravity-cli/brain/<chat-id>/.system_generated/logs/transcript.jsonl
```

(The exporter also checks `~/.gemini/antigravity/brain/`.) `transcript_full.jsonl` is preferred because the compact `transcript.jsonl` can truncate long fields (`truncated_fields`).

Current conversation ID is injected into shell commands via `$ANTIGRAVITY_CONVERSATION_ID`. Titles and parent/subagent relationships (`metadata.parentConversationId`) are queried from the local `ConversationService` (`GetConversation` / `ListConversations`) when `$ANTIGRAVITY_LS_ADDRESS` and `$ANTIGRAVITY_CSRF_TOKEN` are set, falling back cleanly to disk-only if unreachable.

Record types:

- `USER_INPUT` (`source == "USER_EXPLICIT"`): user turn; inner `<USER_REQUEST>...</USER_REQUEST>` is extracted.
- `PLANNER_RESPONSE`: assistant turn; only non-empty `content` is kept (`thinking` and `tool_calls` are dropped). Consecutive responses between two user messages are merged.
- `GENERIC` (tool results), `SYSTEM_MESSAGE`, `CHECKPOINT`: omitted.

Default output:

```
.cache/chat-export/antigravity/<chat-id>/conversation.md
.cache/chat-export/antigravity/<chat-id>/meta.json
```
