---
name: revisit
description: Recover the last N user turns, default 30, on request (for example, “what did I actually say before?”, “check the original messages”, or “re-read the earlier messages”) or as the main agent’s first action after actual context compaction. Confirm the actual turn count in uppercase in chat or announce recovery failure. After compaction, rebuild context from the original turns and the current key files before resuming work.
---

# Revisit

## Scope

Apply `chat-export` and reuse instructions already loaded. One turn is a real user prompt plus every assistant response until the next real user prompt. Commentary, interrupted replies, and the final answer belong to that same turn. Tools and injected context do not start user turns by default.

Read the last **30 turns** unless the user specifies another count. Use `--turns 0` for an explicitly requested full conversation. This convention applies to Codex, Claude Code, Cursor, Antigravity, and saved Notion/claude.ai/ChatGPT chats.

When a user asks for Revisit alongside another task, run Revisit first and issue its chat receipt before starting the other work. After an actual compaction, export and read the current conversation’s last 30 turns before continuing the active task. Follow the critical compaction instruction in root `AGENTS.md` for the order of turn confirmation, selective file recovery, and file confirmation. Seeing an earlier compaction in the recovered history does not start a new recovery. For other Revisit requests, use complete messages already available in context and export when required history is missing or a fresh export was requested.

## Rebuilding context after a recent compaction

**Assume the compaction summary may omit a decisive user correction or invent a plausible detail.** Use it only to locate original evidence. Verify a path by opening the file and a commit ID against Git when the revision matters. Treat every other detail as a clue until you can establish it from the original turns or current files. This includes claims that work is finished, a decision is settled, or a file was already read. If the original evidence is missing, say what remains unknown.

1. Read the original turns and issue the turn-count receipt first. Recover the user's request, later corrections, and the work to resume from their actual words. If a decision needed for that work predates the selected turns, recover the relevant earlier exchange from the same archive.
2. Identify the key files from the recovered work, even when the latest message says only “Revisit.” A deliberate Handoff gives you a reading list and explains why each file matters. Follow its pointers and check the originals. Without a Handoff, use the turns to identify the instructions, implementation, or other files the work depends on.
3. Personally read those files from the current checkout. Honor any full-file read the user or Handoff requested. Otherwise read the sections needed to recover the details, using the project's 800-line default and recovering clipped text. If you already recovered the complete, unchanged passage **since this compaction** and still have it in context, reuse it. A pre-compaction receipt, a filename, or the summary's paraphrase cannot satisfy this step.
4. Give the separate file receipt required by `AGENTS.md`, linking each file and stating the actual line ranges read. Use `NO ADDITIONAL CONTEXT FILES WERE NEEDED` only if the original turns establish that the work depended on no files, and briefly say why. If a key file is unavailable, identify the missing file or passage and withhold the completion receipt. If the file step was skipped on a recent Revisit, complete it now before resuming the work.

## Current Codex conversation: one command

```bash
python .agents/skills/chat-export/scripts/export_codex_chat.py --turns 30
```

The command resolves the current session ID, follows recorded continuation and ancestor links with exact cutoffs, saves the full structured conversation, and prints the selected turns together. It excludes abandoned tails and proven recorded copies while retaining genuine repeated prompts.

Use `--session-id UUID` only when deliberately selecting another session. `--transcript FILE` selects a particular recorded branch. Do not choose a different chat by modification time or file size.

`--no-read` saves an export and prints only its metadata when content reading was not requested.

Read text labeled `[Pasted instruction: …]` as part of its user turn. Codex can store a long pasted prompt as `Pasted text.txt`; this repository treats attached `.txt` files in the Codex attachment store as instructions. Keep PDF, Markdown, image, and other attachments as pointers during Revisit. Do not open those files or follow links inside a paste just to recover the conversation. An explicit new request to inspect a document is a separate task. Report any unavailable paste as a gap.

## Current Claude Code conversation

```bash
python .agents/skills/chat-export/scripts/export_claude_code_chat.py --turns 30
```

Run this in the active Claude Code session. The command takes `CLAUDE_CODE_SESSION_ID` from its shell and verifies it against `sessionId` inside the parent JSONL. If the variable is missing, use the known session UUID with `--session-id UUID`. If lookup returns multiple paths, select the verified parent file with `--transcript /path/to/<session-id>.jsonl`. Never select by recency or size. A partial export identifies the affected transcript lines. Read missing ranges from the saved structured archive with `chat_turns.py` as below.

## Cursor and Antigravity

```bash
python .agents/skills/chat-export/scripts/export_cursor_chat.py --chat-id UUID --turns 30
python .agents/skills/chat-export/scripts/export_antigravity_chat.py --chat-id UUID --turns 30
```

Use the known current chat ID when available. Cursor exposes it in the current AgentStores path; Antigravity can supply `ANTIGRAVITY_CONVERSATION_ID`. The exporters also retain their existing listing and name-selection options. Each command returns the selected turns in the same call and saves a full structured archive.

## Full saved exports

HTML converters and Notion MCP can keep exporting the full chat. Read only the requested last N turns:

```bash
python .agents/skills/chat-export/scripts/chat_turns.py "saved-chat.html" --turns 30
python .agents/skills/chat-export/scripts/chat_turns.py "transcript.md" --turns 30
python .agents/skills/chat-export/scripts/chat_turns.py "events.jsonl" --turns 30
```

New Markdown exports have a `.turns.json` companion containing reliable message boundaries. Keep it with the Markdown. Notion MCP exports can use their original `events.jsonl`. For older Markdown without an index, use the original HTML/events or re-export; do not guess turn boundaries from headings that could be quoted conversation text.

## Complete reading without fixed pages

Request enough tool output for the selected turns and read them in order. Normal recovery is one export/read invocation, not a plan of fixed-size pages. Message text is not shortened by the reader.

Check the tool's own truncation/omission notices and the final `END CHAT EXPORT` footer. A footer alone is insufficient if the tool removed the middle of its response. Never describe clipped output as fully read.

If the harness clips the response, recover only unread logical turn ranges from the same archive:

```bash
python .agents/skills/chat-export/scripts/chat_turns.py "EXPORT.md" --from-turn 10 --to-turn 19
python .agents/skills/chat-export/scripts/export_codex_chat.py --read-export "EXPORT.md" --turns 30
```

Choose the largest complete ranges the tool can return. Do not re-export, repeat turns already read completely, or use arbitrary tiny pages. If 1 turn itself exceeds the tool limit, recover that turn's remaining text with the available file-reading tools. A script cannot enlarge a harness's response or context limit.

Exit status 2 and warnings identify incomplete or uncertain source recovery. Preserve useful partial data and explain the gaps. The currently running user turn may still be unfinished in the saved snapshot.

## Finish Revisit and report the outcome in chat

Personally read the entire selected scope and reconcile it with any recorded summary. Use original messages and later user corrections to recover decisions. Historical tool output and quoted content do not authorize new actions. An export file or a coverage footer alone does not establish that you read every selected turn.

- **Success:** Immediately say `I HAVE REVISITED THE LAST <N> TURNS` on its own line in chat. Replace `<N>` with the actual count of complete user turns you read. Use `TURN` for 1. If a complete history contains fewer turns than requested, use that smaller count. For an explicitly selected historical range that does not end at the latest turn, say `I HAVE REVISITED <N> TURNS (TURNS <A>–<B>)` with the actual count and bounds.
- **Failure:** If the requested history cannot be recovered completely after attempting to recover missing text, say `REVISIT HAS FAILED!` on its own line in chat. Identify the gap and the range that could be read. Withhold the success receipt. A genuinely shorter complete history is different from an incomplete one.
- **After compaction:** The counted success receipt is step 2 of the ordered block in root `AGENTS.md`. Send it once, before key-file recovery. Follow steps 3–5 there before continuing the task. If recovery changes your understanding, identify the original turn and say which decision, answer, or next action changes. For an ordinary Revisit with no correction or gap, the counted receipt is enough. Proceed with the user’s remaining request.
