---
name: incremental-file-writes
description: Apply the existing incremental file-write limits when creating or editing
  repository files. Use for document and code changes.
---

# Incremental File Writing

CRITICAL: This rule is non-negotiable. Every file creation or edit must be performed in small, reliable chunks to avoid malformed tool calls, invalid JSON, and wasted tokens.

## Mandatory protocol for new files

1. Before writing the real content of any new file, first create a tiny scaffold file.
2. The scaffold must be fewer than 10 lines.
3. For code files, the scaffold should contain only imports, a header, or minimal structure.
4. For longer documents, the scaffold should contain only the title and a short table of contents or outline.
5. Only after the scaffold exists may you start filling in the real content.

## Mandatory chunk size for all file edits

- Target **20 lines or fewer** per write or replacement.
- For Markdown, code blocks, JSON, YAML, TOML, or strings containing quotes/backticks, target **10-20 lines** per edit.
- Never intentionally write or replace more than **50 lines** in a single tool call.
- Treat 50 lines as a hard upper bound for unusually simple plain text only, not as a normal target.
- This applies to code, markdown, notebooks, configuration files, documentation, and generated text.
- Long files are allowed, but they must be built through many small tool calls.
- Prefer a sequence of safe edits over one large write.

## Required behavior

When editing or creating a file, plan the edit as a series of small patches. If a change would require a large block, split it into coherent sections and apply each section separately. Do not use a huge Write or replacement call just because it seems faster.

If a write or replacement fails due to malformed JSON, unterminated strings, or tool-call serialization issues, immediately reduce the next attempt to **10-15 lines**. Do not retry the same chunk size.

## Why this exists

Large file-writing tool calls are fragile. The larger the generated content, the higher the chance that the tool call JSON becomes malformed, the edit fails, or the model wastes tokens producing an unusable operation. Small chunks are mandatory because they are more reliable, easier to review, and easier to recover from when something goes wrong.
