# Repository architecture

AI-Learning-Gems stores reusable agent procedures as skills. Agents use those skills to research, write, edit, transcribe, and render technical material.

## Required harnesses

Codex, Claude Code, Cursor/Grok Build, and Antigravity are the required harnesses. Each migrated skill must have a usable entry point and working helper paths in these clients. Other harnesses receive compatibility support when their existing features permit it.

## Standing instructions

Root `AGENTS.md` carries the short instructions that apply to all tasks, environment guidance, and the reading and communication rules.

A skill description states its purpose, scope, and trigger phrases. The skill body supplies the procedure. Reusable guidance such as writing style and source fetching is expressed as a skill.

Agents reuse documents already available in their current context. They retrieve new information when it is needed and recover missing context after compaction. Updated files can supply new information.

## Skill ownership

The maintained location is `.agents/skills/<name>/SKILL.md`. The directory and frontmatter use the same lowercase, hyphenated name.

Each skill owns the scripts, prompts, examples, and assets it needs. A skill calls a helper through a path resolved from its skill directory. Helpers that operate on the website resolve the repository root explicitly.

A helper used by multiple skills belongs to an owning skill. Its callers depend on that skill and use its maintained implementation. A confirmed shared dependency is documented before code is moved or duplicated.

The target layout is:

```text
AGENTS.md
ARCHITECTURE.md
.agents/
  skills/
    textbook-chapter/
      SKILL.md
    research-textbook-chapter/
      SKILL.md
    write-textbook-chapter/
      SKILL.md
    edit-textbook-chapter/
      SKILL.md
    exercises-for-textbook-chapter/
      SKILL.md
    verify-textbook-chapter/
      SKILL.md
    write-better/
      SKILL.md
    web-source-fetching/
      SKILL.md
      scripts/
    transcribe/
      SKILL.md
      scripts/
      prompts/
      assets/
    chat-export/
      SKILL.md
      scripts/
    quarto-website/
      SKILL.md
      scripts/
    deep-factual-search/
      SKILL.md
      prompts/
    revisit/
      SKILL.md
    fletcher-diagram/
      SKILL.md
    openai-architecture-diagram/
      SKILL.md
    trace-citing-papers/
      SKILL.md
    handoff/
      SKILL.md
    update-textbook-chapter/
      SKILL.md
    socratic-analysis/
      SKILL.md
    paper-background-research/
      SKILL.md
.claude/
  skills/
    revisit -> ../../.agents/skills/revisit
```

The listed directory names are migration targets. Existing skills retain their useful behavior as their procedures are consolidated.

## Skill composition

A parent skill identifies its dependency skills and their input and output files. The agent applies each dependency through native skill loading or by reading its `SKILL.md`. It reuses a dependency already present in context.

The textbook skill coordinates research, writing, editing, exercises, and final verification. Each stage defines the output and checks required before the next stage starts. Verification is a proposed separate final stage.

Scripts perform deterministic checks. The agent evaluates explanation quality and whether evidence supports claims. A failed stage preserves useful outputs and identifies the recovery step.

Native executable workflows may provide additional scheduling in an individual harness. The shared procedure stays in its skill.

## Subagents

The default organization uses skills and their task-specific prompts. When a skill needs delegation, it stores the complete worker prompt under its own `prompts/` directory and passes the task and required context to a native generic subagent.

Delegation can be required for private document handling or independent verification. The skill states that requirement, the worker's allowed inputs, its file ownership, and its expected output.

A reusable named worker belongs in `.agents/agents/` only after multiple skills are shown to need that same role. Its Markdown file owns the role instructions. Claude can receive a relative link in `.claude/agents/`. Codex can receive a small TOML definition through `.codex/agents/` that directs it to read the Markdown. Native fields govern client-specific models and tool permissions.

## Harness discovery

Codex, Cursor/Grok Build's editor, and Antigravity discover project skills under `.agents/skills/`. Claude receives a relative link to each complete skill directory under `.claude/skills/`.

The Grok terminal can use Claude-compatible skill discovery through those links or a configured user skill path. The editor and terminal are verified separately when both are used.

Git records relative links with mode `120000`. Skill directories retain their supporting files through the link. A Windows checkout needs working symlink support.

Project-wide instructions stay at the Git root. A session working across repositories reads each target repository's `AGENTS.md` before making changes there.

## Scripts and website configuration

Source downloading and browser-profile setup belong to `web-source-fetching`. Transcription and OCR helpers belong to `transcribe`. Native chat export, Notion export, and saved ChatGPT/Claude.ai/Notion HTML conversion belong to `chat-export`. Claude Code JSONL export is a TODO and has no implementation in the skill.

Website listing, rendering, preview, cleanup, asset copying, and the local chat backend belong to `quarto-website`. `_quarto.yml` points to the skill-owned build helpers. `_extensions/` remains Quarto's native extension location.

Skill-specific entry points replace the root `scripts/` directory as migration proceeds. The 2 sync scripts, their verification workflow, and the old Claude plugin manifests are retired from the active setup.

## Permissions, hooks, and distribution

Permissions and sandbox settings use each harness's native configuration. Required hooks call skill-owned checks and adapt the client event payload. MCP registrations use native client files.

The repository uses direct skill discovery and committed links. Plugin packaging is optional distribution work across repositories.

## Migration state

The shared skills currently on mainline are `quarto-website`, `web-source-fetching`, `chat-export`, and `transcribe`. Claude receives relative directory links under `.claude/skills/`. The other required clients use shared discovery or their supported compatibility discovery.

The remaining Cursor skill bundles are `fletcher-diagram`, `openai-architecture-diagram`, `revisit`, and `handoff`. Handoff's instructions and manual activation are retained. Revisit retains its recovery procedure while calling the relocated exporters. The local variants await their separate behavior review.

All maintained root-script implementations have moved into their owning skills. `_quarto.yml` invokes the website skill's helpers. Native Quarto configuration and `_extensions/` stay in place.

Shared downloaded data lives in `.cache/sources/`. A local ignored `sources` symlink resolves preserved chapter paths to that cache. Browser profiles live in `.cache/web-source-fetching/browser-profiles/`. Exports use `.cache/chat-export/`, and temporary subprocess work uses `.cache/tmp/`. Deep factual search retains root `.deep-factual-search/` with per-run directories.

The native Mistral backend is selected only by `TRANSCRIBE_MODEL=mistral-ocr` and uses `MISTRAL_API_KEY`. Other model values retain the vision workflow. Document content stays with authorized conversion and verification workers. Chapter/index output is a TODO. `.env.example` is the maintained placeholder file, with `.env.template` as its relative compatibility link.

`ml-paper-writing` and its local Claude link are available only in this checkout through local Git exclusions. The third-party files are outside new mainline commits. Call-summary is outside the project skill set.

The 3 sync files and `.agents/.claude-plugin/` are absent from the active branch. Their old source remains preserved on the preserved local branch and the backup branch.

Those preservation branches retain the remaining research and textbook procedures for grouped review. Their general policy differences are separate from the mechanical storage and script-path updates already made.

The README links to this document. Agents maintain it and explain relevant decisions in chat. Existing local content and unrelated working edits remain outside feature commits.
