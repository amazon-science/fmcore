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
    notion-to-markdown/
      SKILL.md
      scripts/
    chat-to-markdown/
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
      scripts/
    call-summary/
      SKILL.md
    fletcher-diagram/
      SKILL.md
    openai-architecture-diagram/
      SKILL.md
    ml-paper-writing/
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

Source downloading and browser-profile setup belong to `web-source-fetching`. Transcription and OCR helpers belong to `transcribe`. Notion export and HTML conversion belong to `notion-to-markdown`. Saved ChatGPT and Claude HTML conversion belong to `chat-to-markdown`.

Website listing, rendering, preview, cleanup, asset copying, and the local chat backend belong to `quarto-website`. `_quarto.yml` points to the skill-owned build helpers. `_extensions/` remains Quarto's native extension location.

Skill-specific entry points replace the root `scripts/` directory as migration proceeds. The sync generator and its generated-file verification workflow are retired during that migration.

## Permissions, hooks, and distribution

Permissions and sandbox settings use each harness's native configuration. Required hooks call skill-owned checks and adapt the client event payload. MCP registrations use native client files.

The repository uses direct skill discovery and committed links. Plugin packaging is optional distribution work across repositories.

## Migration state

`mainline` was recreated from the remote branch. Its active skill files currently live under `.cursor/skills/`: `export-notion-chat`, `fletcher-diagram`, `handoff`, `openai-architecture-diagram`, `revisit`, and `transcribe`.

The `.agents/` directories remaining in the checkout contain local artifacts. They currently contain no active `SKILL.md` files. Shared `.agents/references/` and `.agents/rules/` directories are absent from mainline. The shared skill structure above is the migration target.

The preserved local branch and `backup/agent-configs-before-remote-2026-12-29` contain identical agent and repository configuration files. They preserve the 7 shared skill bundles, older research rules and prompts, generated harness definitions, sync tooling, and local render fixes. The preservation branches also contain skill-local `references/` folders, which await migration review.

The mainline and preservation branches are compared by feature. A missing remote feature in a preservation branch is retained on mainline while selected local additions are imported. Each imported feature receives its own reviewable commit.

Local content remains available as working files during this process. Existing working edits are inspected separately from branch commits and staged only when their scope is approved.

The README contains a short link to this document. Agents keep this document current and explain every proposed or completed change in chat so the user can review the work entirely there.
