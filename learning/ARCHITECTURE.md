# Repository architecture

AI-Learning-Gems develops technical learning material with reusable agent skills and Quarto. This document describes the active files and the remaining policy decisions. Agents maintain it and explain changes in chat.

## Required harnesses

Codex, Claude Code, Cursor/Grok Build, and Antigravity are required. Shared procedures live in `.agents/skills/<name>/SKILL.md`. Claude receives a committed relative link to each complete directory under `.claude/skills/`. The other required clients use their documented shared discovery. Grok Terminal UI can use its Claude-compatible scan or a user-configured shared path; verify the actual client separately.

Root `AGENTS.md` carries short standing instructions and skill routing. Native permission settings, hooks, MCP registrations, and any genuinely required custom-agent definitions remain client-specific. Markdown instructions do not enforce a sandbox or disable tools.

## Active layout

```text
AGENTS.md
ARCHITECTURE.md
.agents/skills/
  chat-export/
  deep-factual-search/
    SKILL.md
    prompts/research-subagent.md
  edit-textbook-chapter/
  exercise-syntax/
  exercises-for-textbook-chapter/
  fletcher-diagram/
  handoff/
  high-quality-blogs/
  incremental-file-writes/
  openai-architecture-diagram/
  paper-background-research/
  python-environment/
  quarto-conventions/
  quarto-website/
  research-textbook-chapter/
  revisit/
  semantic-coloring/
  socratic-analysis/
  source-integrity/
  trace-citing-papers/
  transcribe/
    SKILL.md
    prompts/
    scripts/
    assets/
  update-textbook-chapter/
  visualization-standards/
  web-source-fetching/
  write-better/
  write-textbook-chapter/
.claude/skills/<name> -> ../../.agents/skills/<name>
_quarto.yml
_extensions/
```

Each skill owns its supporting files. Helpers used by other procedures retain 1 owning skill. The 3 transcription worker prompts and the preserved PDF organization prompt belong to `transcribe`. Research-worker instructions and the download procedure belong to `deep-factual-search`. Textbook-specific worker instructions remain inside their owning skill body. There is no central `.agents/prompts/`, `.agents/rules/`, `.agents/references/`, or shared script hierarchy.

The former Cursor commands and rules have been migrated. Rule bodies are now reusable skills or part of their owning procedure. Source management belongs to `web-source-fetching`; section-depth guidance belongs to `write-textbook-chapter`. The diagram styling/check guidance and transcript-format guidance are retained within their owning skills. The active setup has no duplicate Cursor command, rule, or skill copies.

## Composition and policy

Each research or textbook skill names its dependencies. Apply those skills before the relevant operation and reuse their instructions from context. Research supplies the plan and readable sources before writing; editing and exercises use the saved chapter files. The existing update procedure remains separate.

The current mainline procedures are the baseline. Non-additive local alternatives remain preserved on the preserved local branch and the backup branch. Outstanding decisions include the local writing procedure, local semantic-coloring changes, general writing-guide differences, and the alternative file-write limits. Do not silently substitute those local policies. The user's settled context-reuse, reading, output, and storage instructions override older examples in migrated text.

A globally registered named worker is unnecessary for these procedures. Use an available native generic worker with the complete skill-owned prompt and task context. Preserve required document isolation. A shared named worker under `.agents/agents/` is only justified after multiple skills are shown to need exactly the same role.

### Deep factual search

The main agent follows `.agents/skills/deep-factual-search/SKILL.md`. Every research worker follows `prompts/research-subagent.md` inside that skill. The worker prompt contains the retrieval procedure and the Markdown source-list template. A single worker and several workers do the same job. Claude discovers the skill through its committed directory link.

The main agent chooses 1 worker for a focused question. For multiple angles, it first lists the user’s distinct questions in chat (normally 3–10 angles), completes 3 different discovery searches for each angle, then dispatches 1 worker per angle. Workers fetch and read sources and record paths, precise line references, passage descriptions, and gaps. The main agent reads every worker list and every distinct usable source in full, verifies the evidence, and writes the final answer in chat.

Shared evidence lives in `.cache/sources/`. Each worker has its own scratch directory under `.deep-factual-search/<run-id>/research/` and source list under `.deep-factual-search/<run-id>/reports/`. A final Markdown answer is also saved when the user requests it.

The main agent keeps the original workers’ conversation handles, angles, and source-list paths in `workers.md` inside the run directory. On a follow-up, it checks the highlighted original evidence first. If a gap remains, it resumes the relevant original workers. Each sends a detailed reply of at least 3 pages directly to the main agent, leaving its initial report unchanged. The main agent verifies the evidence and synthesizes the user-facing answer. Resumption depends on the harness and session retention. If no relevant original worker can resume, the main agent researches the gap and opens its answer with the exact disclosure in the skill. `workers.md` is run data, not a custom-agent definition.

## Export and context recovery

`chat-export` owns Notion export, saved Notion/ChatGPT/claude.ai HTML conversion, and native Codex/Claude Code/Cursor/Antigravity transcript readers. One turn is a real user prompt plus all assistant responses until the next user prompt. Revisit defaults to 30 turns on every surface. Native commands export and read the selected turns together. Full HTML/Notion exports can remain intact while `chat_turns.py` reads their last N turns. Revisit can run on request or automatically as the main agent’s first action after an actual compaction. Revisit reports the actual recovered turn count in chat, or explicitly reports failure. Root `AGENTS.md` contains the verbatim 5-step continuation instruction, including separate receipts for turn and file recovery. Use Handoff when preparing an editable compaction summary; the root instructions also include a short fallback checklist.

Codex follows recorded continuation and ancestor links with exact record/byte cutoffs, excludes abandoned tails, and removes proven copies while retaining real repeated prompts. New Markdown exports have a `.turns.json` companion containing the full parsed conversation. Codex exports snapshot instruction attachments (`.txt` in its attachment store) in the owning user message. Other attached documents remain references during Revisit. Reuse that archive for later turn-range reads instead of exporting again. Fixed byte-page reading is no longer the Revisit workflow; actual tool clipping still requires recovery of unread text.

Claude Code reads the identified parent JSONL under `projects/`, checks its embedded session ID, and saves the recorded conversation in the same turn archive format. Saved claude.ai web pages use the separate HTML converter. Existing readers retain explicit selection and report missing or uncertain source history.

## Transcription

Native Mistral OCR is selected only by `TRANSCRIBE_MODEL=mistral-ocr` and uses `MISTRAL_API_KEY`. Other values retain the configured vision route. Both modes preserve document privacy, processing batches, verification/fixing workers, and final merging. The main agent never inspects document content. This boundary requires delegation for public learning material too; the main agent coordinates the work instead of taking over the workers' document tasks.

The default output is a merged `.qmd`. Existing chapter/index organization is preserved as `transcribe/prompts/pdf-to-qmd.md` for an explicitly requested private-worker pass over verified outputs. Conversion uses only the configured Transcribe pipeline; no main-agent page-processing fallback remains. Verification and fixing workers return metadata only, with detailed document corrections kept in private logs. A programmatic chapter/index output mode remains a TODO. `.env.example` contains placeholders; `.env.template` is its relative compatibility link.

## Diagram policy

New textbook diagrams use Typst/Fletcher. Agents can select `fletcher-diagram` automatically to create or revise 1 diagram per invocation. The skill uses the Typst CLI and Fletcher 0.6.0. It delivers editable `.typ` and SVG by default, with PDF and PNG available on request. Its syntax guide and grouped operator example come from the preserved local branch. Data plots can use Python, and chapters can include figures from cited sources.

## Storage and website

Sources live in `.cache/sources/`. A local ignored `sources` symlink preserves existing chapter paths. Research-run files live in root `.deep-factual-search/<run-id>/`. Browser profiles live in `.cache/web-source-fetching/browser-profiles/`. Chat exports use `.cache/chat-exports/`. Temporary subprocess files use `.cache/tmp/`, with `TMPDIR` set there. Readers resolve historical paths from the old missing `.cache/chat-export/` location without changing stored conversation text.

Website rendering, preview, listing generation, cleanup, asset copying, and the optional local chat backend belong to `quarto-website`. `_quarto.yml` uses skill-owned helper paths. `_extensions/` remains in Quarto's native location. The local chat backend binds to loopback.

## Preserved and excluded material

`ml-paper-writing` and its Claude link are local-only through Git exclusions. They remain available and are not part of new mainline commits. `call-summary` is excluded. `trace-citing-papers` imports the approved existing OpenAlex implementation without extending it.

The sync generator, shell wrapper, verification workflow, and old plugin manifests are retired. Their original source remains on the preservation branches. Existing Kiro/OpenCode stashes remain intact. Local content and unrelated README/chapter edits remain outside migration commits.

## TODOs and validation limits

A parent textbook skill, separate verification skill, executable runner, native workflow adapters, and durable retry/resume system remain proposals. Do not implement them as part of a structural migration.

Validation checks names, metadata, relative links, dependencies, moved helpers, and existing regression tests. Installed-client discovery and a full textbook run on every required harness are separate checks; do not describe structural validation as an end-to-end harness test.

New commits use `Abhishek Divekar <adivekar@utexas.edu>`. Force-push requires the user's explicit instruction for that push. Public privacy cleanup remains unverified until the cleaned history is deliberately published and retained remote copies are checked.
