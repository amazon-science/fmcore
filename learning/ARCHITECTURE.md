# Repository architecture

AI-Learning-Gems publishes technical textbook chapters with Quarto. This guide describes where the chapter sources, agent instructions, and website build files live. See [README.md](README.md) for installation and preview commands.

## Agent harnesses

The project targets Codex, Claude Code, Cursor/Grok Build, and Antigravity. Edit shared procedures under `.agents/skills/<name>/`. Each directory has a `SKILL.md` with YAML `name` and `description` fields followed by the procedure. Claude Code discovers the same files through a committed relative symlink for each skill in `.claude/skills/`. When adding a skill, link its entire directory so its prompts, scripts, and assets resolve through either path. The Grok terminal can use its Claude-compatible discovery or a configured shared path.

[AGENTS.md](AGENTS.md) holds standing project instructions and routes tasks to skills. Individual harnesses control discovery, permissions, delegation, hooks, and MCP connections. The repository supplies shared instructions. End-to-end discovery and execution require testing in the particular client.

## Active layout

```text
README.md
AGENTS.md
ARCHITECTURE.md
.agents/skills/
  chapter-edit/
    coloring.md
    prompts/section-review.md
    prompts/engagement-review.md
    prompts/mental-model-review.md
    prompts/comment-resolution.md
  chapter-exercises/
    exercise-design.md
    prompts/section-author.md
  chapter-research/
  chapter-update/
  chapter-write/
  chat-export/
  deep-factual-search/
    SKILL.md
    prompts/research-subagent.md
  exercise-syntax/
  fletcher-diagram/
  handoff/
  high-quality-blogs/
  incremental-file-writes/
  openai-architecture-diagram/
  paper-background-research/
  python-environment/
  quarto-conventions/
  quarto-website/
  revisit/
  socratic-analysis/
  source-integrity/
  writing-rules/
    prompts/comprehension-reader.md
  trace-citing-papers/
  transcribe/
    SKILL.md
    prompts/
    scripts/
    assets/
  visualization-rules/
  web-source-fetching/
.claude/skills/<name> -> ../../.agents/skills/<name>
modules/<Module>/<Chapter>.qmd     # Chapter index
modules/<Module>/<Chapter>/        # Plan, sections, and figures
index.qmd                          # Website homepage
_quarto.yml                        # Site configuration and render hooks
custom.scss                        # Website theme overrides
_extensions/                       # Quarto extensions and browser assets
.github/workflows/publish.yml       # GitHub Pages build and deployment
requirements.txt                   # Local tools and shared render requirements
requirements-ci.txt                # Shared render requirements
.env.example                       # Configuration placeholders
.env.template -> .env.example
```

Each skill owns its supporting files. For example, `deep-factual-search/prompts/` contains its worker instructions, `web-source-fetching/scripts/` contains the download helpers, and `fletcher-diagram/` contains the syntax guide under `references/` and the operator example under `examples/`. Skill tests live under `tests/` or alongside their scripts. Skills with Codex-specific invocation settings use `agents/openai.yaml`. A procedure that needs another skill names it in `SKILL.md`. For example, the explicitly selected chapter stages read `writing-rules` for chapter prose. The editor owns semantic coloring in `chapter-edit/coloring.md`, and `exercise-syntax` defines interactive markup. The shared prose guide is also available for explicit use on a textbook passage. The main agent gives a native worker the owning skill’s prompt and the inputs for that run.

## Textbook chapters

Textbook sources and module notes live under `modules/`. Quarto renders `modules/<Module>/<Chapter>.qmd` as one chapter. Its `{{< include >}}` statements select the sections and their order. A typical chapter has this layout:

```text
modules/<Module>/
├── <Chapter>.qmd
└── <Chapter>/
    ├── TEXTBOOK-PLAN.md
    ├── _01-introduction.qmd
    ├── _02-<section>.qmd
    ├── _99-closing.qmd
    └── images/
```

| Skill | Input and output |
|---|---|
| `chapter-research` | Uses `deep-factual-search` for verified evidence, then writes `TEXTBOOK-PLAN.md` with the original chapter prompt verbatim under `## User Query`, followed by the audience, learning objectives, teaching order, section readings, and figure catalog. |
| `chapter-write` | Checks the original evidence, briefs its `prompts/running-example.md` worker on the section plan, chooses a running example, and writes the chapter. It can resume the research workers for evidence gaps. |
| `chapter-edit` | Audits wording, comprehension, engagement, mental models and logical flow, and fading/evidence before editing, decides each finding, resumes section workers for approved repairs, verifies the diff, then colors and renders the finished chapter. |
| `chapter-exercises` | Adds verifiable interactive exercises to the edited sections using `exercise-syntax`. |
| `chapter-update` | Revises an existing chapter for new material and updates its plan and affected sections. |

`chapter-exercises/prompts/section-author.md` gives each section author its scope, protected text, objective and expected return. `exercise-design.md` retains the teaching rationale, placement guidance and worked markup examples. The exercise parent prepares the actual unanswered learner input, adjudicates the independent solve and verifies the final control. When `chapter-update` changes a premise or an asset that an existing item uses, the updater reuses [Verify a final item](.agents/skills/chapter-exercises/SKILL.md#verify-a-final-item) on the affected items.

Each chapter stage requires explicit user invocation. Use `$chapter-research` in Codex or `/chapter-research` in a slash-command client. To request several stages, name them in order. Each skill declares `disable-model-invocation: true` and has a Codex `agents/openai.yaml` with `allow_implicit_invocation: false`. Root `AGENTS.md` gives the same instruction for clients that rely on prose. Antigravity documents this flag for plugin skills; enforcement for standalone workspace skills is unverified. Pass the plan path to the writer and the chapter index path to the later stages. The main agent coordinates the sequence through these files. The skills listed above define the current workflow. The separately named `DESIGN-PROPOSAL-*.md` files record earlier alternatives. The published repository has no executable chapter workflow runner.

The `chapter-write` example designer compares 15 distinct scenarios against the entire outline when the example is open, or develops just the case fixed by the user. The writer reconciles the hook, section plan, figures, notation and remaining teaching tasks against the decision. Once the case is chosen, the same worker drafts `Motivating example`. The writer checks its technical claims and places model setup and technical figures in `Chapter overview`. A separate engagement reviewer reads the opening alone, then follows the reader’s decision through the sections and closing. The main writer tracks candidate-by-section coverage across bounded worker assignments, selects the example and records the stable assumptions and changes for each section. For a figure assignment, `visualization-rules` gives the worker context requirements and the main writer checks the render with its surrounding text. `chapter-exercises` inspects the worked steps already taught before turning one into independent practice.

The writer keeps the case record in its ignored run and gives one fresh logical-flow reader the opening one sentence at a time. The writer records each first reading before showing later text. The editor compares the reader’s expectations with the engagement reviewer’s independent account of the whole chapter, checks recurring terms across the manuscript, and requests a fresh first read after a material rewrite. The writer and example designer choose sentence forms in paragraph context and preserve who acts, which cases are covered, and how events are related. The opening reserves 1–3 deliberate uses of emphasis, including the transferable problem in the final paragraph. The editor’s wording review checks emphasis, sentence boundaries, comparisons, and terminology. The main editor verifies consequential changes on the rendered page. The engagement auditor checks the people and their decisions. A dedicated mental-model auditor traces paragraph-level dependencies using the learner-visible manuscript. One independent final auditor starts from the complete original reviewer comments, verifies each part against the final revision, and returns any omissions for repair.

The section auditor receives a specific passage and check and returns evidence and an acceptance test; a later, separately authorized repair returns its before/after location. The writer and editor share `writing-rules/prompts/comprehension-reader.md` for a learner-visible reading test. The reader receives only what is visible before answering the checkpoint, with hidden solutions and raw exercise attributes removed. For a full or resumable run the editor keeps starting copies and a section-by-review-family record under `.cache/chapter-edit/<run-id>/`. It checks the complete final diff against authorized changes and reports unreviewed assignments separately from unresolved findings. Exercises currently use local question types and worked feedback; optional learner-requested OpenRouter grading is a TODO in `chapter-exercises`.

For a new full chapter, an assigned figure worker generates or finds a licensed scene image for the motivating example. The writer verifies its provenance, caption, alt text and rendered position. A missing asset remains open unless the user waived it. Research and writing connect the learning goals to worked tasks. Editing accounts for every reviewer concern and every applicable requirement on the actual revision. After exercises are finalized, an independent learner solves each displayed item without the key. A substantive change reopens its verification. All stages share the [chapter checker](.agents/skills/quarto-website/SKILL.md#check-a-chapter) for section budgets, markup, exercise inventory and desktop/phone layout.

The chapter checker records the HTML and source digests, a digest for each local asset loaded by the browser at the two tested widths, and their combined digest. A filename can remain the same after a figure is replaced. The writer or editor reopens any affected visual and learner checks. Interaction-only and remote resources require separate inspection when they carry information the learner needs.

### Testing a change to chapter writing

The [opening review cases](.agents/skills/chapter-edit/tests/openings/README.md) exercise the example designer, the opening engagement reader, and the wording reviewer. The preparation command creates 5 fresh workspaces per case by default. A harness can run them directly or through a caller-supplied command. Grading criteria stay with the evaluator. A control passage checks that the reviewer keeps useful cases, procedures, source references and assessment keys.

For an open-choice trial, give the author the original question, a research-only plan and the ordinary stage command in a separate checkout. Keep past manuscripts, critiques, fixtures and anticipated answers with the evaluator. Preserve the 15 candidate mappings and selection, the opening before and after review, the closed and open findings, and each stage output. Check that the worked closing actually answers the opening and that a learner can apply the same relationship to a changed case.

In focused tests, include difficult passages and sound passages the reviewer should keep. Check false alarms and omissions, whether a changed premise or a replaced figure reopens a prior result, and what happens when a worker must resume. Compare the ordinary runs at the same settings before attributing an improvement to a prompt change. Present openings anonymously when asking the intended reader which problem they cared about and which passage they could follow. Record that judgment before revealing the versions. A model can identify an ambiguous sentence or solve a task. The reader reports their own interest.

## Deep factual search

The main agent follows `.agents/skills/deep-factual-search/SKILL.md`. Every research worker follows `prompts/research-subagent.md` inside that skill. The worker prompt contains the retrieval procedure and the Markdown source-list template. Each worker has the same responsibility in a focused or multi-angle search. The main agent saves each initial and follow-up brief in the ignored run’s `dispatch/` directory and records the active brief with its worker handle in `workers.md` so delivery can be recovered.

The main agent chooses 1 worker for a focused question. For multiple angles, it first lists the user’s distinct questions in chat (normally 3–10 angles), completes 3 different discovery searches for each angle, then dispatches 1 worker per angle. Workers fetch and read sources and record paths, precise line references, passage descriptions, and gaps. The main agent reads every worker list and every distinct usable source in full, verifies the evidence, and writes the final answer in chat.

For a chapter assignment the main agent records the repository-relative plan path in the run’s `workers.md`. The writer can recover the same run from that association. The plan carries original source identifiers and locators so it also works without that checkout’s cache.

Shared evidence lives in `.cache/sources/`. Each worker has its own scratch directory under `.deep-factual-search/<run-id>/research/` and source list under `.deep-factual-search/<run-id>/reports/`. A final Markdown answer is also saved when the user requests it.

The main agent keeps the original workers’ conversation handles, angles, and source-list paths in `workers.md` inside the run directory. On a follow-up, it checks the highlighted original evidence first. If a gap remains, it resumes the relevant original workers. Each sends a detailed reply of at least 3 pages directly to the main agent, leaving its initial report unchanged. The main agent verifies the evidence and synthesizes the user-facing answer. Resumption depends on the harness and session retention. If no relevant original worker can resume, the main agent researches the gap and opens its answer with the exact disclosure in the skill.

## Export and context recovery

`chat-export` owns the native Codex, Claude Code, Cursor, and Antigravity readers, Notion export, and conversion of saved Notion, ChatGPT, and claude.ai HTML. One turn is a user prompt and all assistant responses before the next user prompt. The default Revisit scope is 30 turns. Native Markdown exports and saved-HTML conversions have a `.turns.json` companion that preserves message boundaries for later reads. Each saved-HTML conversion gets its own directory under `.cache/chat-exports/<provider>/` unless the caller supplies an output path. The shared reader can also select turns from saved chat HTML and Notion `events.jsonl`.

- **Codex** follows recorded continuations with their exact cutoffs. Pasted `.txt` instructions in the Codex attachment store are included with their user turn. Other attachments remain file references.
- **Claude Code** verifies the session ID inside the selected parent JSONL transcript. The claude.ai website uses the separate HTML converter.
- **After compaction**, the main agent runs `revisit` first and confirms the turns it personally read. It uses the original messages and any deliberate Handoff to identify and read the current key files, then reports their paths and line ranges. The compaction summary can suggest where to look. Its claims require verification. The exact order and receipts live in [AGENTS.md](AGENTS.md#critical-first-action-after-context-compaction). When the harness provides an editable compaction summary, `handoff` supplies the short handoff procedure.

## Transcription

`TRANSCRIBE_MODEL=mistral-ocr` selects native Mistral OCR with `MISTRAL_API_KEY`. Other model values select the configured vision endpoint. Both routes process the document in batches, delegate verification and corrections to workers, and merge the results. The main agent coordinates using metadata. Workers inspect the document content, including when the input is public learning material.

The default output is a merged `.qmd`. For an explicitly requested chapter index, a worker follows `transcribe/prompts/pdf-to-qmd.md` on the verified output. Verification and fixing workers keep excerpts and exact corrections in their private logs and return status metadata to the main agent. `.env.example` documents the configuration and `.env.template` links to it.

## Diagram policy

New textbook diagrams use Typst/Fletcher. Agents can select `fletcher-diagram` automatically to create or revise 1 diagram per invocation. The skill uses the Typst CLI and Fletcher 0.6.0. It delivers editable `.typ` and SVG by default, with PDF and PNG available on request. The skill includes its syntax guide, editable operator example, and rendered previews. Data plots can use Python, and chapters can include figures from cited sources.

## Local storage

| Path from the repository root | What it contains |
|---|---|
| `.cache/sources/` | Downloaded sources shared across chapters and research runs. Older chapter links may use an optional local `sources` symlink to this directory. |
| `.deep-factual-search/<run-id>/` | A timestamped research run with worker source lists, scratch files, and the `workers.md` index for follow-ups. |
| `.cache/chat-exports/` | Local conversation exports and their structured archives. |
| `.cache/web-source-fetching/browser-profiles/` | Browser profiles used for authenticated source retrieval. |
| `.cache/tmp/` | Temporary files for project commands. Set subprocess `TMPDIR` here. |

Git ignores these local directories. A fresh clone contains the skills and authored chapters. Shared downloads and conversation archives are specific to the checkout.

## Website build and publication

1. Quarto renders `index.qmd` and chapter indexes at `modules/*/*.qmd`. Before rendering, `.agents/skills/quarto-website/scripts/generate-listings.py` finds titled chapter indexes with matching section directories and writes `chapters.yml`. The custom listing template groups chapter cards by module. Give earlier versions distinct index names and matching section directories under `modules/testing/`. Each index title identifies the version. The listing groups those cards under `TESTING` and omits the section when no eligible testing index exists. The local listing includes untracked chapter indexes in the working tree.
2. Quarto renders the site into `_book/` using `_quarto.yml`, `custom.scss`, and `_extensions/`. The post-render hooks under `.agents/skills/quarto-website/scripts/` clean generated chapter assets and supply the chat, highlighter, and Panel assets. `chapters.yml` and `_book/` are generated and Git-ignored.
3. A push to `mainline` or a manual run starts `.github/workflows/publish.yml`. It checks out the selected commit, installs `requirements-ci.txt`, D2, and Quarto, renders the committed chapters, and deploys `_book/` to GitHub Pages. Local setup uses `requirements.txt`, which includes the shared render dependencies and adds the authoring tools.

Run the build from the repository root. Quarto supplies the diagram filter through `_quarto.yml`. Moved indexes declare aliases for the former chapter URLs. Use the `quarto-website` skill for local rendering and preview. Its optional loopback chat backend runs separately from the static GitHub Pages site. `_quarto.yml` permits a render to continue after a code-cell error, so check the render diagnostics as well as the exit status.
