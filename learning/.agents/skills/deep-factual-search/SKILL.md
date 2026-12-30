---
name: deep-factual-search
description: >-
  The main agent answers factual questions in chat. Each persistent research worker specializes in 1 narrow angle. Resume the same worker for clarification or new research; check its cited local files and lines before using its claims. Use for “Do a deep factual search on [topic]”, “Do deep web search”, “Do a deep web search on [topic]”,
  “Do a very deep factual search on [topic]”, “Do a deep fact check [topic]”, “Deeply fact check [topic]”, “Fact check [topic]”, “Do a fact check on [topic]”,
  “Verify this claim: [topic]”, “Research [topic] thoroughly”, “Do a deep dive on [topic]”, “Do an in-depth search on [topic]”, “I want to understand [topic] is depth”,
  or “I want to understand [topic] in depth”. Also use for requests to “search along multiple angles”, “use multiple subagents for this”, or “write a detailed report” on a factual question. Choose workers based on the distinct research angles.
---

## Required skills

Apply `web-source-fetching`, `source-integrity` for this procedure. Reuse their instructions when already loaded.

# Deep Factual Search

## Choose the scope

The user stays in conversation with you, the main agent, for the initial answer and later questions. Give each research worker a narrow angle, so the same worker can build on its earlier reading. Each worker uses the same prompt and returns an initial source list. You personally read the originals, bring the angles together, and answer the user.

Interpret the trigger phrases naturally, including dictated variants such as “sub agents”. A request to discuss or edit this skill is a request about the skill itself.

- **Focused question:** assign 1 worker when the question can be researched as a whole. A long prompt or a request for detail alone does not require several workers.
- **Multiple angles:** use this route when the prompt contains 3 or more independently researchable questions, or when the user explicitly requests multiple workers or angles. Group related questions into 3–10 angles by default. Honor the user’s explicit limits and priorities; if 2 angles are explicitly requested, use those 2. If there are more than 10, group related ones and keep each original subquestion visible under its group.
- If the user adds angles mid-run, reuse work already completed. State the revised breakdown in chat and complete the discovery searches for the additional angles before dispatching those assignments.

## Evidence rule

Use prior knowledge and web search snippets to formulate queries and identify leads. For factual claims, rely on the saved sources you have read. A worker’s line references help you find passages; verify the wording, surrounding conditions, and any disagreements yourself. Qualify or omit claims you cannot verify.

## Step 1: Create the run and assign research

Create this run's storage from the Git repository root:

```bash
REPO_ROOT="$(git rev-parse --show-toplevel)"
mkdir -p "$REPO_ROOT/.deep-factual-search"
RUN_DIR="$(mktemp -d "$REPO_ROOT/.deep-factual-search/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")" || exit 1
RUN_ID="${RUN_DIR##*/}"
mkdir -p "$RUN_DIR/research" "$RUN_DIR/reports" "$RUN_DIR/dispatch"
touch "$RUN_DIR/.research_start"
```

The run ID starts with a UTC timestamp. The marker for this run is `$RUN_DIR/.research_start`. Shared sources use `REPO_ROOT/.cache/sources/`.

### Assign the question or angles

For a focused question, give 1 worker the whole question. For multiple angles, follow this order:

1. **First, list the angles in chat.** Interpret the user’s request in their own terms. Give each angle a short title and 1–3 lines stating the specific question, why it matters to their goal, and any boundary with another angle. Fold repeated wording into the same item. Preserve priorities and constraints from the dictation. This is the breakdown the user sees before any searches.
2. **Then do 3 different web searches per angle yourself.** For example, investigate how the mechanism works, find a primary demonstration, and look for an independent test or limitation. Choose queries that fit that particular angle. Record the actual queries and useful leads by angle. Finish discovery for **all** angles before launching the first worker. Retry failed searches; if blocked, identify what could not be done. Do not count proposed queries as searches.
3. **Then dispatch 1 worker per angle.** Run independent assignments concurrently when possible, or in batches if slots are limited. The same worker prompt applies to all assignments, including a single-worker search.

For the initial assignment, give each native generic worker the [research worker prompt](prompts/research-subagent.md) by path or in full. Supply the original question, the user’s goal, its assigned scope and concrete subquestions, any overlap with other angles, the discovery queries and leads if available, constraints, and what evidence to look for. Give it the absolute run directory, its own scratch directory under `research/`, and its own Markdown path under `reports/` (for example `01-sources.md` or `02-<angle>-sources.md`). Create its scratch directory. Ask it to return that file’s path and report any gaps. Do not give it this main-agent procedure or ask it to write the final answer.

### Save and deliver the assignment

Before launching or resuming a worker, save the complete brief under `$RUN_DIR/dispatch/<assignment-id>.md`. Give each assignment a stable ID and include its phase, repository root, worker prompt, exact question, prior evidence or starting leads, constraints, requested model if specified, owned paths, and expected return. Keep this file local to the ignored run. Send the runnable assignment and its absolute path. When resuming the same worker, use a new assignment ID and explicitly identify the active file. This lets the worker recover the intended job if a long dispatch or resumed message arrives empty.

Check a brief receipt or scoped output before treating dispatch as successful. An empty reply alone is ambiguous: inspect the actual worker status and its assigned outputs. If the worker reports a missing brief or finishes without its deliverable, retry the same handle with only the absolute path and ID. For retryable delivery failures, make up to 3 total attempts, including the initial send. Where a supervising parent can reach the worker directly, ask it to relay the path. Keep the requested model and task scope. Confirm the old worker has stopped before assigning its files to someone else. Record the outcome in `workers.md`; a delivery failure remains a gap until an actual source list or verified follow-up arrives. Continue independent angles while recovering the blocked one.

### Keep each worker available for follow-up

Expect research workers to be persistent: ask the same worker follow-up questions about its original angle. The harness manages the conversation’s lifetime and resumption. As each worker starts, the main agent records its angle, the actual child conversation ID or resumable task handle returned by the harness, its source-list path, and active brief ID, path and delivery status in `$RUN_DIR/workers.md`. Update the row when the assignment is recovered, completed, or blocked. Record the harness and parent session ID once, if available. Example row: `| <angle> | <returned child ID> | reports/02-<angle>-sources.md | dispatch/02-initial.md | delivered |`. The role name alone does not identify the conversation. If the harness exposes no handle, record that limitation. Only the main agent updates this index.

Let workers finish and go idle. Avoid killing, closing, or cancelling them to mark an assignment complete. They need no ongoing activity. Keep the index and source lists with the run so a resumed parent can find them. A saved ID can identify a conversation after compaction, but the harness determines whether that conversation still exists and can be resumed.

## Step 2: Read every worker’s source list

Account for every assigned list. Wait for active workers and retry missing deliverables using the delivery procedure. Record any assignment that remains blocked and what the gap prevents you from verifying. Read each returned file in full, including the search record, source inventory, passage locators, qualifications, and failed downloads. Ask the worker to repair missing files or unclear locators. Disclose any unresolved gap. Combine the inventories before reading the originals.

### Verify sources against the manifest

Deduplicate the works across all worker lists. For each source, check the URL or identifier and each actual local file the worker returned. Record whether it was downloaded or reused, which files represent it, and any failure. A paper with 3 section files counts as 1 source. Two copies of the same work count once; identify materially different versions. The timestamp marker records the run start. A cached source can predate it. Searching directories or counting `content.md` files cannot establish what was retrieved.

### Pre-scan the files and check download quality

Check that each expected path exists, opens, and contains the intended material. Record the line range for each text file so you can account for it after reading. A small file (under 500 bytes), an error or login message near the beginning, or subscription language near the end warrants inspection. A newsletter footer alone does not make a complete article unusable. Inspect flagged material for missing content. Ask the worker to recover or replace failed downloads where the gap matters.

Keep partial sources and their missing portions identifiable. Exclude confirmed error pages and unavailable material from evidence. If no usable evidence remains, report the failure. Otherwise proceed with the evidence available and state material gaps.

## Step 3: Personally read all the usable sources

For both routes, read every distinct usable source in full, including each constituent text file. The worker may highlight lines 40–45; those lines help you check the claim after reading the whole source. Reuse complete unchanged text already in your context. If a file is incomplete or a read is clipped, recover the missing text or record precisely what was unavailable. A partial work can support only claims within the verified portion.

> **The default for research source reads is `limit: 800`.** Reading only a preview leaves the source incomplete. Account for the whole file, including any missing middle of a clipped tool response.

### Reading Strategy

- Pass the limit explicitly. If the tool returns every requested line, continue at the next line. In a 1-based reader, a 1,705-line file takes ranges 1–800, 801–1,600, and 1,601–1,705 when all 3 reads fit.
- For arXiv sources with multiple `.tex` files, read every section file (introduction, methods, experiments, related work, conclusion) using the same range procedure. If the evidence covers only part of a paper, name that scope; do not mark the whole paper fully read.
- Do not stop at a short preview or assume a tool's default returns the whole file. If the complete unchanged text is already in context, use it.

```text
Read(path=".cache/sources/example.com/article/content.md", limit=800)
Read(path=".cache/sources/example.com/article/content.md", limit=800, offset=801)
Read(path=".cache/sources/example.com/article/content.md", limit=800, offset=1601)
```

### Recovering text when a read is too large or clipped

A limit of 800 lines can still produce too many characters for the active tool. If a read fails or returns an omission notice, keep track of which lines actually reached the main agent. Retry the missing range in smaller chunks before continuing. Account for every line before marking the file `[FULL: path]`.

For example, with a tool limit of 100,000 characters and an average of 214 characters per line, `floor(95000 / 214) = 443` lines is a starting estimate. Long individual lines can exceed that estimate. Reduce the range again if needed. If even 1 line is clipped, retrieve the missing characters with a reader that supports it or report the gap as unread.

```text
Read(path=".cache/sources/big-file.md", limit=443)                 ← lines 1–443
Read(path=".cache/sources/big-file.md", limit=443, offset=444)     ← lines 444–886
Read(path=".cache/sources/big-file.md", limit=443, offset=887)     ← lines 887–1329
Read(path=".cache/sources/big-file.md", limit=443, offset=1330)    ← lines 1330–1705
```

### Reading receipts and budget reconciliation

Keep a reading receipt for every source. For each constituent file, account for the ranges you actually saw. Never mark a source fully read from its line count, a search hit, a worker summary, or the last line alone. On a read error, recover the missing text where possible. Identify anything still unread. Use complete unchanged text already in context.

Before writing, reconcile every worker list with your own reading receipts. Keep the run ID, paths, and completed ranges available for follow-up questions. After context compaction, resume at missing ranges and recover the original passages needed for the question. Never treat a worker’s notes as your own read. A `✓ [FULL]` receipt requires that every required range was read. Record partial or unavailable sources and the reason. Present the full source list once after the answer; keep routine reading progress out of the substantive explanation.

### While Reading, Extract

For each source, note:
- Key quotes (with line numbers)
- Specific data points, statistics, effect sizes
- Author names and credentials
- Publication dates
- Claims that answer the user's query
- Claims that contradict other sources

### Citation format

Every specific factual claim must trace to the local file and line where you read it. This includes direct quotations, attributed findings, named frameworks, statistics, effect sizes, confidence intervals, sample sizes, publication dates, authors, and paper titles. A worker’s source list identifies the source and relevant lines. The main agent must inspect the original passage behind claims it uses in its final answer.

**Use inline citations for flow, blockquotes for emphasis.** Cite the findings behind your synthesis and distinguish your interpretation from a source’s conclusion. A recommendation, analogy, or mathematical illustration of your own must be recognizable as such. If two sources conflict, note both and explain the discrepancy. For a Markdown report, include working links to the original sources and local evidence (use relative links from the report where practical), and give the local line numbers.

When an explicitly invoked `chapter-research` uses this procedure to gather evidence, return to its teaching plan after Step 3 and the reading reconciliation. Carry material gaps and verified source locations into that plan. Run the standalone answer and its final self-audit below when the user also asks for that answer. The default for a direct deep factual search request is the complete answer in chat.

## Step 4: Write the response

**The Synthesis Principle:** You are writing a mini-textbook chapter, not an annotated bibliography. The quotes are evidence supporting your explanation. They are not the explanation itself. Explain what a mechanism does and how it works before relying on its name. Stop when you have covered everything of value the sources support for the user’s question.

1. **Direct answer.** Start with a 2–3 sentence direct answer. If the main agent used the follow-up fallback below, its mandatory disclosure is line 1 and the direct answer follows. Explain an assumption here if correcting it changes the conclusion.
2. **Detailed investigation.** Organize the sections around the user’s questions. Explain mechanisms from the ground up, connect findings across sources, and use evidence to support the explanation. Give the reader enough context to understand the technical term and follow the inference. Use comparisons or worked examples where they help. Write until you have covered what the sources support that matters to the question. Depth follows the question. For several angles, explain how the evidence fits together around the user’s learning goal, compare results, and reconcile disagreements against original passages.
3. **Application, when relevant.** When the user asks for advice, explain what to do, why it works, how it applies to their circumstances, and what evidence supports it.
4. **Gaps and limitations.** Identify consequential questions the evidence could not answer, unavailable sources, disagreements, and selection bias. Qualify the direct answer earlier if necessary.
5. **Sources read.** List every distinct source once. Use `✓ [FULL]` for a fully read source, `△ [PARTIAL]` for incomplete material, and `[UNAVAILABLE]` for a failed source. Include title, original URL, local paths, publication date if known, access date, and a short note on its contribution or limitation. An unused or corroborating source still belongs in the list. Base each reading status on the main agent’s own coverage. Worker-supplied locators alone cannot establish a full read.
6. **Verification seeds (last).** Give brief totals for distinct sources checked, fully read, partial, and unavailable. Follow them with a compact table: `Claim | Local file and line | Exact words`. Choose passages that support consequential findings, with 5 distinct sources when available; if fewer qualify, use the available number and say why. Use the actual line of evidence, wherever it occurs. Confirm every quoted passage against the saved file.

Use the source list and table below as a format example. Replace each placeholder with verified information.

```markdown
✓ [FULL] [Source title](original-URL) — [local text](relative-path), lines 1–N. Published: date or unknown. Accessed: date. KEY: what it establishes.

Verification: N distinct sources checked · F fully read · P partial · U unavailable.

| Claim | Local file and line | Exact words |
|---|---|---|
| Finding supported by the passage | [Source](relative-path), line N | “Exact text” |
```

## Step 5: Final self-audit

- Check that the direct answer, investigation, and any recommendations cover the assigned question and reflect the verified evidence. For a synthesis, check that every requested angle is addressed, every usable source from every worker list was personally read, and missing material is marked. Drop or qualify unsupported claims. Disclose any example, calculation, or application that is your own.
- Account for every source and required range. Check citations, quoted words, locators, and final totals against the actual local files. Ensure the verification table is the last substantive section.

## Follow-up questions about the same research

1. Continue in the original run. Check the key primary files and passages the workers highlighted, reusing complete unchanged text already in context. If those sources answer the question, answer directly with citations. If a gap emerges during the initial synthesis, use this same procedure before answering. A genuinely new angle with no previous assignment follows the ordinary assignment procedure.
2. For an unresolved question, use `workers.md` to contact the original worker for that angle. If it spans angles, contact the relevant original workers. Supply the precise question, the passages already checked, what they leave unresolved, and each worker’s existing source-list path. Request a detailed answer directly in the worker’s reply to you: at least 3 pages, typically 3–4 pages, and longer if needed. Ask for the answer, evidence, exact local paths and lines, qualifications, and any gaps. Treat the initial source list as read-only on follow-up. Save and register the follow-up brief using the same dispatch procedure before resuming. If necessary for an older run without an index, recover the original IDs from the parent session’s dispatch records.
3. Use the harness operation that starts another turn in the **same child conversation**. In Codex, give an idle child a follow-up task by its returned handle; `followup_task` starts a new turn for an idle child in this session. `send_message` can steer a running child. In Claude Code, use `SendMessage` with the original child ID. In Cursor/Grok Build editor, resume the returned agent ID. In Antigravity App/CLI, message the idle child’s conversation ID. OpenCode V2 can continue a child by its `sessionID`. Verify support in the actual client. Grok Build terminal messaging alone does not establish that completed children can wake. Wait for the workers’ direct replies. A new worker with the same role name is a different conversation.
4. Read each worker’s reply. If you do not understand how it reached a conclusion, ask that same worker a focused question: which assumption or source passage supports the conclusion, and under what conditions does it hold? The worker may clarify the existing evidence or retrieve new sources. For each claim you plan to use, personally check its cited file and exact lines in context. If the link between the evidence and the claim is still unclear, qualify or omit the claim. Read new usable sources in full and reuse earlier reads where appropriate. Reconcile differences between workers and synthesize a user-facing answer at the depth the question needs. If the evidence is insufficient, explain the gap.

**Last resort:** If the responsible worker cannot be resumed, check that the parent session and handle are correct. Retry transient failures and use another original worker whose prior angle covers the gap, if available. An idle or busy worker alone is not evidence of failure. Only when no relevant original worker can take the follow-up should the main agent research the missing material itself. Apply `web-source-fetching`, `source-integrity`, and the same local-source verification. Record the failed resumption and the main agent’s source additions in the same run without overwriting a worker’s entries.

When the main agent uses this fallback, the very first line of the final answer must be exactly:

```text
I fell back to doing the research myself because I could not resume the relevant research worker.
```

Then identify the affected angle and the reason resumption failed. Proceed with the direct answer, sources, and verification. This disclosure applies only when the main agent actually used the fallback.

## Topics That Require Extra Care

For these topics, be especially rigorous with source verification:

- Medical/health information (require peer-reviewed sources)
- Legal advice (require official legal sources or statutes)
- Financial/investment claims (require regulatory or established financial sources)
- Breaking news (require multiple independent confirmations)
- Scientific claims (require peer-reviewed or preprint sources)

---

## Output Location

On the initial assignment, every worker saves its Markdown source list under the run’s `reports/` directory. On follow-up, workers send their answers directly to the main agent and leave those reports unchanged. For a standalone factual search the main agent delivers the complete answer, sources read, and verification table in chat. For explicitly invoked chapter research, use the chapter handoff after Step 3. Link the source lists when useful. If the user explicitly requests a final report file, also save it at their requested path (or the run directory) and follow their instructions about the chat response.
