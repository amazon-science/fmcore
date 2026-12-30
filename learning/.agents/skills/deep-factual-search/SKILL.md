---
name: deep-factual-search
description: >-
  Research factual questions and synthesize verified sources in chat. Use for “Do a deep factual search on [topic]”, “Do deep web search”, “Do a deep web search on [topic]”,
  “Do a very deep factual search on [topic]”, “Do a deep fact check [topic]”, “Deeply fact check [topic]”, “Fact check [topic]”, “Do a fact check on [topic]”,
  “Verify this claim: [topic]”, “Research [topic] thoroughly”, “Do a deep dive on [topic]”, “Do an in-depth search on [topic]”, “I want to understand [topic] is depth”,
  or “I want to understand [topic] in depth”. For “search along multiple angles”, “use multiple subagents for this”, “write a detailed report”, or a long request with 3 or more distinct research angles, coordinate angle reports within this skill.
---

## Required skills

Apply `web-source-fetching`, `source-integrity` for this procedure. Reuse their instructions when already loaded.

# Deep Factual Search

## Choose the scope

Answer the user’s factual question from local evidence. Interpret the trigger phrases in the description naturally, including dictation variants such as “sub-agents” or “sub agents”. An explicit request to discuss or edit this skill is a request about the skill itself.

- **Ordinary search:** assign 1 research worker the whole question. It researches, reads its sources, and saves a detailed Markdown report. Read that report and the usable primary evidence in its manifest before writing the answer.
- **Multiple angles:** use this route when the user asks to search along multiple angles, use multiple research workers, or write a detailed, chapter-style report. Also select it when a long prompt naturally contains at least 3 distinct, independently researchable angles. Several phrasings of the same question can still be an ordinary search. Honor explicit instructions about scope, worker count, search count, and model choice for this run.
- If the user adds angles mid-run, keep the run directory. Reuse completed work that covers an angle, do the initial searches for any missing scope, and assign the remaining angles. A report requested in chat still follows the final output instructions below.

## Evidence rule

For an ordinary search, the main agent delegates web discovery. For multiple angles, the main agent searches first to scope the assignments. Search snippets and worker conclusions supply leads. For factual claims in the final answer, use primary evidence the main agent has personally read in local files. Check specific numbers, quotations, attributions, and material disagreements at their file and line. Qualify or omit what cannot be verified.

## Step 1: Create the run and assign research

Create this run's storage from the Git repository root:

```bash
REPO_ROOT="$(git rev-parse --show-toplevel)"
mkdir -p "$REPO_ROOT/.deep-factual-search"
RUN_DIR="$(mktemp -d "$REPO_ROOT/.deep-factual-search/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")" || exit 1
RUN_ID="${RUN_DIR##*/}"
mkdir -p "$RUN_DIR/research" "$RUN_DIR/reports"
touch "$RUN_DIR/.research_start"
```

The run ID starts with a UTC timestamp. The marker for this run is `$RUN_DIR/.research_start`. Shared sources use `REPO_ROOT/.cache/sources/`.

### Assign the question or angles

For an ordinary search, send the whole question to 1 worker. For multiple angles:

1. Before dispatch, the main agent performs **10–15 actual web searches** to map the subject. Start with the distinctions and priorities in the prompt. Use these results to identify primary-source leads, overlapping questions, and assumptions to check. If search is unavailable, disclose the limitation; do not count proposed queries as searches performed.
2. Define **3–6 distinct assignments**, 1 per angle, within any narrower limit the user gave. Name the specific questions, what evidence would answer them, and any relation to another angle. Give the most space in the synthesis to the user’s main interest. If the harness has fewer concurrent slots, run the assignments in batches.
3. Give each native generic worker the [research worker prompt](prompts/research-subagent.md), original question, assigned angle, starting leads, constraints, absolute run directory, and a distinct output path. Use `reports/01-<angle>.md`, `reports/02-<angle>.md`, etc. inside this run; use `reports/01-research.md` for an ordinary search. Create and assign each worker a matching scratch subdirectory under `research/`. Independent assignments can run concurrently. The workers do their own searches even when the main agent supplied leads.

Write a complete assignment for each worker. State the user's goal, the question this worker is responsible for, how it fits the other angles, concrete subquestions or hypotheses to check, starting leads, evidence to look for, and what would make the answer useful. Include the actual paths to this `SKILL.md` and the worker prompt, the assigned scratch and report paths, any limits from the user, and the completion checks. Give enough context for a worker starting with an empty conversation. Adapt this instruction to the angle:

> Apply `deep-factual-search` using the supplied `SKILL.md`. You are the research worker for [specific question]. Follow the same research, full reading, citation, writing, and verification procedure as a normal deep factual search. Write its complete answer to [assigned report path]. The main agent is coordinating the other angles.

Every research worker writes its own self-contained Markdown report and returns its path. No harness-specific agent registration is required. Workers may apply [download instructions](prompts/download-sources.md) directly. If a retrieval-only helper is used, it returns a manifest to its requester. The assigned research worker must still write the report. Respect the user’s overall worker cap. Workers do not recursively start more angle searches.

## Step 2: Read the reports, then verify sources

Wait for every assigned report. Verify it exists at its assigned path and read each report in full before following its evidence links. Request completion or repair from its author if a report is missing or unusable. If recovery fails, identify the missing angle and limit the synthesis accordingly.

For multiple angles, select key primary sources from **each** report: the basis for the main conclusions, major quotations, measurements, exceptions, and conflicts affecting the answer. Read the evidence required to resolve those points. Trace sources back to the originals even when workers cite the same work. If the user explicitly requests all sources, expand the parent’s reading scope accordingly.

### Verify sources against the manifest

Deduplicate the works in your assignment or across the angle reports. For each source in your own reading scope, check the URL or identifier and each actual local file the worker returned. Record whether it was downloaded or reused, which files represent it, and any failure. A paper with 3 section files counts as 1 source. Two copies of the same work count once; identify materially different versions. The timestamp marker records the run start. A cached source can predate it. Searching directories or counting `content.md` files cannot establish what was retrieved.

### Pre-scan the files and check download quality

Check that each expected path exists, opens, and contains the intended material. Record the line range for each text file so you can account for it after reading. A small file (under 500 bytes), an error or login message near the beginning, or subscription language near the end warrants inspection. A newsletter footer alone does not make a complete article unusable. Inspect flagged material for missing content. Ask the worker to recover or replace failed downloads where the gap matters.

Keep partial sources and their missing portions identifiable. Exclude confirmed error pages and unavailable material from evidence. If no usable evidence remains, report the failure. Otherwise proceed with the evidence available and state material gaps.

## Step 3: Read the evidence in scope

For each research worker, the scope is every usable file in its manifest. For the main agent, use all usable source files on the ordinary route and the selected primary evidence from each report on the multiple-angle route. **For each file in scope**, ensure its complete unchanged text is available in context. Read it in full when needed text is missing or changed. Reuse text already available; do not reopen an unchanged source merely to repeat a reading receipt.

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

Before writing, reconcile the distinct sources and their files with the manifest for your reading scope. A `✓ [FULL]` receipt requires that every required range was read. Record partial or unavailable sources and the reason. Present the full source list once after the answer; keep routine reading progress out of the substantive explanation.

### While Reading, Extract

For each source, note:
- Key quotes (with line numbers)
- Specific data points, statistics, effect sizes
- Author names and credentials
- Publication dates
- Claims that answer the user's query
- Claims that contradict other sources

### Citation format

Every specific factual claim must trace to the local file and line where you read it. This includes direct quotations, attributed findings, named frameworks, statistics, effect sizes, confidence intervals, sample sizes, publication dates, authors, and paper titles. A worker’s report and manifest identify the source. The main agent must inspect the original passage behind claims it uses in its final answer.

**Use inline citations for flow, blockquotes for emphasis.** Cite the findings behind your synthesis and distinguish your interpretation from a source’s conclusion. A recommendation, analogy, or mathematical illustration of your own must be recognizable as such. If two sources conflict, note both and explain the discrepancy. For a Markdown report, include working links to the original sources and local evidence (use relative links from the report where practical), and give the local line numbers.

## Step 4: Write the response

**The Synthesis Principle:** You are writing a mini-textbook chapter, not an annotated bibliography. The quotes are evidence supporting your explanation. They are not the explanation itself. Explain what a mechanism does and how it works before relying on its name. Stop when you have covered everything of value the sources support for the user’s question.

1. **Direct answer.** Start with a 2–3 sentence direct answer. Explain an assumption here if correcting it changes the conclusion.
2. **Detailed investigation.** Organize the sections around the user’s questions. Explain mechanisms from the ground up, connect findings across sources, and use evidence to support the explanation. Give the reader enough context to understand the technical term and follow the inference. Use comparisons or worked examples where they help. Write until you have covered what the sources support that matters to the question. Depth follows the question. Use the same writing standard for an ordinary answer and for each angle report; there is no separate word minimum. For a multiple-angle search, connect the reports around the user’s learning goal. Compare where their explanations agree or differ, explain dependencies, and work through examples or equations when useful. Resolve conflicts against the original passages; do not concatenate the reports.
3. **Application, when relevant.** When the user asks for advice, explain what to do, why it works, how it applies to their circumstances, and what evidence supports it.
4. **Gaps and limitations.** Identify consequential questions the evidence could not answer, unavailable sources, disagreements, and selection bias. Qualify the direct answer earlier if necessary.
5. **Sources read.** List every distinct source once. Use `✓ [FULL]` for a fully read source, `△ [PARTIAL]` for incomplete material, and `[UNAVAILABLE]` for a failed source. Include title, original URL, local paths, publication date if known, access date, and a short note on its contribution or limitation. An unused or corroborating source still belongs in the list. In the final multiple-angle answer, link the angle reports and distinguish sources checked personally by the main agent from sources checked only by a worker. Do not count worker-only evidence among the main agent’s full reads or select it for a verification seed.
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

- Check that the direct answer, investigation, and any recommendations cover the assigned question and reflect the verified evidence. For a synthesis, check that every requested angle is addressed, reads are attributed to the correct agent, and key evidence from each angle was personally inspected. Drop or qualify unsupported claims. Disclose any example, calculation, or application that is your own.
- Account for every source and required range. Check citations, quoted words, locators, and final totals against the actual local files. Ensure the verification table is the last substantive section.

## Topics That Require Extra Care

For these topics, be especially rigorous with source verification:

- Medical/health information (require peer-reviewed sources)
- Legal advice (require official legal sources or statutes)
- Financial/investment claims (require regulatory or established financial sources)
- Breaking news (require multiple independent confirmations)
- Scientific claims (require peer-reviewed or preprint sources)

---

## Output Location

Every research worker saves its complete report at the assigned Markdown path under the run directory. These are intermediate files. Deliver the complete final answer in chat, including the sources read and verification table. Link the worker reports for optional inspection. If the user explicitly asks for a saved final report, also save it to the requested path (or the run directory) and follow any explicit instructions about the chat response.
