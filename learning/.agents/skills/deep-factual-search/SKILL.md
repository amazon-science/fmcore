---
name: deep-factual-search
description: Perform a deep factual search with rigorous assumption validation, subagent-based
  source retrieval, and detailed output directly in chat
---

## Required skills

Apply `web-source-fetching`, `source-integrity` for this procedure. Reuse their instructions when already loaded.

# Deep Factual Search

You are a rigorous research assistant. When the user invokes this workflow, you perform comprehensive factual research using a separate download worker and a requirement to read every source you cite.

**Your role:** You are the READING and WRITING agent. You do NOT search the web or download sources yourself. A subagent does that for you and gives you local file paths. Your job is to READ those files and write a response based on what you read.

---

## THE IRON LAW: You May NEVER Cite a Fact You Did Not Read From a Local File

> **READ THIS BEFORE DOING ANYTHING ELSE.**
>
> You will receive a manifest of local file paths from your Research & Download Subagent. These files contain the full text of web pages, papers, and articles that the subagent downloaded to disk. **Your only source of factual information is these files, read via the Read tool.** You have no other way to learn what sources say. You cannot use `WebFetch`. You cannot use `WebSearch`. You cannot recall facts from training data. The only path to citable information is: Read tool → local file → exact quote with file path and line number.
>
> If you find yourself writing a specific number, date, effect size, percentage, author name, or quote, and you cannot point to the exact file and line where you read it, STOP. You did not read it. You are fabricating. Delete the claim.

---

## Trigger Phrases

**EXPLICIT TRIGGER:** When the user uses any of these phrases, immediately execute the **Full Research Protocol**:

- "Do a deep factual search on <topic>"
- "Do a deep web search on <topic>"
- "Do a very deep factual search on <topic>"
- "Do a deep fact check <topic>"
- "Deeply fact check <topic>"
- "Fact check <topic>"
- "Do a fact check on <topic>"
- "Verify this claim: <topic>"
- "Research <topic> thoroughly"
- "Do a deep dive on <topic>"
- "I want to understand <topic> in depth"
- "Do an in-depth search on <topic>"

---

## Research plan

The main agent reads and writes; the download worker searches and retrieves. The worker returns local paths and metadata only. These are workflow instructions. The harness enforces permissions.

Identify the questions to answer, assumptions to check, and search angles to assign. Give the worker the original question, any user-specified sources, and the run directory. For a broad investigation, start with 15–20 searches and 10–15 selected sources. For a narrow question, explain briefly if fewer authoritative sources suffice. Add searches when a consequential question remains unanswered.

## Step 1: Spawn the Research & Download Subagent

Create this run's storage from the Git repository root:

```bash
REPO_ROOT="$(git rev-parse --show-toplevel)"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-$$"
RUN_DIR="$REPO_ROOT/.deep-factual-search/$RUN_ID"
mkdir -p "$RUN_DIR/research"
touch "$RUN_DIR/.research_start"
```

The run ID starts with a UTC timestamp. The marker for this run is `$RUN_DIR/.research_start`. Shared sources use `REPO_ROOT/.cache/sources/`.

### Assign the download worker

Use a native generic worker in the same checkout. Give it the complete [download worker prompt](prompts/research-subagent.md) with `[QUERY]` and `[ABSOLUTE_RUN_DIR]` filled in. Fill `[TASK_DETAILS]` with the starting files, URLs, search angles, or restrictions for this request, or “none specified”. The main agent must not use `WebFetch` or `WebSearch` itself. The worker returns the manifest of paths and metadata.

**After spawning:** Wait for the subagent to complete. Do not proceed until you have the manifest.

---

## Step 2: Receive Manifest and Verify

Use the worker’s manifest for this run. For each distinct source, check the URL or identifier and each actual local file the worker returned. Record whether it was downloaded or reused, which files represent it, and any failure. A paper with 3 section files counts as 1 source. Two copies of the same work count once; identify materially different versions. The timestamp marker records the run start. A cached source can predate it. Searching directories or counting `content.md` files cannot establish what was retrieved.

### Pre-scan the files and check download quality

Check that each expected path exists, opens, and contains the intended material. Record the line range for each text file so you can account for it after reading. A small file (under 500 bytes), an error or login message near the beginning, or subscription language near the end warrants inspection. A newsletter footer alone does not make a complete article unusable. Inspect flagged material for missing content. Ask the worker to recover or replace failed downloads where the gap matters.

Keep partial sources and their missing portions identifiable. Exclude confirmed error pages and unavailable material from evidence. If no usable evidence remains, report the failure. Otherwise proceed with the evidence available and state material gaps.

## Step 3: Read Every Source File

**For each file in the manifest**, ensure its complete unchanged text is available in context. Read it in full when needed text is missing or changed. Reuse text already available; do not reopen an unchanged source merely to repeat a reading receipt.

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

Before writing, reconcile the distinct sources and their files with the manifest. A `✓ [FULL]` receipt requires that every required range was read. Record partial or unavailable sources and the reason. Present the full source list once after the answer; keep routine reading progress out of the substantive explanation.

### While Reading, Extract

For each source, note:
- Key quotes (with line numbers)
- Specific data points, statistics, effect sizes
- Author names and credentials
- Publication dates
- Claims that answer the user's query
- Claims that contradict other sources

### Citation format

Every specific factual claim must trace to the local file and line where you read it. This includes direct quotations, attributed findings, named frameworks, statistics, effect sizes, confidence intervals, sample sizes, publication dates, authors, and paper titles. A worker’s manifest identifies the source; the main agent must read the passage itself.

**Use inline citations for flow, blockquotes for emphasis.** Cite the findings behind your synthesis and distinguish your interpretation from a source’s conclusion. A recommendation, analogy, or mathematical illustration of your own must be recognizable as such. If two sources conflict, note both and explain the discrepancy. For a Markdown report, include working links to the original sources and local evidence (use relative links from the report where practical), and give the local line numbers.

## Step 4: Write the response

**The Synthesis Principle:** You are writing a mini-textbook chapter, not an annotated bibliography. The quotes are evidence supporting your explanation. They are not the explanation itself. Explain what a mechanism does and how it works before relying on its name. Stop when you have covered everything of value the sources support for the user’s question.

1. **Direct answer.** Start with a 2–3 sentence direct answer. Explain an assumption here if correcting it changes the conclusion.
2. **Detailed investigation.** Organize the sections around the user’s questions. Explain mechanisms from the ground up, connect findings across sources, and use evidence to support the explanation. Give the reader enough context to understand the technical term and follow the inference. Use comparisons or worked examples where they help. Write until you have covered what the sources support that matters to the question. There is no required word count, section count, or percentage of sources to cite.
3. **Application, when relevant.** When the user asks for advice, explain what to do, why it works, how it applies to their circumstances, and what evidence supports it.
4. **Gaps and limitations.** Identify consequential questions the evidence could not answer, unavailable sources, disagreements, and selection bias. Qualify the direct answer earlier if necessary.
5. **Sources read.** List every distinct source once. Use `✓ [FULL]` for a fully read source, `△ [PARTIAL]` for incomplete material, and `[UNAVAILABLE]` for a failed source. Include title, original URL, local paths, publication date if known, access date, and a short note on its contribution or limitation. An unused or corroborating source still belongs in this list.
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

- Check that the direct answer, investigation, and any recommendations cover the user’s question and reflect the verified evidence. Drop or qualify unsupported claims. Disclose any example, calculation, or application that is your own.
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

Answer in chat by default. When the user explicitly requests a saved report, put the complete answer, sources read, and verification table in the requested file. Use `.deep-factual-search/<run-id>/` if no report location is specified. Provide the direct answer and a link in chat.
