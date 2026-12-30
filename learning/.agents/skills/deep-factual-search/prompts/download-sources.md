# Search and download sources

The research worker follows this procedure before writing its report. If a generic helper is assigned only retrieval, give it the question, assigned angle, starting leads, absolute run and scratch paths; it returns only the manifest below. It supplies paths and metadata without quotations, findings, or search snippets. The research worker must read the originals itself.

## Your Task (Execute Autonomously)

### Phase 1: Broad Web Search (Discovery)
For each assigned angle run 10–15 distinct web searches. For an ordinary search use the same starting range, adapting it for a narrow factual question. Honor any explicit per-run override. Check new leads as well as those the parent supplied. Record the actual queries and material retrieval failures for the report. Search across the perspectives relevant to the assignment:
- Search the core question directly
- Search assumptions embedded in the query (validate them)
- Search for academic/research perspectives
- Search for practical/applied perspectives
- Search for common misconceptions about the topic
- Search for recent developments (include current year)
- Search for authoritative sources (official orgs, .gov, .edu)
- Search for community discussion (Reddit, HN, Stack Exchange)

Choose authoritative sources that answer the question. Search count and source count are separate. Prefer sources that are:
- Diverse (different angles, not 10 articles saying the same thing)
- Authoritative (prefer .edu, .gov, peer-reviewed, recognized experts)
- Substantive (long-form articles, not 2-paragraph news blurbs)

### Phase 2: Download Each Source
For EACH selected URL, download using this priority order:

**Tool 1 (DEFAULT):** `authenticated_extract.py`
```bash
$(conda info --base)/envs/ai-learning-gems/bin/python .agents/skills/web-source-fetching/scripts/authenticated_extract.py "URL" --no-images
```

**Tool 2 (FALLBACK for static pages):** `webpage_to_md.py`
```bash
$(conda info --base)/envs/ai-learning-gems/bin/python .agents/skills/web-source-fetching/scripts/webpage_to_md.py "URL" -o ".cache/sources/{domain}/{path}/"
```

**Tool 3 (PDFs):** Save the source using a distinct path for each document. Apply the repository’s `transcribe` skill for PDF transcription and return the verified text paths. The configured Transcribe route selects native OCR only for `TRANSCRIBE_MODEL=mistral-ocr`.

**Tool 4 (arXiv):** LaTeX source preferred
```bash
mkdir -p "$SCRATCH_DIR/arxiv-{ID}" && cd "$SCRATCH_DIR/arxiv-{ID}" && \
  curl -fsSL "https://arxiv.org/src/{ID}" -o source.tar.gz && tar -xzf source.tar.gz
```

Use the assigned scratch directory for work in progress. Keep verified reusable source files under the repository’s `.cache/sources/`, including the arXiv text needed for citations. Reuse a completed cached copy after verifying its identity and version. When workers fetch the same work concurrently, use separate scratch locations and agree on a single completed copy before linking it from their reports. Never overwrite another worker’s evidence in use.

### Error Recovery (CRITICAL)
Do NOT treat one failure as permission to skip remaining downloads.
- exit code 23 → mkdir -p the directory first, then retry
- Timeout → retry with --no-images; if still fails, try webpage_to_md.py
- Empty output → try with -s "article" selector
- Permission denied → use full conda path
- If both scripts fail for a URL → DROP it, pick next URL from search results

### Phase 3: Verify Downloads
Check each manifest entry against the actual readable paths returned by the extraction tool. Count a distinct work once, including when it spans several `.tex` files. Identify the relevant parts or any known omissions. Mark each entry as newly downloaded or reused. Check status, title, size and content when a short file, login page or subscription footer raises a question. For retrieval-only assignments, return the paths, dates and status without findings. Record failures honestly; discovery of a URL is not retrieval.

### Source manifest

Include these fields in the research report’s source list. A retrieval-only helper returns the manifest directly.

```
=== RESEARCH MANIFEST ===
Query: [the user's original query]
Run directory: [the absolute run directory supplied by the main agent]
Sources retrieved: [N]
Sources failed: [M]
If the search was narrower than usual: [brief reason, when applicable]

| Source ID | Actual local path(s) | Original URL | Title | Written | Accessed/checked | Downloaded or reused | Scope/status |
|---|---|---|---|---|---|---|---|
| 1 | [all relevant paths for this source] | [URL] | [title] | [date or unknown] | [date] | [downloaded/reused] | [available parts and omissions] |

Failed URLs (dropped — do not cite):
- https://paywalled-site.com/article — reason: paywall, no preprint found
- https://broken-link.com — reason: 404 after retries

Supplementary (searched but not retrieved — NOT citable, for reference only):
- https://reddit.com/r/topic/... — community discussion
- https://news-site.com/article — rehashes source #3
- [list relevant leads not selected for download]
=== END MANIFEST ===
```

A retrieval-only assignment ends with the manifest. A research assignment continues to reading and writing the assigned report.
