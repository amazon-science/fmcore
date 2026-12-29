---
name: trace-citing-papers
description: Find papers that cite a starting paper or a list of papers using OpenAlex, export their metadata, and trace how research developed. Use for forward citation searches, later related work, and citation tracing in bulk.
---

# Trace Citing Papers

Find **papers that cite the supplied papers**. Use **OpenAlex as the only
citation provider**. Its OR filters allow bulk lookups and bulk citation
queries; the helper records which starting papers each result cites.
References listed by the starting paper are outside this workflow.

## Collect citing papers

Use Python 3.10+; the helper has no third-party dependencies. Resolve
`<skill-directory>` to the folder containing this file. Choose an output
folder under `.cache/trace-citing-papers/<run-id>/`, outside the skill folder, unless the user explicitly chooses another location. Keep generated retrieval files internal and present the requested findings in chat; do not ask the user to read the JSON, CSV, or Markdown outputs.

Accepted inputs: OpenAlex work IDs/URLs, DOIs/DOI URLs, arXiv IDs/URLs, or
exact paper titles. Prefer identifiers. For an ambiguous title, inspect the
candidates in `seeds.json` and obtain the correct identifier; do not choose
the highest-ranked search result.

```bash
# A starting paper
python3 <skill-directory>/scripts/citing_papers.py \
  --paper https://arxiv.org/abs/2510.21652 --out .cache/trace-citing-papers/astabench

# A list, including 20 papers: 1 identifier or title per line
python3 <skill-directory>/scripts/citing_papers.py \
  --input papers.txt --out .cache/trace-citing-papers/field

# Continue an interrupted download with exactly the same inputs and options
python3 <skill-directory>/scripts/citing_papers.py \
  --input papers.txt --out .cache/trace-citing-papers/field --resume
```

For downloads needing more than the first page, supply a verified free
OpenAlex key through `OPENALEX_API_KEY`. Get it from
https://openalex.org/settings/api. Do not put the key in commands, files,
reports, or chat. Do not create accounts or request activation emails
without the user's instruction.

The helper batches up to 100 starting papers, requests `corpus=all`, follows
cursor pages, and deduplicates by OpenAlex work ID. It preserves shared
citations as separate rows in `citation_edges.csv`. It also retrieves arXiv
metadata in batches for papers with an identifiable arXiv record. Use
`--no-arxiv` if that enrichment is unnecessary; the citation graph still
comes only from OpenAlex.

The detailed list includes explicit `paper_url`, `arxiv_url`, and
`arxiv_urls` fields in JSON and CSV, plus clickable links in Markdown.
An arXiv URL is exported when its ID is identifiable, including when
metadata enrichment is disabled or fails. If the paper URL is unavailable,
`paper_url_source` labels the OpenAlex record URL used as a fallback.

Read `coverage.json` before describing results as complete. Exit status `2`
means unresolved starting papers or incomplete citation retrieval; useful
partial outputs remain available. A failed request is never a successful
search with 0 citations. Resume uses cached successful pages, so use a new
output folder for a fresh search. See
[OpenAlex retrieval and outputs](#openalex-retrieval-and-outputs) for output fields,
current API details, and troubleshooting.

## Explain the progression of the field

Read the starting paper and use `citing_papers.md` to inspect the later
papers in date order. The export includes titles, available abstracts,
authors, reported venues, arXiv journal references, dates, and paper URLs.
Retain the full downloaded list; a reading shortlist is separate from
collection coverage.

Group relevant work by the scientific question or approach. For each
important change, identify what the later paper added: a method, an
evaluation, a new application, a replication, or a criticism. Read the
paper and its discussion of the earlier work before asserting that
relationship. Abstract-only assessments must be labelled as such.

Keep original arXiv submission dates, later revisions, and OpenAlex
publication dates separate. Publication venue metadata is reported
metadata, not proof of acceptance, peer review, or an ACL track.
Check official proceedings or the publisher when that distinction matters.
Repositories such as PubMed and institutional archives are listed
separately from preprint sources.
Keep a paper whose first submission predates the starting paper: its later
revision may contain the citation.

A citation alone establishes neither agreement nor a research advance.
Record background mentions and unrelated applications too. Do not infer
influence from citation counts or missing connections. “Complete” means
the queried OpenAlex results were collected at the recorded time; it does
not mean every citation in existence was indexed.

If further generations are requested, make a new input list from selected
citing papers' OpenAlex IDs and run the same helper in a new folder. Record
which papers were selected and why. Do not silently expand the search to
unbounded generations.


---

# OpenAlex retrieval and outputs

## Provider choice

Use OpenAlex alone for discovering citation relationships. OR filters
support up to 100 values, so 20 starting papers fit in a citation query.
`filter=cites:W1|W2` finds papers citing either work; a returned paper's
`referenced_works` identifies which supplied works it cites. Those IDs are
used for this mapping, not for exporting the starting paper's bibliography.

The helper uses `per_page=100` and `corpus=all`. It follows `next_cursor`,
checks the retrieved IDs against `meta.count`, and detects repeated
cursors. Separate seed `cited_by_count` values are also reported; they may
differ from the downloaded counts because records change, versions are
merged, or the selected corpus differs. Neither number is silently
substituted for the other.

Documentation checked on 2026-11-22:

- Filtering and OR limits: https://help.openalex.org/api/filtering/
- Cursor paging: https://help.openalex.org/api/paging/
- Keys, bearer authentication, and retry limits:
  https://help.openalex.org/api/authentication/
- arXiv metadata API: https://info.arxiv.org/help/api/user-manual.html

The OpenAlex documentation currently requires a verified free key for
cursor pages after `cursor=*`. Anonymous queries can collect a small list
contained in the first page. Do not rely on the deprecated
`per_page=200`, old daily request allowances, or old request rate limits.
Keep the API key in `OPENALEX_API_KEY`; the helper sends it in an
Authorization header only to OpenAlex.

## Files

| File | Meaning |
|---|---|
| `run.json` | Inputs and options bound to this run; resume rejects changed inputs/options |
| `seeds.json` | Each supplied input, matched OpenAlex record, aliases, retrieved arXiv records, or unresolved title candidates |
| `citing_papers.json` | 1 record per retrieved OpenAlex ID, metadata sources, quality notes, and all supplied works it cites |
| `citing_papers.csv` | Same paper list; arrays are JSON within CSV cells |
| `citation_edges.csv` | `citing_openalex_id` → `cited_seed_openalex_id`; shared citing papers have multiple rows |
| `citing_papers.md` | Readable list sorted by first arXiv submission, else reported publication date |
| `coverage.json` | Resolution, batch paging status, downloaded counts, metadata gaps, and errors |
| `raw/` | Successful API responses with exact public request URL and retrieval time |

The helper intentionally does not merge different OpenAlex IDs by title.
Possible versions may remain separate. The raw responses preserve
OpenAlex's title, authorships, locations, and inverted abstract. arXiv
metadata, when retrieved, is kept separately in each paper's `arxiv`
field and supplies the displayed abstract, authors, and first submission
timestamp. Missing metadata is labelled, not guessed.

JSON and CSV preserve retrieved abstract text. Markdown renders simple
LaTeX `\href{URL}{label}` commands as links to the supplied URL, so LaTeX
braces do not become part of the rendered link target.

Every format exposes the citing paper's `paper_url` and its
`paper_url_source`. The preferred URL is a uniquely identified arXiv
record, else its DOI, else a retrieved location. When none is available,
the OpenAlex record URL is used with an explicit fallback label.
`arxiv_url` holds a single unambiguous canonical arXiv link;
`arxiv_urls` preserves all detected arXiv links if several IDs are present.
These links remain available with `--no-arxiv`; retrieving arXiv submission
dates and arXiv abstracts still requires metadata enrichment. Available
OpenAlex abstracts are exported in either mode.

`repository_sources` contains archives and indexes such as PubMed,
PubMed Central, and institutional repositories. A repository label alone
does not make it a preprint server. `preprint_sources` uses an explicit
preprint flag or a known preprint-server name. Reported publication venues
and `arxiv_journal_reference` are preserved separately. The latter is
included in CSV and Markdown as well as JSON.

`publication_date` means OpenAlex's reported date for that work.
`first_arxiv_submission` comes from Atom `published`; `last_arxiv_update`
comes from `updated`. Neither gives the submission date to a conference
or journal. A reported journal reference is also preserved as a string.

## Failures and interpretation

- HTTP 401/403: check key availability/activation and the current API
  instructions. Keep the partial outputs; never switch citation providers.
- HTTP 429: the helper retries short rate limits with bounded waits. Daily
  budget exhaustion or a long `Retry-After` stops that request. Resume
  later rather than retry indefinitely. A verified free key has a
  separate budget from the shared anonymous IP budget.
- Unresolved DOI/arXiv record: supply a verified OpenAlex ID. Missing DOI
  matches receive a direct lookup; arXiv inputs can also resolve through
  a unique exact title from arXiv metadata.
- Ambiguous title: choose among saved candidate records using the actual
  paper's authors/venue/identifier. Rerun corrected inputs in a new folder.
- Count changes, repeated pages, or unmatched citation relationships:
  inspect the raw query and batch error. The batch remains incomplete.
- Metadata errors: missing or malformed abstracts, dates, or authors are
  reported separately from whether citation collection finished. A valid
  inverted abstract can still contain bad source text; inspect it before
  quoting. Repository source labels do not establish peer review.

The script retrieves 1 generation. To follow more generations, supply the
chosen citing work IDs as new starting papers. A citation may be introduced
in a revision after the paper's first submission, so date order alone
cannot prove which work depended on which.
