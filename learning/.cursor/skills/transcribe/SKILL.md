---
name: transcribe
description: >-
  Transcribe PDFs and note images (tall single-page OneNote/GoodNotes exports,
  multi-page typeset/LaTeX/scanned PDFs, or folders of phone photos of notebook
  pages) into one Quarto .qmd file with LaTeX math, colourful tables,
  OpenAI-style diagrams (including Venn SVGs and self-loops), and hvplot+bokeh
  plots, followed by mandatory lightweight vision verification. Use when the
  user wants handwritten notes, tablet PDF exports, textbooks, lecture PDFs, or
  page photos transcribed, OCR'd, converted to qmd/markdown, or stitched into a
  single document.
---

# Transcribe

One skill turns PDFs (tall single-page tablet exports or multi-page typeset/scanned documents) or page photos into `<input folder>/transcribed/<name>.qmd`: YAML front matter, Pandoc Markdown, `$...$` inline math, `$$\n...\n$$` display math, and structured visuals (see [Visuals](#visuals)).

```bash
SCRIPT=.cursor/skills/transcribe/scripts/transcribe_notes.py

# Step 1 (ALWAYS first — never read .env directly):
python "$SCRIPT" --check-config

# Transcribe PDFs or photo folders:
python "$SCRIPT" "path/to/notes.pdf"                    # one PDF (auto-splits tall single-page PDFs)
python "$SCRIPT" folder1 folder2                        # every *.pdf in these folders
python "$SCRIPT" --images pages/ --title "Lecture 1"    # folder of page photos/screenshots, in name order
python "$SCRIPT" --crop-only "path/to/notes.pdf"        # pre-split + render/crop only; no model calls
```

Inputs and every other existing file are never modified. Outputs go only to `transcribed/`. To preview a result, render it: `quarto render "<name>.qmd" --to html`. Plots need the `ai-learning-gems` Jupyter kernel.

## Configuration (`.env`) — Do NOT Read `.env` Directly

**Privacy rule (non-negotiable across all agent harnesses):** Never `cat`, open, grep, or read `.env` directly. The very first command MUST be:

```bash
python .cursor/skills/transcribe/scripts/transcribe_notes.py --check-config
```

It reads **only** the four keys below (via `python-dotenv`, falling back to shell env), prints the parsed values with `TRANSCRIBE_API_KEY` masked, and **exits non-zero** if any key is missing. By default it checks `$TRANSCRIBE_NOTES_ENV` / `--env`, then `<cwd>/.env`, then `<repo root>/.env`.

| Variable | Meaning |
|---|---|
| `TRANSCRIBE_MODEL` | Vision model name for transcription (called as `openai/<name>` via `litellm`) |
| `TRANSCRIBE_BASE_URL` | OpenAI-compatible base URL ending in `/v1` |
| `TRANSCRIBE_API_KEY` | API key (printed only as `<set, N chars>`) |
| `TRANSCRIBE_VERIFICATION_MODEL` | Lightweight vision model to use for the mandatory verification subagent |

If `--check-config` fails (missing `.env` or any missing key), **stop and prompt the user** to set up those keys in `.env` (template is in `.env.template`), and confirm which model they want used for the verification subagent.

Python dependencies: `litellm`, `slowburn`, `pymupdf`, `numpy`, `PyYAML`, `python-dotenv`. Diagrams need `typst` on `PATH` or in the `ai-learning-gems` conda env.

## Tall Single-Page PDFs (OneNote / GoodNotes)

When given a single continuous tall PDF (`page_count == 1` and `height / width > 1.8`), `transcribe_notes.py` automatically calls `scripts/split_onenote_pdf.py` to vector-split it into clean A4 pages under `.work/<name>/split/<name>.pdf` (saving seam previews and `report.json` under `.work/<name>/debug_seams/`) before rendering each sheet intact.

Both helpers are also runnable standalone inside this skill:

```bash
python .cursor/skills/transcribe/scripts/inspect_pdf.py input.pdf
python .cursor/skills/transcribe/scripts/split_onenote_pdf.py \
  --input input.pdf --output split/input.pdf --paper a4 --debug-dir debug_seams
```

Important PDF-splitting guardrails:
- Always use `import pymupdf` (never standalone `fitz` package).
- Never use `Page.clip_to_rect()` for handwriting (it keeps intersecting strokes whole); `split_onenote_pdf.py` uses `Page.show_pdf_page(..., clip=...)` to graft the source page once as a shared Form XObject. Clipped strokes remain hidden inside the PDF stream — this is **not** redaction.
- Call `src.bake(annots=True, widgets=True)` in memory when `annot_count > 0` (handled automatically; for annotated exports, prefer PyMuPDF with MuPDF `1.28.5+`).
- Call `page.remove_rotation()` when `rotation != 0` (handled automatically).
- If `cropbox_position != [0.0, 0.0]`, verify page 1 alignment after splitting.
- Never rasterize an entire oversized canvas (>200 in) at once; `split_onenote_pdf.py` scans narrow horizontal strips at low DPI.
- Save with `deflate=1` (Flate), never `deflate=2` or `deflate=True` with `compression_effort`.
- If `report.json` shows `dirty_cut_count > 0`: widen `--search-frac` (e.g., `0.28–0.35`), raise `--ink-delta` (e.g., `35–60`) for faint gridlines/tinted paper, or pass `--manual-cuts "y1,y2,..."`. Pass `--no-auto-split` to `transcribe_notes.py` only if you want raw direct slicing instead.

## How the Pipeline Works

1. **Pages.**
   - **Tall single-page PDFs** (`page_count == 1`, `h/w > 1.8`): auto vector-split into A4 sheets via `scripts/split_onenote_pdf.py`.
   - **Standard PDFs** (`h/w <= 1.8`): rendered intact as one 2048px-wide image per page so tables, figures, and formulas are never sliced. (Multi-page tall pages use whitespace-gap slicing at ~1100px with 70px overlap fallback.)
   - **Photos** (`--images`): EXIF rotation applied and downscaled to 2400px on the long side.
2. **Transcribe**, up to 10 calls in parallel via `slowburn.create_llm(limits=dict(concurrency=10))` at temperature 0, with retries. `TRANSCRIBE_SYSTEM_PROMPT` asks for verbatim Markdown + LaTeX and every visual as a fenced YAML spec (`table`, `diagram`, or `plot`). Any inline math span with unbalanced `()` or single-line `\{\}` triggers a targeted `math-repair` vision call (`repair_unbalanced_math`) to restore missing delimiters verbatim.
3. **Perfect every visual** (`scripts/visual_loop.py`, `--visual-rounds N`, default 3, `0` = skip): crop close-up sketch → redraft → render (Typst for diagrams, exact vector SVG for `venn:`, Quarto + Playwright screenshot for tables/plots) → critique (`SCORE` 0–10, `VERDICT`, `ISSUES`, revised spec) → repeat until `>= 9` or accepted. Intermediates live in `.work/<name>/visuals/vNN-<kind>/` and scores in `visuals/summary.json`.
4. **Stitch.** 3 blocks on each side of every cut go to the model to repair only what the cut broke (sentences, lists, split tables, `$$` blocks, duplicate overlaps). Accepted only if characters match >= 90%; otherwise concatenated (`repair rejected`).
5. **Convert to `.qmd`** (`to_qmd`): escapes Pandoc `fancy_lists` / `~ ^ @ <tag`, preserves line breaks, renders visual specs via `scripts/visuals.py`, and promotes the first `# Title` to YAML `title`.
6. **Check.** Parses with `quarto pandoc -t json` and reports `LINT` warnings (unrendered specs are kept in collapsed callouts, never dropped).

## Mandatory Verification Step (Required Across All Harnesses)

Transcription is **not complete** until every page (or batch of up to 30 pages for long books) has been checked by a lightweight vision-capable verification subagent:

1. Use the model named by `TRANSCRIBE_VERIFICATION_MODEL` (printed by `--check-config`). **If the active harness cannot use that exact model name or it is unset, ask the user which lightweight vision-capable model to use via subagent before proceeding.**
2. Respect user privacy rules: if the user asked the main agent not to read the PDF/images/transcript, only the verification subagent should inspect page images against the transcript.
3. Instruct the verification subagent strictly: compare each source page image (under `.work/<name>/chunks/` or `pages/`) against the corresponding portion of the `.qmd` and output **only**:
   - `"Page is transcribed correctly"`, or
   - exact transcription discrepancies (missing/wrong words, symbols, math, tables, captions, or diagrams) — **no style, formatting, or content commentary**.
4. Record page-by-page results in `<output>/review-log.md` and report clean/blank/flagged counts to the user.

## Visuals

Every drawing is classified as one of three kinds sharing one palette (`gray blue green red violet rose amber teal`):

| Kind | What counts | Rendered as | Style source |
|---|---|---|---|
| **Table** | any grid of cells (confusion matrices, value grids, truth tables) | raw HTML table (`.nv-table`), Markdown + math in cells, tinted cells, legend pills | `assets/nv-visuals.css` |
| **Diagram** | boxes/points joined by arrows, flow charts, trees, sets, Venn diagrams | Typst + Fletcher figure (or vector SVG for `venn:`), embedded as numbered figure | `assets/nv-diagram.typ` |
| **Plot** | anything with axes (curves, ROC/PR, distributions, scatter) | two hvplot + bokeh cells + original sketch in collapsed callout | `scripts/visuals.py` → `render_plot` |

Spec formats live once in `TRANSCRIBE_SYSTEM_PROMPT` (`VISUALS`) in `scripts/transcribe_notes.py`; `scripts/visuals.py` accepts those exact fields (including `nv-loop()` self-loops and `venn:` shaded 2-/3-circle SVG diagrams).

## Outputs

```
<input folder>/transcribed/
├── <name>.qmd                         ← final Quarto document
├── review-log.md                      ← mandatory verification log
├── figures/
│   ├── nv-visuals.css
│   ├── <slug>-diagram-N.{typ,svg,png}
│   └── <slug>-plot-N-sketch.jpg
└── .work/<name>/
    ├── split/                         ← vector-split A4 PDF (tall single-page inputs only)
    ├── debug_seams/                   ← report.json + seam PNGs (tall single-page inputs only)
    ├── chunks/ or pages/              ← images sent to the model
    ├── visuals/vNN-<kind>/            ← sketch, drafts, renders, critiques, final.yaml
    ├── visuals/summary.json
    ├── chunks_md/
    ├── stitched.md
    └── cache/<hash>.md                ← cached responses (re-runs are free)
```

Re-running is idempotent. Changing a prompt bumps `PROMPT_VERSION`, invalidating the cache. Changing only the renderer re-renders from cache in seconds.

## Agent Checklist

1. Run `python .cursor/skills/transcribe/scripts/transcribe_notes.py --check-config` **first** (never read `.env` directly). If any key is missing, stop and ask the user to configure `.env` and confirm the verification subagent model.
2. Run transcription. Watch logs for `dirty_cuts`, `cropbox_position`, `FAILED`, `forced cuts`, `repair rejected`, `LINT`, and per-visual round scores.
3. Re-run the same command if any call failed (only failed calls retry).
4. Run the **mandatory verification subagent** (using `TRANSCRIBE_VERIFICATION_MODEL` or the user-confirmed subagent model) and write `review-log.md`.
5. Optionally render a scratch HTML copy with `quarto render` + `scripts/snapshot_html.py` when visual inspection is permitted.
6. Report output path, split stats (if tall PDF), visual counts and scores from `summary.json` (flag any `< 8`), `LINT` / rejected seams, and verification summary.

## Files

- `scripts/transcribe_notes.py` — main pipeline & `--check-config`
- `scripts/inspect_pdf.py` — structural pre-flight PDF inspector
- `scripts/split_onenote_pdf.py` — whitespace-aware vector splitter for tall single-page PDFs
- `scripts/visuals.py` — table, Typst/Fletcher diagram, Venn SVG, and hvplot+bokeh plot renderer
- `scripts/visual_loop.py` — crop → redraft → render → critique loop
- `scripts/snapshot_html.py` — Playwright screenshot helper for rendered HTML QA
- `assets/nv-diagram.typ`, `assets/nv-visuals.css` — styling kits
