---
name: transcribe
description: >-
  Transcribe private PDFs and note images (tall single-page OneNote/GoodNotes
  exports, multi-page typeset/LaTeX/scanned PDFs, or folders of page photos)
  into Quarto .qmd files in 30-page batches with LaTeX math, colourful tables,
  OpenAI-style diagrams (including Venn SVGs and self-loops), and hvplot+bokeh
  plots — followed by mandatory verification and mechanical-fixing subagents.
  Assume every document is strictly private: the main agent MUST NEVER read the
  PDF, page images, seam previews, or transcript text. Trigger phrases:
  "transcribe", "transcribe this document", "transcribe this PDF", "transcribe
  these notes", "OCR this PDF", "convert this PDF to qmd/markdown", or "stitch
  notes".
---

# Transcribe

Delegation is required for every document, including public learning material. The main agent coordinates the pipeline and workers; it must not take over their document inspection, verification, fixing, or organization work. Detailed excerpts and exact corrections remain available in the worker audit logs.

End-to-end, privacy-first transcription workflow designed so **any brand-new agent harness** can run it verbatim with zero prior context.

## Privacy Rules (NON-NEGOTIABLE — Read First)

**Assume EVERY document passed to this skill is strictly private (e.g., medical records, confidential notes, private books).** The user may configure subagents on ZDR (zero-data-retention) models while the main agent runs on a different harness/model.

1. **Main agent must NEVER read the document or ANY artifact derived from its content:**
   - Do NOT open, read, inspect, search, or print the source PDF, split PDF, chunk PNGs, seam PNGs (`debug_seams/*.png`), visual sketches/renders (`sketch.jpg`, `render.png`, `critique.md`), `visuals/details.json`, `extracted-toc.md`, or transcribed `.qmd` / `stitched.md` / `chunks_md/` text.
   - Do NOT read Table of Contents titles, headings, captions, or prose snippets from the document.
   - When reading `review-log.md`, `fix-log.md`, or `toc-fix-log.md`, read only the structured status lines/counts/page numbers — never echo large passages of document content into chat.
2. **Main agent may read ONLY:**
   - `--check-config` stdout (masked API key only),
   - structural JSON metadata (`inspect_pdf.py` output, `debug_seams/report.json`, `chunks.json`),
   - `visuals/summary.json` (pure numeric/metadata only: `visual`, `kind`, `rounds`, `scores`, `best`),
   - `merge_and_toc.py` stdout (paths, batch/line/heading counts only — zero titles/text),
   - CLI logs (`dirty_cuts`, `cropbox_position`, `FAILED`, `forced cuts`, `repair rejected`, `LINT`), and
   - the subagents' returned metadata and shell-selected `SUMMARY`, `FLAGGED_PAGES`, and `TOC_PAGES` status lines from their private logs.
3. **Main agent must NEVER read `.env` directly:** Never `cat`, open, grep, or print `.env`. Always run `--check-config` first — it reads only the `TRANSCRIBE_*` settings and `MISTRAL_API_KEY` and masks the API key.
4. **Only subagents inspect page images and document text:**
   - **Verification subagent** (`TRANSCRIBE_VERIFICATION_MODEL`) reads each 30-page batch's images, rendered figures, and batch transcript; records `FLAGGED_PAGES` and `TOC_PAGES` in `review-log.md`.
   - **Fixing subagent** (`TRANSCRIBE_FIXING_MODEL`) reads **ONLY the flagged pages' images** + `review-log.md` + batch transcript, applies mechanical fixes, and writes `fix-log.md`.
   - **TOC-fixing subagent** (`TRANSCRIBE_FIXING_MODEL`) reads the merged `.qmd`, `extracted-toc.md`, and **ONLY `TOC_PAGES` images**, aligns heading levels cleanly, and writes `toc-fix-log.md` (counts + line/level changes only).

## Canonical Folder Layout

Always stage each document under `.cache/sources/<doc-slug>/` (gitignored):

```text
.cache/sources/<doc-slug>/
├── <original>.pdf                     # untouched copy of the input PDF
├── split/
│   └── <original>.pdf                 # vector-split A4 PDF (tall single-page PDFs only)
├── debug_seams/
│   ├── report.json                    # numeric cut metadata (main agent MAY read)
│   └── p0_cutNNN_yNNN.png             # seam previews (main agent must NOT read)
└── transcribed/
    ├── <original>.qmd                 # final merged single-document Quarto file (all batches)
    ├── <original>-p1-30.qmd           # intermediate 30-page processing batch
    ├── <original>-p31-60.qmd          # next 30-page processing batch, etc.
    ├── review-log.md                  # verification subagent audit log (incl. TOC_PAGES)
    ├── fix-log.md                     # fixing subagent log
    ├── toc-fix-log.md                 # TOC-fixing subagent log (counts + L: H_old -> H_new)
    ├── figures/
    │   ├── nv-visuals.css
    │   ├── <slug>-diagram-N.{typ,svg,png}
    │   └── <slug>-plot-N-sketch.jpg
    └── .work/
        ├── <original>/
        │   └── extracted-toc.md       # line-numbered heading outline (subagents ONLY)
        └── <batch-title>/
            ├── chunks/                # chunk_NNN.png sent to transcription & subagents
            ├── chunks.json            # maps chunk_NNN.png -> true 0-based page index
            ├── visuals/summary.json   # strictly numeric visual scores per round
            ├── visuals/details.json   # critique issue text (subagents ONLY; main agent must NOT read)
            └── cache/                 # cached LLM responses (re-runs are free)
```

Run commands from the Git repository root with `TMPDIR` set to `REPO_ROOT/.cache/tmp/`. Create that directory before invoking subprocess tools.

## Step-by-Step Workflow (Follow in Exact Order)

### Step 1 — Check `.env` Config (ALWAYS First)

Never read `.env` directly. Run:

```bash
python .agents/skills/transcribe/scripts/transcribe_notes.py --check-config
```

It prints **only** the transcribe settings and the masked Mistral key (checking `$TRANSCRIBE_NOTES_ENV` / `--env`, then `<cwd>/.env`, then `<repo root>/.env`):

| Variable | Meaning |
|---|---|
| `TRANSCRIBE_MODEL` | Set exactly `mistral-ocr` for native Mistral OCR. Other values select the existing vision-model route. |
| `MISTRAL_API_KEY` | Required only for native Mistral OCR. Always mask it in status output. |
| `TRANSCRIBE_BASE_URL` | OpenAI-compatible base URL ending in `/v1` |
| `TRANSCRIBE_API_KEY` | API key (always printed masked as `<set, N chars>`) |
| `TRANSCRIBE_VERIFICATION_MODEL` | Lightweight vision subagent model for auditing each 30-page batch |
| `TRANSCRIBE_FIXING_MODEL` | Higher-reasoning vision subagent model for mechanically fixing flagged pages |

If `--check-config` exits non-zero (missing `.env` or any missing key), **STOP and prompt the user** to configure the missing keys in `.env` (see `.env.example`), and confirm which subagent models to use in the active harness for verification and fixing.

Use the **`ai-learning-gems`** conda environment (the only Python environment required by this repo — see `README.md`). Check its path via `$(conda info --base)/envs/ai-learning-gems/bin/python` (or `~/.conda/envs/ai-learning-gems/bin/python` if conda placed user envs under `$HOME/.conda/envs/`). All Python dependencies (`litellm`, `slowburn`, `pymupdf`, `numpy`, `PyYAML`, `python-dotenv`, `playwright`) are in `requirements.txt`; diagrams also require `typst`, `poppler` (`pdftotext`/`pdfinfo`), and `imagemagick` (`magick`).

## Select the transcription backend

Use native Mistral OCR only when `TRANSCRIBE_MODEL` is exactly `mistral-ocr`. That mode uses `MISTRAL_API_KEY` through the Mistral SDK. It bypasses vision transcription, seam-model calls, and visual redrafting. OCR-extracted images are retained under `figures/`.

Other model values use the configured vision endpoint with `TRANSCRIBE_BASE_URL` and `TRANSCRIBE_API_KEY`. They retain the current transcription, visual repair, and caching workflow.

Both modes retain document isolation, 30-page processing batches, verification/fixing workers, and final merging. Configure the verification and fixing model names in both modes. `--check-config` validates the keys for the selected backend and masks credentials.

The default output remains one merged `.qmd`. For an explicitly requested chapter/index organization, an authorized private worker can use the preserved [PDF organization procedure](prompts/pdf-to-qmd.md) after transcription. The main agent receives metadata only. TODO: a programmatic chapter/index output mode remains unimplemented.

### Step 2 — Stage Input & Handle by Input Format

#### For PDFs (Primary Format)

1. Save/copy the input untouched to `.cache/sources/<doc-slug>/<original>.pdf`.
2. **Pre-flight structural check** (run by the main agent; prints geometry/metadata JSON only, never document text):
   ```bash
   python .agents/skills/transcribe/scripts/inspect_pdf.py ".cache/sources/<doc-slug>/<original>.pdf"
   ```
   Check these fields:
   - `page_count` and `aspect_h_over_w`: determine whether splitting is needed.
   - `annot_count`: if `> 0`, `split_onenote_pdf.py` calls `src.bake(annots=True, widgets=True)` in memory (for annotated exports, prefer PyMuPDF with MuPDF `1.28.5+`).
   - `rotation`: if `!= 0`, `split_onenote_pdf.py` calls `page.remove_rotation()` in memory.
   - `cropbox_position`: if `!= [0.0, 0.0]`, flag for alignment check during verification.
   - `exceeds_acrobat_200in` (`> 14400 pt`): expected for tall OneNote exports; inspect only in PyMuPDF / Preview / Chrome.
   - `bbox_types`: `stroke-path` / `fill-path` / `fill-text` means true vectors; only `fill-image` means pre-rasterized (still splits losslessly).
3. **If single-page tall PDF (`page_count == 1` and `aspect_h_over_w > 1.8`):** vector-split it into A4 sheets first (without reading the PDF or seam PNGs):
   ```bash
   python .agents/skills/transcribe/scripts/split_onenote_pdf.py \
     --input ".cache/sources/<doc-slug>/<original>.pdf" \
     --output ".cache/sources/<doc-slug>/split/<original>.pdf" \
     --paper a4 \
     --debug-dir ".cache/sources/<doc-slug>/debug_seams"
   ```
   Check `.cache/sources/<doc-slug>/debug_seams/report.json` (metadata only):
   - Confirm `output_page_count`, `mupdf_warnings == ""`, and file size roughly similar to input (shared Form XObject grafting).
   - **If `dirty_cut_count > 0`:** re-run with wider `--search-frac` (e.g. `0.28–0.35`) or higher `--ink-delta` (e.g. `35–60` for faint gridlines/tinted paper) until `dirty_cut_count == 0` (or ask the user to inspect `debug_seams/*.png` and supply `--manual-cuts "y1,y2,..."`).
   - Set `TARGET_PDF=".cache/sources/<doc-slug>/split/<original>.pdf"`.
   - *(Note: `transcribe_notes.py` also auto-splits tall single-page PDFs into `.work/<name>/split/` if you pass the raw file directly, unless `--no-auto-split` is set. Running `split_onenote_pdf.py` explicitly first is recommended so you can check `report.json` before spending transcription calls.)*
4. **If standard multi-page PDF (`page_count > 1` or `aspect_h_over_w <= 1.8`):** skip splitting; set `TARGET_PDF=".cache/sources/<doc-slug>/<original>.pdf"`. Each page with `h/w <= 1.8` is rendered intact as one 2048px-wide image so tables, figures, and formulas are never sliced.

Key PDF-splitting guardrails:
- Always use `import pymupdf` (never standalone `fitz` package).
- Never use `Page.clip_to_rect()` for handwriting (it keeps intersecting strokes whole); use `Page.show_pdf_page(..., clip=...)`. Clipped strokes stay hidden in the PDF stream — this is **not** redaction.
- Never rasterize an entire oversized canvas (>200 in) at once; `split_onenote_pdf.py` scans narrow horizontal strips at low DPI.
- Save with `deflate=1` (Flate), never `deflate=2` or `deflate=True` with `compression_effort`.

#### For Page Photos (`--images`)

If given a folder of phone photos/screenshots (non-PDF), skip `inspect_pdf.py` and `split_onenote_pdf.py` and invoke `transcribe_notes.py --images <folder> --title "<Title>" -o ".cache/sources/<doc-slug>/transcribed"` (EXIF rotation is applied and images are downscaled to 2400px on the long side). Then follow the exact same verification and fixing steps below.

### Step 3 — Transcribe 30 Pages at a Time

Process `TARGET_PDF` in **30-page batches** (`1-30`, `31-60`, `61-90`, ... until the final page). For documents with `<= 30` pages, run a single batch (`--pages 1-N`, or omit `--pages`).

```bash
python .agents/skills/transcribe/scripts/transcribe_notes.py \
  "$TARGET_PDF" \
  --pages 1-30 \
  -o ".cache/sources/<doc-slug>/transcribed"
```

*(Note: output file is `.cache/sources/<doc-slug>/transcribed/<stem>-p1-30.qmd`. On average, 30 pages take ~30 whole-page calls for standard/split PDFs, or ~90 calls if multi-page tall pages are sliced — plus visual redraft/critique rounds and seam repairs.)*

For the vision backend, a retry reuses cached chunk calls. Native OCR reuses completed batch output when its source fingerprint matches. Retry incomplete work without inspecting its document text in the main agent. Main agent inspects only structural logs, `LINT` counts, and numeric scores from `visuals/summary.json`. Workers may inspect private `.work/<batch>/lint.json` diagnostics.

### Step 4 — Mandatory Verification Subagent (Per 30-Page Batch)

After **each** 30-page batch finishes, spawn a **separate Verification Subagent** using `TRANSCRIBE_VERIFICATION_MODEL` (if unavailable in the active harness, ask the user which lightweight vision-capable model to use).

Pass the prompt template at [prompts/verify_subagent.md](prompts/verify_subagent.md) **verbatim**, substituting only its `{{...}}` placeholders:
- `{{PAGE_RANGE}}` (e.g. `1-30`)
- `{{CHUNK_IMAGES_DIR}}` (`.cache/sources/<doc-slug>/transcribed/.work/<batch-title>/chunks`)
- `{{TRANSCRIPT_PATH}}` (`.cache/sources/<doc-slug>/transcribed/<stem>-p1-30.qmd`)
- `{{FIGURES_DIR}}` (`.cache/sources/<doc-slug>/transcribed/figures`)
- `{{VISUAL_ISSUES}}` (list any visual from `visuals/summary.json` whose best score is `< 8` or failed to render, or `none`)
- `{{AUDIT_LOG_PATH}}` (`.cache/sources/<doc-slug>/transcribed/review-log.md`)
- `{{VERIFICATION_MODEL}}` (model name from `--check-config` or confirmed by user)

The verification subagent compares every page image in the batch against the transcript **and every rendered figure PNG/SVG in `FIGURES_DIR`** strictly for **transcription accuracy only** (no style/content/formatting commentary), appends results to `review-log.md`, and returns `SUMMARY` + `FLAGGED_PAGES`.

**Main agent uses only the returned `SUMMARY`, `FLAGGED_PAGES`, and `TOC_PAGES` metadata.** To recover status from disk, select only those lines with the shell; never open the full private review log.

### Step 5 — Mandatory Mechanical Fixing Subagent (If Any Page Is Flagged)

If `FLAGGED_PAGES` for the batch is non-empty, spawn a **second, separate Fixing Subagent** using `TRANSCRIBE_FIXING_MODEL` (if unavailable in the active harness, ask the user which higher-reasoning vision-capable model to use).

Pass the prompt template at [prompts/fix_subagent.md](prompts/fix_subagent.md) **verbatim**, substituting only its `{{...}}` placeholders:
- `{{PAGE_RANGE}}`
- `{{FLAGGED_PAGES}}` (exact flagged page numbers from `review-log.md`)
- `{{CHUNK_IMAGES_DIR}}`
- `{{TRANSCRIPT_PATH}}`
- `{{FIGURES_DIR}}`
- `{{AUDIT_LOG_PATH}}` (`review-log.md`)
- `{{FIX_LOG_PATH}}` (`.cache/sources/<doc-slug>/transcribed/fix-log.md`)
- `{{FIXING_MODEL}}`

The fixing subagent reads **ONLY the flagged pages' images**, `review-log.md`, and the transcript; marks false positives (`FALSE_POSITIVE`) without editing; applies minimal mechanical fixes (`FIXED`) for genuine discrepancies; flags unrecoverable visual renders (`NEEDS_RERENDER`); and appends its report to `fix-log.md`.

**Main agent uses only the returned counts, page numbers, and status codes.** Recover only `SUMMARY` lines from disk if necessary; never open the full private fix log. Report counts (`clean`, `blank`, `fixed`, `false positives`, `needs re-render`, visual scores `< 8`, `LINT`), then proceed to the next 30-page batch (`31-60`, etc.) until the document is complete.

### Step 6 — Merge Into One `.qmd` & Run TOC-Fixing Subagent

30-page batches are purely **processing checkpoints**. The final deliverable is **one single combined Quarto `.qmd` file** (`.cache/sources/<doc-slug>/transcribed/<original>.qmd`) with aligned headings and `toc: true`.

1. **Merge batches deterministically (no LLM, zero stdout leak):**
   ```bash
   python .agents/skills/transcribe/scripts/merge_and_toc.py merge \
     ".cache/sources/<doc-slug>/transcribed" \
     --stem "<stem>" \
     --output ".cache/sources/<doc-slug>/transcribed/<stem>.qmd"
   ```
   *(Skip merge if the document was `<= 30` pages and already wrote `<stem>.qmd` directly.)*
2. **Extract line-numbered heading outline (zero stdout leak — main agent must NOT read `extracted-toc.md`):**
   ```bash
   python .agents/skills/transcribe/scripts/merge_and_toc.py toc \
     ".cache/sources/<doc-slug>/transcribed/<stem>.qmd" \
     --output ".cache/sources/<doc-slug>/transcribed/.work/<stem>/extracted-toc.md"
   ```
3. **Run the TOC-Fixing Subagent** using `TRANSCRIBE_FIXING_MODEL` with [prompts/fix_toc_subagent.md](prompts/fix_toc_subagent.md) **verbatim** (substituting `{{MERGED_QMD_PATH}}`, `{{EXTRACTED_TOC_PATH}}`, `{{TOC_PAGES}}` aggregated from `review-log.md`, `{{CHUNK_IMAGES_DIR}}`, `{{AUDIT_LOG_PATH}}`, `{{TOC_FIX_LOG_PATH}}`, `{{FIXING_MODEL}}`).
4. **Main agent uses the TOC worker's returned counts and status only.** Recover only `SUMMARY` lines from disk if necessary; never open the full private TOC fix log. Flag `NEEDS_RERENDER` visuals or scores `< 8` from `summary.json`, then report the final summary.

## Pipeline Internals & Visuals

1. **Transcribe** (up to 10 concurrent calls, temp 0, cached in `.work/<batch>/cache/`): verbatim Markdown + LaTeX (`PROMPT_VERSION = "v13"`), plus targeted `repair_unbalanced_math()` vision calls for inline `$...$` spans with unbalanced `()` or single-line `\{\}`.
2. **Visual loop** (`scripts/visual_loop.py`, `--visual-rounds 3`): crop close-up → redraft → render → critique → repeat until `>= 9` or accepted. For standard multi-page PDFs (non-split), diagrams scoring `< 8` automatically fall back to a crisp tight crop of the original source figure (`status: "cropped_source"`, disable with `--no-fallback-crop`; enable on handwritten notes with `--fallback-crop`). Plots always use `hvplot` + `bokeh`. `summary.json` records `{visual, kind, page, rounds, scores, best, status}` (strictly numeric/metadata-only).
3. **Stitch**: repairs 3 blocks on each side of each cut (accepted only if >= 90% character similarity).
4. **Convert & Check**: `to_qmd` + `quarto pandoc -t json` `LINT` checks.

Every drawing uses one shared palette (`gray blue green red violet rose amber teal`):

| Kind | Rendered as | Style source |
|---|---|---|
| **Table** | raw HTML `.nv-table` with Markdown + math, tinted cells, legend pills | `assets/nv-visuals.css` |
| **Diagram** | Typst + Fletcher figure (with `nv-loop()` self-loops) or exact vector SVG for `venn:` | `assets/nv-diagram.typ` |
| **Plot** | two `hvplot` + `bokeh` cells + collapsed original sketch | `scripts/visuals.py` → `render_plot` |

## Files

- `prompts/verify_subagent.md` — verbatim prompt template for the Verification Subagent
- `prompts/fix_subagent.md` — verbatim prompt template for the Fixing Subagent
- `prompts/fix_toc_subagent.md` — verbatim prompt template for the TOC-Fixing Subagent
- `scripts/transcribe_notes.py` — main pipeline, `--check-config`, `--pages START-END`, auto-split hook
- `scripts/merge_and_toc.py` — privacy-safe batch `.qmd` merger & line-numbered TOC extractor
- `scripts/inspect_pdf.py` — structural JSON pre-flight PDF inspector
- `scripts/split_onenote_pdf.py` — whitespace-aware vector splitter for tall single-page PDFs
- `scripts/visuals.py` — table, Typst/Fletcher diagram, Venn SVG, and `hvplot`+`bokeh` plot renderer
- `scripts/visual_loop.py` — crop → redraft → render → critique loop
- `scripts/snapshot_html.py` — Playwright screenshot helper for rendered HTML QA
- `assets/nv-diagram.typ`, `assets/nv-visuals.css` — styling kits
