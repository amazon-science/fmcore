---
name: transcribe-handwritten-notes
description: Transcribe handwritten notes (tall single-page tablet PDFs from GoodNotes/OneNote, or folders of phone photos of notebook pages) into one Quarto .qmd file with LaTeX math, colourful tables, OpenAI-style diagrams and hvplot+bokeh plots, using the OmniRoute vision model (muse-ember-max). Use when the user has handwritten-note PDFs or page photos (e.g. in raw-notes) and wants them transcribed, converted to qmd/markdown, or stitched into a single document.
---

# Transcribe Handwritten Notes

One command turns handwritten notes into `<input folder>/transcribed/<name>.qmd`. The output is a Quarto document: YAML front matter, Pandoc Markdown, `$...$` inline math and `$$\n...\n$$` display math. Every drawing becomes one of three visuals (see [Visuals](#visuals)).

```bash
PY="$HOME/miniconda3/envs/slowburn/bin/python"
SCRIPT="$(git rev-parse --show-toplevel)/.cursor/skills/transcribe-handwritten-notes/scripts/transcribe_notes.py"
cd "$HOME/workplace/raw-notes"

$PY $SCRIPT "statistics-1/1. Foundations of Inference.pdf"           # one PDF
$PY $SCRIPT statistics-1 statistics-2                                 # every *.pdf in these folders
$PY $SCRIPT --images binary-classification-metrics --title "Binary classification metrics"
                                                                      # a folder of page photos/screenshots, in name order
$PY $SCRIPT --check-config x          # print the parsed model / base URL (key masked); no calls
$PY $SCRIPT --crop-only statistics-1  # only render + crop the PDFs, to inspect chunks; no calls
```

Inputs and every other existing file are never modified. Outputs go only to `transcribed/`. To look at a result, render it: `quarto render "<name>.qmd" --to html`. Plots need the `ai-learning-gems` Jupyter kernel.

## Configuration

Settings are read with `python-dotenv` from `~/workplace/raw-notes/.env` (override with `TRANSCRIBE_NOTES_ENV` or `--env`). Never `cat` or read the `.env` directly; use `--check-config`.

| Variable | Meaning |
|---|---|
| `OMNIROUTE_MODEL_TO_USE` | model name, e.g. `muse-ember-max` (called as `openai/<name>` through litellm) |
| `OMNIROUTE_BASE_URL` | OpenAI-compatible base URL ending in `/v1` |
| `OMNIROUTE_API_KEY` | API key |

A variable set in the shell environment overrides the `.env` value. The Python environment is `slowburn` (litellm, slowburn, pymupdf, PyYAML). Diagrams need `typst`, taken from `PATH` or from the `ai-learning-gems` conda env.

## How it works

1. **Pages.**
   - **PDFs:** standard book/letter/A4 pages (`height / width <= 1.8`) are rendered intact as one 2048px-wide image so tables, figures, and formulas are never sliced. Tall tablet pages (`height / width > 1.8`) are rendered on the CPU with PyMuPDF at 2048px wide in 4096px strips and cut at blank whitespace gaps about every 1100px (with 70px overlap forced cuts if no gap exists).
   - **Photos** (`--images`): EXIF rotation is applied and pages are downscaled to 2400px on the long side.
2. **Transcribe**, up to 10 calls in parallel through `slowburn.create_llm(limits=dict(concurrency=10))` at temperature 0, with retries. `TRANSCRIBE_SYSTEM_PROMPT` asks for verbatim Markdown + LaTeX and for every visual as a fenced YAML spec (`table`, `diagram` or `plot`). Any inline math span with unbalanced `()` or single-line `\{\}` triggers a targeted `math-repair` vision call (`repair_unbalanced_math`) to restore missing delimiters verbatim.
3. **Perfect every visual** with a fixed multi-turn workflow (`scripts/visual_loop.py`, `--visual-rounds N`, default 3, `0` = skip). Every table, diagram and plot runs these steps in lock-step, so each step is one parallel batch of model calls:
   1. **Crop.** The visual's `bbox` (which every spec carries) is cut from the full-resolution page. This is the reference sketch.
   2. **Redraft** (model). The close-up sketch and the first-draft spec go in; a corrected spec comes out (`REDRAFT_SYSTEM` plus a per-kind checklist).
   3. **Render** (code). The spec is drawn with the same renderer as the final document: Typst for diagrams; for tables and plots, Quarto plus a headless-browser screenshot. For diagrams, overlapping text is also measured from the PDF word boxes.
   4. **Critique** (model). The sketch, the render, the spec and the measured defects go in (`CRITIQUE_SYSTEM`). Out comes `SCORE` 0-10, `VERDICT`, `ISSUES` and a revised spec. If the spec failed to render, the error is fed back instead and the model repairs it.
   5. **Repeat** steps 3-4 until the score is at least 9 (or an accept with no issues), the spec stops changing, or the rounds run out.

   Each visual keeps its best-scoring spec that was actually rendered and critiqued. All intermediate files are kept in `.work/<name>/visuals/vNN-<kind>/`: `sketch.jpg`, `draftN.yaml`, `roundN/render.png` + `critique.md`, `final.yaml`, plus a `summary.json` of the scores.
4. **Stitch.** The 3 blocks on each side of every cut go to the model, which repairs only what the cut broke: sentences, lists, tables split across two chunks, `$$` blocks, duplicated lines. A repair is accepted only if its characters match the input to at least 90%; otherwise the chunks are simply concatenated (logged as `repair rejected`).
5. **Convert to `.qmd`** (deterministic, `to_qmd`). Quarto reads *Pandoc* Markdown, which is not a strict superset of plain Markdown, so:
   - author labels like `(N\)`, `(iv\)` and `A\)` are escaped so `fancy_lists` doesn't renumber them;
   - `~ ^ @ <tag` are escaped outside math;
   - the author's line breaks become hard breaks;
   - the first `# Title` becomes the YAML `title`.

   The visual specs are rendered by `scripts/visuals.py`.
6. **Check.** The file is parsed with `quarto pandoc -t json`. Leftover auto-lists, sub/superscripts, citations, stray code blocks or raw HTML are reported as `LINT`, as is any visual spec that failed to render (it is kept in a collapsed callout, never dropped).

## Visuals

The model classifies every drawing as one of three kinds. They are deliberately separate, because each needs a different tool:

| Kind | What counts | Rendered as | Style source |
|---|---|---|---|
| **Table** | any grid of cells: confusion matrices, value grids, truth tables | raw HTML table (`.nv-table`) that Quarto turns into a native table, Markdown + math in cells, tinted cells, legend pills | `assets/nv-visuals.css` |
| **Diagram** | boxes / points joined by arrows, flow charts, trees, sets and containment; never numeric axes | Typst + Fletcher figure compiled to SVG, embedded as a numbered figure | `assets/nv-diagram.typ`, after `.cursor/skills/openai-architecture-diagram` |
| **Plot** | anything with axes: curves, ROC / PR, distributions, scatter | two hvplot + bokeh cells (the AI-Learning-Gems two-cell pattern), plus the original sketch in a collapsed callout | `scripts/visuals.py` → `render_plot` |

The spec formats (fields, shapes, edge kinds, tints) are documented once, in `TRANSCRIBE_SYSTEM_PROMPT` (section `VISUALS`) in `scripts/transcribe_notes.py`. The renderer in `scripts/visuals.py` accepts exactly those fields.

**One palette for all three kinds**, taken from the openai-architecture-diagram tints: `gray blue green red violet rose amber teal`. Each tint is a pale fill plus a darker line of the same hue, and one tint means one category inside a visual. Tables show a legend pill per tint; plots use the line colour for each curve; diagrams use the pair for cards and sets.

### Tables

- A white card with a thin ink outline, 10px radius and hairline inner rules. The header row and row headers share a light neutral ground, and cells are centred with tabular numbers.
- Tinted cells get the pale fill, and their text takes the tint's dark colour. This is one signal, so there is no extra border.
- Legend pills sit above the table, the same pill shape as the diagram kit. A caption becomes a numbered "Table N" float; `notes:` render under the table.
- Small grids (3x3 or smaller) drawn side by side stay side by side in a flex row, each with its own short caption (for example `th = 0.8`).

### Diagrams (OpenAI style)

Helpers in `assets/nv-diagram.typ` (`nv-node`, `nv-edge`, `nv-group`, `nv-group-tab`) carry over the paper-figure rules:

- **Nodes:** white or pale-tint cards, 0.8pt ink (or 0.6pt tint line) outline, 6pt radius. The bold 8pt title sits over a 7.5pt label.
  - Every card in a figure shares one width and a minimum height, so rows and columns line up.
  - Shapes: `card`, `pill`, `circle`, `folder` (data; the tab sits above the body so rows stay aligned), `page` (dog-eared document), `dashed` (unknown or external), `dot` (a set element), `text`.
  - Diamonds, hexagons and cylinders become cards, because they crowd text and hide arrow tips.
- **Edges:** right angles or straight lines only.
  - `flow` is the thick 2.4pt main sequence (`mark-scale` 40%). `link` / `two-way` / `dashed` / `plain` are thin 0.9pt.
  - Two separate arrows drawn in opposite directions (e.g. A→B and B→A) become two arcs, each carrying its own label.
  - Self-loops (`from == to`) render as smooth circular outward arcs (`nv-loop`) placed at the midpoint of the largest angular gap between incident edges.
  - Venn diagrams (2 or 3 overlapping or disjoint circles inside a universal box `U`, shaded or unshaded) use a `venn:` spec rendered directly to exact vector SVG via nested `<g clip-path>` masks.
- **Groups** (sets, regions, containment): `oval` is a set (solid tint line); `box` is a region (dashed grey). Groups nest; outer ones are drawn further back, and their insets grow with depth.
  - The label is a white tab sitting on the top border, wrapping at 52mm and growing upwards.
  - Sibling sets get different tints and are moved apart so they never overlap.
- **Canvas:** auto-sized, white, 14pt margin. The `.typ`, `.svg` and a 200ppi `.png` are written to `transcribed/figures/` for inspection.

### Plots

- **Cells:** cell 1 (`output: false`, `echo: false`) builds an `hv.Overlay`; cell 2 shows it with `bokeh.io.show(hv.render(...))`. Stray stdout is silenced, because Quarto would turn it into extra sub-figures.
- **Curves:** each takes its tint's line colour; dashed reference lines are grey.
- **Labels and ticks:** curves are labelled directly at their ends; there is no legend box. Only ticks the author wrote are set, and the axes stretch to include annotations drawn just outside them.
- **Caption:** always ends with "Redrawn from a hand sketch; values are approximate." The original sketch follows in a collapsed callout, so the reader can always check the redraw.

## Outputs

```
<input folder>/transcribed/
├── <name>.qmd                        ← final Quarto document
├── figures/
│   ├── nv-visuals.css                ← table styling (linked from the .qmd front matter)
│   ├── <slug>-diagram-N.{typ,svg,png}← diagram source, embedded SVG, QA PNG
│   └── <slug>-plot-N-sketch.jpg      ← original hand sketch of each plot
└── .work/<name>/
    ├── chunks/ or pages/             ← crops (PDF) or downscaled photos sent to the model
    ├── visuals/vNN-<kind>/           ← per-visual workflow: sketch.jpg, draftN.yaml, roundN/{render.png,critique.md}, final.yaml
    ├── visuals/summary.json          ← critique scores per round, per visual
    ├── chunks_md/                    ← per-chunk transcription with the FINAL visual specs
    ├── stitched.md                   ← stitched Markdown + specs, before .qmd conversion
    └── cache/<hash>.md               ← raw model responses (re-runs are free; failures are retried)
```

Re-running is idempotent: cached calls are not re-sent. Changing a prompt bumps `PROMPT_VERSION`, which invalidates the cache. Changing only the renderer (CSS, Typst kit, `visuals.py`) re-renders from the cache in seconds.

## Visual QA

`scripts/snapshot_html.py` serves a rendered page and screenshots it with Playwright (headless Chromium, using the `ai-learning-gems` env). It writes `full.png` plus one crop per visual, including its caption, legend and notes. It waits for bokeh, which draws into a shadow DOM.

```bash
quarto render "<name>.qmd" --to html
$(conda info --base)/envs/ai-learning-gems/bin/python scripts/snapshot_html.py "<name>.html" -o shots/
```

The visual workflow already compares every render with its sketch. Start with `visuals/summary.json`, then open the low-scoring visuals' `roundN/render.png` next to `sketch.jpg` and read `critique.md`. To fix one by hand, edit `final.yaml` into the spec in `chunks_md/` and re-render.

## Agent checklist

1. Run `--check-config` and confirm the model and base URL.
2. Run the transcription. Watch the log for `FAILED`, `forced cuts`, `repair rejected`, `LINT` and the per-visual `round N score` lines.
3. If anything failed, re-run the same command. Only the failed calls run again.
4. Render the `.qmd` with Quarto (in a scratch copy if you don't want `_files/` next to the notes) and snapshot it. Check every visual against the source: table cells, diagram nodes and edges, curve shapes.
5. Report the output path, the visual counts and the final scores from `summary.json` (flag any visual below 8), plus any `LINT` or rejected seams.
