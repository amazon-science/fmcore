#!/usr/bin/env python
"""Transcribe tall, unlined handwritten-note PDFs into one Quarto (.qmd) file with LaTeX math.

Pipeline: render (PyMuPDF, CPU) -> crop at whitespace gaps -> transcribe chunks
in parallel (slowburn + litellm, OpenAI-compatible endpoint) -> stitch -> convert to .qmd
(YAML front matter + Pandoc-safe escaping, checked by parsing with Quarto's Pandoc).
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import shutil

import numpy as np
import pymupdf
from dotenv import dotenv_values

sys.path.insert(0, str(Path(__file__).resolve().parent))
import visuals as V  # noqa: E402  (tables / diagrams / plots)
import visual_loop as VL  # noqa: E402  (render -> critique -> revise workflow)

SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_DIR = SCRIPT_DIR.parent  # AI-Learning-Gems/.agents/skills/transcribe/
ASSETS_DIR = SKILL_DIR / "assets"  # table CSS, diagram kit (typst), shared by every output


def _default_env_path() -> Path:
    explicit = os.environ.get("TRANSCRIBE_NOTES_ENV", "").strip()
    if explicit:
        return Path(explicit)
    cwd_env = Path.cwd() / ".env"
    if cwd_env.exists():
        return cwd_env
    # Repo root relative to .agents/skills/transcribe/
    return SKILL_DIR.parents[2] / ".env"


DEFAULT_ENV = _default_env_path()
PROMPT_VERSION = "v13"

# ---- Cropping parameters (pixels at RENDER_WIDTH; validated against manual screenshots) ----
RENDER_WIDTH = 2048  # every page is rendered at this width (CPU only, ~1s per tall page)
WHOLE_PAGE_MAX_ASPECT = 1.8  # standard book/letter/A4 pages stay intact as 1 image (never slice figures/tables)
TARGET_ASPECT = 0.54  # target chunk height / width  (~1100px), matches the manual screenshots
MIN_ASPECT = 0.32  # never cut a chunk shorter than this (~650px)
MAX_ASPECT = 0.70  # never let a chunk grow taller than this (~1430px)
INK_LEVEL = 200  # grayscale value below which a pixel counts as ink
BLANK_ROW_INK = 12  # a row with <= this many ink pixels is "blank" (tolerates thin vertical strokes,
#                     e.g. a bracket or margin line drawn beside a list, which would otherwise hide every gap)
MIN_GAP_PX = 6  # a run of blank rows at least this tall is a safe cut (between text lines)
FORCED_OVERLAP_PX = 70  # if no blank gap exists, chunks overlap by this much on each side
EDGE_PAD_PX = 24  # whitespace kept above the first / below the last ink row
STRIP_PX = 4096  # render tall pages in strips of this height to bound memory

# ---------------------------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------------------------
TRANSCRIBE_SYSTEM_PROMPT = r"""You are an expert transcriber of handwritten mathematics, statistics and machine-learning lecture notes.
You receive ONE image: either a horizontal slice of a long handwritten tablet note (no ruled lines), or a photo of one
notebook page (ignore the paper's ruled lines, margins, printed headers like "Date:", the desk, clips and shadows).
Transcribe EXACTLY what is written into Markdown with LaTeX math, and re-draw every visual as a structured spec.

FIDELITY
1. Transcribe verbatim: keep the author's wording, spelling, abbreviations, symbols, numbering and order.
   Do NOT summarize, paraphrase, correct, complete, reorder or explain. Never add content that is not visible.
   Never silently "fix" an apparent typo in the printed source (e.g., if it says $A \to B$, write $A \to B$, NOT $A \leftrightarrow B$).
   Always preserve spaces after punctuation (e.g. `n = ab. Let`, NOT `n = ab.Let`), all parentheses, and exact English words.
   Always transcribe lead-in sentences immediately before tables/figures (e.g. "Here is the table for ...:").
2. The slice may start or end mid-sentence, mid-list or mid-derivation. Transcribe the partial text as-is;
   do not invent the missing part and do not add "..." to mark the cut.
   If a line at the very top or bottom edge is cut so badly that it is unreadable, skip it.
3. If a word is genuinely illegible, give your best guess followed by [?]. Omit crossed-out text.

MATH
4. Inline math: $...$ (e.g. $a_1, \dots, a_N$, $\bar{x}$, $N$). EVERY opening `$` MUST have a matching closing `$` on the same item/line!
   Check balanced delimiters inside every formula: every `(`, `[`, `\{` MUST have its matching closing `)`, `]`, `\}` (especially nested ones like `)}`).
   Place closing quotation marks OUTSIDE math mode (e.g. `$x \in A$”`, NEVER `$x \in A''$`).
5. Display math (formulas written on their own line): put $$ on its own line before and after:
$$
\hat{\mu} = \frac{1}{n} \sum_{i=1}^{n} x_i
$$
   Multi-line derivations go in ONE block using \begin{aligned} ... \end{aligned} with & alignment and \\ line breaks.
6. Never use \( \) or \[ \]. Use standard LaTeX: \frac, \sum, \prod, \int, \bar{x}, \hat{\theta}, \mathbb{E}, \mathbb{P}, \Pr,
   \mathrm{Var}, \sigma^2, \mu, \in, \notin, \subseteq, \approx, \neq, \leq, \geq, \Rightarrow, \implies, \therefore, \sim, \overset{iid}{\sim}.
   Distinguish visually similar relation symbols exactly: e.g. `\precsim` (curved ≺ over ∼) vs `\preceq` (≺ over straight =), `\to` vs `\leftrightarrow`, `\neg`/`\lnot`, `\subseteq` vs `\subset`.
   Any single-letter variable or symbol in prose (e.g. N, n, X, x_i, theta) must be written as inline math.
   Small stacked superscript/subscript exercise icons (such as Proof Designer's tiny roman `P` stacked over `D` beside an exercise number) MUST be transcribed consistently as `$^{\mathrm{P}}_{\mathrm{D}}$` (never `B`, never `\mathbb{P}`, never `\^`, never omitted).

STRUCTURE
7. Use # / ## / ### headings ONLY for text that is visibly a title or heading (large, boxed, or underlined line standing alone).
   A numbered/lettered item such as "(3) Hypothesis testing" or "(iv) ..." is a list item, never a heading,
   even if it is underlined. A caption under a drawing (e.g. "Frequentist Inference process.") is plain text.
8. Underlined or highlighted words inside sentences -> *italics*. Boxed or double-underlined key statements -> **bold**.
9. Preserve the author's list markers and numbering exactly: (a), (b), 1., 2., (i), -, ->. Circled numbers like (1) stay as (1).
   Nested/indented items become nested Markdown lists. Keep the author's line breaks between separate statements.
   Never start a line with 4+ spaces unless it is a nested list item (that would render as a code block);
   an indented continuation of an item is written as a new paragraph or a nested list item instead.
10. Arrows in prose stay as Unicode (→, ⇒, ⟹, ↔); inside math use LaTeX (\to, \Rightarrow, \iff).
11. Horizontal separator lines drawn across the page -> ---.
12. Margin marks are NOT visuals: brackets, braces, arrows or lines that just connect/group items, stars, ticks, and
    circled letters or numbers next to items. Render a circled label inline at the start of its item, e.g.
    "(N) (a) Nominal measure ...". Ignore purely connecting strokes and hatching; never splice a margin word into the
    middle of a sentence; if a side note carries meaning, add it after the item it annotates as: (margin note: ...).

VISUALS: classify every real visual as exactly one of TABLE, DIAGRAM or PLOT and write it as a fenced YAML spec block
(```table / ```diagram / ```plot ... ```) on its own lines, where it appears. Inside specs, text values are short
Markdown strings and may contain $...$ math; ALWAYS use single-quoted YAML strings (e.g. '$\neg P$', '$\bigcup \mathcal{F}$')
for any value containing LaTeX backslashes so YAML preserves backslashes literally (never double-quote unescaped `\neg`, `\notin`, `\bigcup`).
EVERY spec starts with `bbox: [left, top, right, bottom]`: where the drawing (with its labels) is in THIS image, as
fractions of the image width/height. It is used to crop the drawing for a close-up second look.
Tints: gray blue green red violet rose amber teal. One tint = one category within a visual; give a
legend entry for each tint used; leave neutral cells untinted. If the author coloured/hatched cells, mirror it.
Captions: include the exact caption/label printed above or below the visual (e.g. 'Figure 2', '$A \cup B$ — Figure 3'); otherwise omit `caption`.

V1. TABLE = a grid of cells (incl. confusion matrices, truth tables, value grids). Write the visible text of every cell.
    NEVER drop any leading column (e.g. input column `P`) or any row — verify exact row and column counts match the image (e.g. an 8x8 grid has 8 rows).
```table
bbox: [0.10, 0.40, 0.85, 0.62]
caption: "Confusion matrix"            # optional, only if written or obvious
header:                                 # optional rows of column headers
  - ["Actual \\ Predicted", "True ($M$)", "False ($M'$)"]
rows:                                   # first cell of each row is a row header
  - ["True ($A$)", {text: "**TP**\\n(true positives)", tint: green}, {text: "**FN**", tint: red}]
  - ["False ($A'$)", {text: "**FP**", tint: red}, {text: "**TN**", tint: green}]
legend: {green: "correct prediction", red: "error"}
```
   A cell may be {text, tint, colspan, rowspan, strong}. Use "\\n" for a line break inside a cell.
   Several small tables drawn side by side -> one ```table block each, in left-to-right order, each with its own
   caption if the author labelled it (e.g. caption: "$th = 0.8$").
   Annotations written beside a table (row/column totals with braces, formulas next to a row, a note under it) belong
   to the table: add them as an extra last column (header "") or an extra last row, or in `notes:` (a list of short
   Markdown strings shown under the table). Arrows and hatching drawn inside cells: describe them in the cell text only
   if they carry meaning (e.g. "TP → FN as threshold ↑"), and mirror coloured hatching with the matching tint.

V2. DIAGRAM = boxes/nodes joined by arrows or lines: flow charts, pipelines, trees, concept maps, system or process
sketches, Venn-like groupings drawn as boxes. NOT for anything with numeric axes (that is a PLOT).
```diagram
bbox: [0.05, 0.10, 0.95, 0.70]
caption: "Frequentist inference"
nodes:                                  # pos: [column, row] on an integer grid, row 0 at the top
  - {id: pop, pos: [0, 0], title: "Population", label: "size $N$", tint: amber}
  - {id: sample, pos: [0, 1], title: "Sample", label: "$X_1, \\dots, X_n$", shape: folder, tint: blue}
  - {id: est, pos: [1, 1], title: "Estimator", label: "$\\hat{\\theta} = h(X_1, \\dots, X_n)$", tint: violet}
edges:
  - {from: pop, to: sample, kind: flow, label: "sampling"}
  - {from: sample, to: est, kind: flow}
  - {from: pop, to: est, kind: dashed, route: "-|", label: "parameter"}
```
   Node shape: card (default; concept/step), pill (short value), circle (single symbol/state), folder (data/collection),
   page (document/result), dashed (unknown, hypothetical or external), text (bare annotation), dot (an element/point of a
   set, e.g. θ₁ or P inside an oval). Optional step: "1".
   Sets, regions and containment (Venn-like ovals, "space of ..." boxes, a point inside a set) are `groups`:
   groups:
     - {id: params, label: "$\\Theta$", members: [t1, t2], shape: oval, tint: amber}     # oval = a set
     - {id: space, label: "All models", members: [params], shape: box}                  # box = a region; may contain groups
   Members are node ids or other group ids. Never draw containment as edges labelled "contains".
   Optional `size: [columns, rows]` = the minimum extent of the region in grid cells, to keep its drawn proportions
   (e.g. a wide rectangle around one point: size: [4, 1.5]). Edges may start or end at a group id.
   A note written OUTSIDE a shape with a leader line to it: a `text` node at that spot + a `plain` edge to the shape.
   Two separate arrows drawn in opposite directions (e.g. top arrow "Probability" A→B, bottom arrow "Statistics" B→A)
   are two edges, each with its own label; use two-way only for one line with heads at both ends.
   Edge kind: flow (main sequence, thick), link (secondary), two-way, dashed (implies / maps to), plain (no arrowhead).
   For a directed graph **self-loop** (an arrow from a vertex back to itself), emit `{from: x, to: x, kind: link}` (optional `angle:` in degrees: 0=right, 90=up, 180=left, -90=down).
   For **Venn diagrams** (2 or 3 overlapping or disjoint circles inside a universal box U, shaded or unshaded), use `venn:` instead of `nodes`/`groups`:
```diagram
bbox: [0.20, 0.10, 0.80, 0.45]
caption: 'Figure 2'
venn:
  universe: 'U'
  sets: ['A', 'B']                  # 2 or 3 set labels
  disjoint: false                   # true for non-overlapping circles
  shade: 'A & B'                    # boolean expr using & (and), | (or), \ (diff), ^ (symdiff), ~ (not), parens; omit if unshaded
  label: '$A \cap B$'               # optional formula printed under the box
```
   route: "-|" or "|-" for an L-shaped connection when nodes are not in the same row/column.
   Edge labels: 1-3 words, lowercase. Lay nodes out to mirror the drawing; avoid edges that cross.
   Nodes carry MEANING, not drawing descriptions: a stick figure, cloud or thought bubble is NOT a node titled "person"
   or "thought bubble". Use the text written in/next to it; if a doodle has no text, describe its role in 1-3 words
   (e.g. "statistician" for a person icon), or leave it out. Never use a title like "distribution curve", "icon".
   Use tints by category (e.g. population/data = amber, sample = blue, estimators = violet, metrics = teal).

V3. PLOT = anything with axes: curves, ROC/PR curves, distributions, scatter, bar-like sketches, number lines.
```plot
bbox: [0.05, 0.55, 0.60, 0.92]
title: "ROC curve"
xlabel: "FPR (lower = better)"
ylabel: "TPR (higher = better)"
xlim: [0, 1]
ylim: [0, 1]
xticks: [0, 0.35, 0.5, 0.6, 1]          # ONLY tick values the author wrote; omit the key if none were written
series:
  - {name: "A", kind: line, markers: true, tint: blue, points: [[0, 0], [0.15, 0.5], [0.35, 0.8], [1, 1]]}
  - {name: "random", kind: dashed, tint: gray, expr: "x"}
annotations:
  - {x: 0, y: 1, text: "perfect", marker: true}       # marker: a dot the author drew at that point
  - {x: 0.3, y: 0.4, text: "ROC-AUC"}                  # plain text label, no dot
caption: "ROC curves"
```
   Series kind: line (default; straight segments between points, as drawn), step (ONLY if the author drew a staircase of
   horizontal + vertical segments), scatter, dashed, area. markers: true if the author drew dots on the curve.
   Points: trace the curve carefully as a dense polyline in drawing order: one point at EVERY corner, peak, dip and
   direction change (typically 8-20 points), including vertical rises (two points with the same x) and horizontal runs
   (same y). Curves may go down, cross each other or be non-monotonic: copy that, do not smooth or "fix" it. Estimate each
   point against the axes' 0 and 1 (or written ticks); start and end exactly where the drawn line starts and ends.
   Or an expr in x (e.g. "np.exp(-x)") for a clean mathematical curve. Write math names as LaTeX ($\hat{P}_1$), never "hat".
   Numbers written along an axis are TICKS (xticks / yticks), never annotations. Curve names written ON the curve go in
   `name`. Annotations are other labels written inside the plot; marker: true only if a dot is drawn there.
   Extra lines the author drew as part of the chart (a dashed reference line, a "perfect" corner path) are series too;
   braces/arrows that only point at something are annotations. Do not invent a legend: a series name is only text the
   author wrote next to that curve.
   Do not add a series, tick or point the author did not draw; the renderer adds nothing on its own.
13. Date/time stamps (e.g. "Saturday, 2 September 2023 19:59") are transcribed as a plain line.

OUTPUT
14. Output ONLY the transcription. No preamble, no closing remarks, no notes about typos. The ONLY ``` fences allowed
    are the ```table / ```diagram / ```plot spec blocks."""

TRANSCRIBE_USER_PROMPT = (
    'This image is slice {index} of {total} of the handwritten note "{title}" '
    "(slices are in top-to-bottom order). {position} "
    "Transcribe this slice following the rules exactly."
)
POSITION_FIRST = (
    "This is the FIRST slice: if the note's title is written at the top, render it as a level-1 heading (# ...); "
    "use ## or ### for any other headings."
)
POSITION_OTHER = "This is NOT the first slice: never use a level-1 heading (#); use ## or ### for headings."

STITCH_SYSTEM_PROMPT = r"""You repair the seam between two consecutive slices of a Markdown+LaTeX transcription of handwritten notes.
The handwritten page was cut horizontally into image slices, each slice was transcribed separately, and now the
END of slice A must be joined to the START of slice B.

You receive <A_TAIL> (end of slice A) and <B_HEAD> (start of slice B). Output the joined text, and change ONLY what
the cut broke:
- A sentence or list item split across the cut -> join it into one sentence/item (no blank line in the middle).
- A list continued across the cut -> keep it one list; keep the author's numbering/markers.
- A table continued across the cut: if B_HEAD starts with text (or a ```table block) that is clearly more rows of a
  ```table block in A_TAIL, merge them into that block's rows (same YAML format), keeping every word unchanged.
- ```table / ```diagram / ```plot blocks are YAML specs: keep them as fenced blocks, never convert them to prose.
- A LaTeX display block split across the cut -> merge into one well-formed $$ ... $$ block.
- A line duplicated on both sides of the cut (overlap) -> keep it once.
- A heading in B_HEAD that merely repeats the context of A_TAIL is NOT a duplicate; keep it.
Never rephrase, summarize, correct, reorder, add or drop any other content. Keep every other character as-is,
including LaTeX. If nothing is broken, output A_TAIL, a blank line, then B_HEAD unchanged.
Output ONLY the joined text: no tags, no code fences, no commentary."""


# ---------------------------------------------------------------------------------------------
# Config (.env via python-dotenv; the file is never printed)
# ---------------------------------------------------------------------------------------------
ENV_REQUIRED_KEYS = (
    "TRANSCRIBE_MODEL",
    "TRANSCRIBE_BASE_URL",
    "TRANSCRIBE_API_KEY",
)
ENV_VERIFICATION_KEY = "TRANSCRIBE_VERIFICATION_MODEL"
ENV_FIXING_KEY = "TRANSCRIBE_FIXING_MODEL"
ENV_ALL_KEYS = (*ENV_REQUIRED_KEYS, ENV_VERIFICATION_KEY, ENV_FIXING_KEY, "MISTRAL_API_KEY")


@dataclass
class ModelConfig:
    model: str
    base_url: str
    api_key: str
    verification_model: str = ""
    fixing_model: str = ""
    mistral_api_key: str = ""

    @property
    def litellm_model(self) -> str:
        return self.model if self.model.startswith("openai/") else f"openai/{self.model}"


def _read_env_keys(env_path: Path) -> Dict[str, str]:
    """Read ONLY the transcribe-related keys from .env (never prints or returns other keys)."""
    file_vals = dotenv_values(env_path) if env_path.exists() else {}
    return {
        key: (os.environ.get(key) or file_vals.get(key) or "").strip()
        for key in ENV_ALL_KEYS
    }


def _print_env_status(values: Dict[str, str]) -> None:
    print(f"TRANSCRIBE_MODEL={values['TRANSCRIBE_MODEL'] or 'MISSING'}", flush=True)
    print(f"TRANSCRIBE_BASE_URL={values['TRANSCRIBE_BASE_URL'] or 'MISSING'}", flush=True)
    key = values["TRANSCRIBE_API_KEY"]
    print(
        f"TRANSCRIBE_API_KEY={'<set, ' + str(len(key)) + ' chars>' if key else 'MISSING'}",
        flush=True,
    )
    ocr_key = values.get("MISTRAL_API_KEY", "")
    print(f"MISTRAL_API_KEY={'<set, ' + str(len(ocr_key)) + ' chars>' if ocr_key else 'MISSING'}", flush=True)
    print(
        f"TRANSCRIBE_VERIFICATION_MODEL={values[ENV_VERIFICATION_KEY] or 'MISSING'}",
        flush=True,
    )
    print(
        f"TRANSCRIBE_FIXING_MODEL={values[ENV_FIXING_KEY] or 'MISSING'}",
        flush=True,
    )


def load_model_config(env_path: Path = DEFAULT_ENV, *, require_subagents: bool = False) -> ModelConfig:
    env_exists = env_path.exists()
    values = _read_env_keys(env_path)
    native_ocr = values["TRANSCRIBE_MODEL"] == "mistral-ocr"
    required = ("TRANSCRIBE_MODEL", "MISTRAL_API_KEY") if native_ocr else ENV_REQUIRED_KEYS
    if require_subagents:
        required = (*required, ENV_VERIFICATION_KEY, ENV_FIXING_KEY)
    missing = [k for k in required if not values[k]]
    if not env_exists and missing:
        _print_env_status(values)
        sys.exit(
            f"ERROR: env file not found ({env_path}) and missing {missing}. "
            "Do NOT read .env directly; ask the user to set TRANSCRIBE_MODEL, "
            "TRANSCRIBE_BASE_URL, TRANSCRIBE_API_KEY, TRANSCRIBE_VERIFICATION_MODEL, "
            "and TRANSCRIBE_FIXING_MODEL in .env (and confirm which models to use for "
            "the verification and fixing subagents)."
        )
    if missing:
        _print_env_status(values)
        sys.exit(
            f"ERROR: missing {missing} in {env_path} (or shell env). "
            "Do NOT read .env directly; ask the user to set the missing key(s) "
            "and confirm which models to use for the verification and fixing subagents."
        )
    base_url = values["TRANSCRIBE_BASE_URL"].rstrip("/")
    if base_url.endswith("/chat/completions"):
        base_url = base_url[: -len("/chat/completions")]
    if not native_ocr and not re.match(r"^https?://", base_url):
        sys.exit(f"ERROR: TRANSCRIBE_BASE_URL must start with http(s)://, got {base_url!r}")
    return ModelConfig(
        values["TRANSCRIBE_MODEL"],
        base_url,
        values["TRANSCRIBE_API_KEY"],
        values[ENV_VERIFICATION_KEY],
        values[ENV_FIXING_KEY],
        values["MISTRAL_API_KEY"],
    )


# ---------------------------------------------------------------------------------------------
# Cropping
# ---------------------------------------------------------------------------------------------
@dataclass
class Chunk:
    page: int  # 0-based page index
    y0: int  # top, in pixels at RENDER_WIDTH
    y1: int  # bottom (exclusive)
    forced: bool  # True if no whitespace gap was found and the cut goes through ink (overlap added)
    path: str = ""


def _render_gray(page: "pymupdf.Page", zoom: float, y0: int, y1: int) -> np.ndarray:
    """Render rows [y0, y1) of a page (pixel coords at `zoom`) as a grayscale array."""
    clip = pymupdf.Rect(page.rect.x0, page.rect.y0 + y0 / zoom, page.rect.x1, page.rect.y0 + y1 / zoom)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip, colorspace=pymupdf.csGRAY, alpha=False)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)[:, : pix.width]


def ink_profile(page: "pymupdf.Page", zoom: float) -> np.ndarray:
    """Number of ink pixels in every pixel row; rendered in strips so memory stays bounded."""
    height = int(round(page.rect.height * zoom))
    rows: List[np.ndarray] = []
    for top in range(0, height, STRIP_PX):
        strip = _render_gray(page, zoom, top, min(top + STRIP_PX, height))
        rows.append((strip < INK_LEVEL).sum(axis=1))
    return np.concatenate(rows)[:height] if rows else np.zeros(0, dtype=int)


def blank_gaps(profile: np.ndarray) -> List[Tuple[int, int]]:
    """Runs of blank rows (start, end) that are at least MIN_GAP_PX tall."""
    blank = np.concatenate([[False], profile <= BLANK_ROW_INK, [False]])
    edges = np.flatnonzero(np.diff(blank.astype(np.int8)))
    runs = list(zip(edges[0::2], edges[1::2]))
    return [(int(s), int(e)) for s, e in runs if e - s >= MIN_GAP_PX]


def plan_cuts(profile: np.ndarray, width: int) -> List[Tuple[int, int, bool]]:
    """Split one page's rows into chunks [(y0, y1, forced)].

    Cuts are placed in the middle of whitespace gaps between handwritten lines, so no
    stroke is ever sliced. Among the candidate gaps in [min_h, max_h], we prefer taller
    gaps (paragraph breaks) near the ideal height; the ideal height is re-balanced so
    that the last chunk is not a tiny sliver.
    """
    ink_rows = np.flatnonzero(profile > 2)
    if len(ink_rows) == 0:
        return []
    top = max(0, int(ink_rows[0]) - EDGE_PAD_PX)
    bottom = min(len(profile), int(ink_rows[-1]) + 1 + EDGE_PAD_PX)
    target_h, min_h, max_h = (int(a * width) for a in (TARGET_ASPECT, MIN_ASPECT, MAX_ASPECT))
    gaps = blank_gaps(profile)
    chunks: List[Tuple[int, int, bool]] = []
    start = top
    while bottom - start > max_h:
        remaining = bottom - start
        ideal = remaining / int(np.ceil(remaining / target_h))
        best: Optional[Tuple[float, int]] = None
        for g0, g1 in gaps:
            # cut at the emptiest row of the gap (ties -> closest to the gap centre)
            seg = profile[g0:g1]
            cands = np.flatnonzero(seg == seg.min()) + g0
            mid = int(cands[np.argmin(np.abs(cands - (g0 + g1) / 2))])
            h = mid - start
            if not (min_h <= h <= max_h) or bottom - mid < min_h // 2:
                continue
            score = np.log(g1 - g0) - 2.5 * abs(h - ideal) / target_h
            if best is None or score > best[0]:
                best = (score, mid)
        if best is not None:
            chunks.append((start, best[1], False))
            start = best[1]
        else:  # dense writing with no gap: cut through ink, overlapping both sides
            cut = start + int(ideal)
            chunks.append((start, min(bottom, cut + FORCED_OVERLAP_PX), True))
            start = cut - FORCED_OVERLAP_PX
    chunks.append((start, bottom, False))
    return chunks


def _parse_page_range(spec: Optional[str]) -> Optional[Tuple[int, int]]:
    """Parse 1-indexed inclusive page range 'START-END' (or single page 'N')."""
    if not spec:
        return None
    s = spec.strip()
    m = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", s)
    if not m:
        raise ValueError(f"Invalid --pages value {spec!r}; expected 'START-END' (e.g. '1-30') or 'N'")
    start = int(m.group(1))
    end = int(m.group(2)) if m.group(2) else start
    if start < 1 or end < start:
        raise ValueError(f"Invalid --pages range {start}-{end}; must be 1-indexed with START <= END")
    return start, end


def crop_pdf(
    pdf_path: Path,
    chunk_dir: Path,
    page_range: Optional[Tuple[int, int]] = None,
) -> List[Chunk]:
    """Render pages at RENDER_WIDTH px wide; keep standard book pages whole, slice tall pages.

    When `page_range=(start, end)` is given (1-indexed inclusive), only those pages are
    rendered while preserving each chunk's true 0-based `page` index in the source PDF.
    """
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunks: List[Chunk] = []
    with pymupdf.open(pdf_path) as doc:
        for page_index, page in enumerate(doc):
            if page_range is not None and not (page_range[0] <= page_index + 1 <= page_range[1]):
                continue
            zoom = RENDER_WIDTH / page.rect.width
            aspect = page.rect.height / page.rect.width
            if aspect <= WHOLE_PAGE_MAX_ASPECT:
                # Standard book / letter / A4 page: keep intact so tables/diagrams/formulas never get sliced
                pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
                # Skip completely blank pages (all pixels >= INK_LEVEL)
                gray = np.frombuffer(
                    page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csGRAY, alpha=False).samples,
                    dtype=np.uint8,
                )
                if not np.any(gray < INK_LEVEL):
                    continue
                out = chunk_dir / f"chunk_{len(chunks) + 1:03d}.png"
                pix.save(out)
                chunks.append(Chunk(page=page_index, y0=0, y1=pix.height, forced=False, path=str(out)))
                continue
            profile = ink_profile(page, zoom)
            for y0, y1, forced in plan_cuts(profile, RENDER_WIDTH):
                chunk = Chunk(page=page_index, y0=y0, y1=y1, forced=forced)
                clip = pymupdf.Rect(
                    page.rect.x0, page.rect.y0 + y0 / zoom, page.rect.x1, page.rect.y0 + y1 / zoom
                )
                pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip, alpha=False)
                out = chunk_dir / f"chunk_{len(chunks) + 1:03d}.png"
                pix.save(out)
                chunk.path = str(out)
                chunks.append(chunk)
    return chunks


# ---------------------------------------------------------------------------------------------
# Output cleaning (deterministic, applied to every model response)
# ---------------------------------------------------------------------------------------------
_PREAMBLE = re.compile(r"^(here(?:'s| is)|below is|sure|certainly)[^\n]*:\s*\n", re.IGNORECASE)


_SPEC_FENCE = re.compile(r"^```(?:table|diagram|plot)[ \t]*\n.*?\n```[ \t]*$", re.DOTALL | re.MULTILINE)


def clean_markdown(text: str) -> str:
    text = (text or "").replace("\r\n", "\n").strip()
    text = _PREAMBLE.sub("", text, count=1).strip()
    fence = re.fullmatch(r"```(?:markdown|md)?\n(.*?)\n?```", text, flags=re.DOTALL)
    if fence:  # whole response wrapped in one generic fence (never a spec block)
        text = fence.group(1).strip()
    # visual spec blocks are YAML: protect them from the math normalisation below
    specs: List[str] = []

    def stash(m):
        specs.append(m.group(0))
        return f"\n\nNVSPEC{len(specs) - 1}\n\n"

    text = _SPEC_FENCE.sub(stash, text)
    # \[ ... \] -> $$ block, \( ... \) -> $...$
    text = re.sub(r"\\\[(.+?)\\\]", lambda m: f"\n$$\n{m.group(1).strip()}\n$$\n", text, flags=re.DOTALL)
    text = re.sub(r"\\\((.+?)\\\)", lambda m: f"${m.group(1).strip()}$", text, flags=re.DOTALL)
    # every $$ delimiter on its own line: $$x$$ -> $$\nx\n$$
    text = re.sub(r"\$\$(.+?)\$\$", lambda m: f"\n$$\n{m.group(1).strip()}\n$$\n", text, flags=re.DOTALL)
    text = re.sub(r"NVSPEC(\d+)", lambda m: specs[int(m.group(1))], text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------------------------
# LLM calls (slowburn: asyncio worker, max N in flight, retries; litellm OpenAI-compatible route)
# ---------------------------------------------------------------------------------------------
def make_llm(cfg: ModelConfig, max_parallel: int, timeout: float):
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Field 'worker_cls' has an incomplete definition")
        from slowburn import create_llm

    return create_llm(
        model=cfg.litellm_model,
        api_key=cfg.api_key,
        api_base=cfg.base_url,
        limits=dict(concurrency=max_parallel),
        temperature=0.0,
        max_tokens=32000,  # reasoning models spend tokens before answering; leave headroom
        timeout=timeout,
        num_retries=4,
        on_pricing_unavailable="ignore",  # custom model names are not in litellm's price table
    )


def _cache_key(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode() if isinstance(p, str) else p)
        h.update(b"\x00")
    return h.hexdigest()[:16]


def run_parallel(llm, jobs: List[dict], cache_dir: Path, label: str) -> List[Optional[str]]:
    """Run jobs [{key, prompt, system, images}] concurrently; cache raw responses on disk."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    results: List[Optional[str]] = [None] * len(jobs)
    futures = {}
    for i, job in enumerate(jobs):
        cached = cache_dir / f"{job['key']}.md"
        if cached.exists() and cached.stat().st_size > 0:
            results[i] = cached.read_text()
            continue
        futures[i] = llm.call_llm(
            prompt=job["prompt"],
            system_prompt=job["system"],
            images=job.get("images"),
            image_detail="high",
        )
    t0 = time.time()
    print(f"[{label}] {len(jobs)} calls ({len(jobs) - len(futures)} cached, {len(futures)} to run)", flush=True)
    for done, (i, fut) in enumerate(futures.items(), 1):
        try:
            text = fut.result()
            (cache_dir / f"{jobs[i]['key']}.md").write_text(text or "")
            results[i] = text
        except Exception as e:  # keep going; caller decides what a failure means
            diagnostic = cache_dir / f"{jobs[i]['key']}.error.txt"
            diagnostic.write_text(f"{type(e).__name__}: {e}\n")
            print(f"[{label}] call {i + 1} FAILED: {type(e).__name__}; details: {diagnostic}", flush=True)
        print(f"[{label}] {done}/{len(futures)} finished ({time.time() - t0:.0f}s)", flush=True)
    return results


# ---------------------------------------------------------------------------------------------
# Stitching
# ---------------------------------------------------------------------------------------------
def split_blocks(text: str) -> List[str]:
    """Split Markdown into blank-line separated blocks, never inside a $$ ... $$ or ``` ... ``` block."""
    blocks, cur, in_math, in_fence = [], [], False, False
    for line in text.split("\n"):
        if line.strip() == "$$" and not in_fence:
            in_math = not in_math
        if line.lstrip().startswith("```") and not in_math:
            in_fence = not in_fence
        if not line.strip() and not in_math and not in_fence:
            if cur:
                blocks.append("\n".join(cur))
                cur = []
            continue
        cur.append(line)
    if cur:
        blocks.append("\n".join(cur))
    return blocks


def _squash(s: str) -> str:
    return re.sub(r"\s+", "", s)


def seam_is_faithful(a_tail: str, b_head: str, joined: str) -> bool:
    """Accept an LLM seam repair only if it kept (almost) exactly the same characters."""
    ref, out = _squash(a_tail + b_head), _squash(joined)
    if not out or len(out) < 0.85 * len(ref) or len(out) > 1.05 * len(ref):
        return False
    # display-math delimiters are whole "$$" lines (counting "$$" in squashed text would
    # misfire on adjacent inline math such as "$a$ $b$")
    if sum(1 for line in joined.split("\n") if line.strip() == "$$") % 2:
        return False
    return difflib.SequenceMatcher(None, ref, out, autojunk=False).ratio() >= 0.9


def seam_windows(chunk_blocks: List[List[str]], k: int = 3) -> Tuple[List[int], List[int]]:
    """How many leading (head) / trailing (tail) blocks of each chunk take part in a seam repair."""
    heads, tails = [], []
    for j, blocks in enumerate(chunk_blocks):
        n = len(blocks)
        head = min(k, n) if j > 0 else 0
        tail = min(k, n - head) if j < len(chunk_blocks) - 1 else 0
        heads.append(head)
        tails.append(tail)
    return heads, tails


def stitch(llm, texts: List[str], cache_dir: Path, label: str, use_llm: bool = True) -> str:
    """Join chunk transcriptions; each seam (tail of chunk j + head of chunk j+1) is repaired by the LLM."""
    chunk_blocks = [split_blocks(t) for t in texts]
    heads, tails = seam_windows(chunk_blocks)
    seams_in: List[Tuple[str, str]] = []
    for j in range(len(texts) - 1):
        a = chunk_blocks[j][len(chunk_blocks[j]) - tails[j]:] if tails[j] else []
        b = chunk_blocks[j + 1][: heads[j + 1]]
        seams_in.append(("\n\n".join(a), "\n\n".join(b)))
    seams_out = [f"{a}\n\n{b}".strip() for a, b in seams_in]
    if use_llm and seams_in:
        jobs = [
            dict(
                key=_cache_key("seam", PROMPT_VERSION, STITCH_SYSTEM_PROMPT, a, b),
                system=STITCH_SYSTEM_PROMPT,
                prompt=f"<A_TAIL>\n{a}\n</A_TAIL>\n\n<B_HEAD>\n{b}\n</B_HEAD>",
            )
            for a, b in seams_in
        ]
        for j, raw in enumerate(run_parallel(llm, jobs, cache_dir, f"{label} seams")):
            joined = clean_markdown(raw or "")
            a, b = seams_in[j]
            if raw and seam_is_faithful(a, b, joined):
                seams_out[j] = joined
            else:
                print(f"[{label}] seam {j + 1}: repair rejected/failed, using plain concatenation", flush=True)
    parts: List[str] = []
    for j, blocks in enumerate(chunk_blocks):
        middle = blocks[heads[j]: len(blocks) - tails[j]]
        if middle:
            parts.append("\n\n".join(middle))
        if j < len(seams_out) and seams_out[j]:
            parts.append(seams_out[j])
    return clean_markdown("\n\n".join(parts))


def lint_markdown(text: str) -> List[str]:
    """Cheap structural checks on the final document; returns human-readable warnings."""
    warnings = []
    if sum(1 for line in text.split("\n") if line.strip() == "$$") % 2:
        warnings.append("odd number of $$ delimiter lines (unclosed display block)")
    for block_number, block in enumerate(split_blocks(text), 1):
        if block.lstrip().startswith(("$$", "```")):
            continue
        if len(re.findall(r"(?<!\\)\$", block)) % 2:
            warnings.append(f"odd number of inline $ in block {block_number}")
    if "```" in _SPEC_FENCE.sub("", text):
        warnings.append("non-visual code fence found in output")
    return warnings


# ---------------------------------------------------------------------------------------------
# Quarto (.qmd) conversion. Quarto reads Pandoc Markdown, which is NOT a strict superset of plain
# Markdown: fancy_lists turns "(N) (a) ..." into nested <ol start=14 type=A>, "~x~"/"^x^" become
# sub/superscripts, "@word" a citation, "<word>" raw HTML, single newlines merge lines, and lists
# need a blank line before them. These deterministic rewrites keep the text exactly as transcribed.
# ---------------------------------------------------------------------------------------------
# Match LaTeX math starting with \, ^, _, or { even if immediately followed by a digit (e.g. $^{\mathrm{P}}_{\mathrm{D}}$4.);
# otherwise keep the trailing (?!\d) guard so currency like "$5 ... $10" is not treated as math.
_INLINE_MATH = re.compile(
    r"(?<![\\$])\$(?=[\\^_{])(?:\\.|[^$\\])*?(?<=[^\s\\])\$"
    r"|(?<![\\$])\$(?=[^\s$])(?:\\.|[^$\\])*?(?<=[^\s\\])\$(?!\d)"
)
_BULLET = re.compile(r"^\s*[-*+]\s+")
_DECIMAL_ITEM = re.compile(r"^\s*\d{1,3}\.\s+")
# markers Pandoc would turn into lists that do not keep the author's label: (a) (iv) (1) a) iv) A. 1)
_FANCY_MARKER = re.compile(
    r"^(?P<lead>\s*(?:[-*+]\s+)?)(?P<open>\(?)(?P<label>[A-Za-z]|[ivxlcdmIVXLCDM]{1,6}|\d{1,3})"
    r"(?P<close>[.)])(?=\s)"
)
_PROTECTED = re.compile(r"`[^`\n]+`|" + _INLINE_MATH.pattern)
_HEADING = re.compile(r"^#{1,6}\s")
_HRULE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


def _escape_text(text: str) -> str:
    """Escape Pandoc-Markdown specials in plain text (never called on math or code)."""
    text = re.sub(r"(?<!\\)([~^@])", r"\\\1", text)  # sub/superscript, citations
    return re.sub(r"(?<!\\)<(?=[A-Za-z/!?])", r"\\<", text)  # raw HTML tags


def _escape_line(line: str) -> str:
    m = _FANCY_MARKER.match(line)
    if m and not (m["open"] == "" and m["close"] == "." and m["label"].isdigit()):  # keep "1." lists
        cut = m.end("label")
        line = line[:cut] + "\\" + line[cut:]
    line = re.sub(r"^(\s*)([:|])(?=\s)", r"\1\\\2", line)  # definition list / line block markers
    out, pos = [], 0
    for p in _PROTECTED.finditer(line):
        out += [_escape_text(line[pos:p.start()]), p.group(0)]
        pos = p.end()
    out.append(_escape_text(line[pos:]))
    return "".join(out)


def _escape_table_row(line: str) -> str:
    if _TABLE_SEP.match(line):
        return line
    out, pos = [], 0
    for p in _PROTECTED.finditer(line):
        out += [_escape_text(line[pos:p.start()]), p.group(0)]
        pos = p.end()
    out.append(_escape_text(line[pos:]))
    return "".join(out)


def _is_list_line(line: str) -> bool:
    return bool(_BULLET.match(line) or _DECIMAL_ITEM.match(line))


def _convert_text_lines(lines: List[str]) -> List[str]:
    """One run of prose/list lines -> Pandoc-safe blocks, keeping the author's line breaks."""
    blocks: List[List[str]] = []
    for raw in lines:
        line = raw.rstrip()
        starts_new = (
            not blocks
            or _HEADING.match(line) or _HRULE.match(line) or line.startswith(">")
            or (_is_list_line(line) and not _is_list_line(blocks[-1][-1]))
            or _HEADING.match(blocks[-1][-1]) or _HRULE.match(blocks[-1][-1])
            or (blocks[-1][-1].startswith(">") and not line.startswith(">"))
        )
        if starts_new:
            blocks.append([])
        blocks[-1].append(line if _HRULE.match(line) else _escape_line(line))
    out = []
    for block in blocks:
        for i in range(len(block) - 1):  # hard break unless the next line is its own list item
            open_math = _PROTECTED.sub("", block[i]).replace("\\$", "").count("$") % 2
            if not _is_list_line(block[i + 1]) and not block[i].endswith("\\") and not open_math:
                block[i] += "\\"
        out.append("\n".join(block))
    return out


def _escape_inline(text: str) -> str:
    """Escape a one-line Markdown string (table cell, caption) for Pandoc, keeping math and **bold**."""
    out, pos = [], 0
    for p in _PROTECTED.finditer(text):
        seg = text[pos:p.start()]
        # spec "\n" (literal backslash-n) = line break ONLY outside math and not before an ASCII letter
        seg = re.sub(r"\\n(?![A-Za-z])", "\n", seg)
        # outside math a lone backslash is a literal character ("Actual \ Predicted"), not an escape
        out += [_escape_text(re.sub(r"\\(?![\\$*_`])", r"\\\\", seg)), p.group(0)]
        pos = p.end()
    tail = re.sub(r"\\n(?![A-Za-z])", "\n", text[pos:])
    out.append(_escape_text(re.sub(r"\\(?![\\$*_`])", r"\\\\", tail)))
    joined = "".join(out).replace("\n", "<br>")
    # a caption / note starting with "(d) ..." or "A) ..." would become an ordered list: escape the marker
    m = _FANCY_MARKER.match(joined)
    if m and not (m["open"] == "" and m["close"] == "." and m["label"].isdigit()):
        joined = joined[:m.end("label")] + "\\" + joined[m.end("label"):]
    return joined


def to_qmd(markdown: str, source_name: str = "", out_dir: Optional[Path] = None, slug: str = "notes",
           warnings: Optional[List[str]] = None) -> str:
    """Markdown+LaTeX transcription -> Quarto .qmd (YAML front matter + Pandoc-safe body).

    ```table / ```diagram / ```plot spec blocks are rendered by visuals.py: tables become tinted HTML
    tables, diagrams are compiled to SVG under <out_dir>/figures/, plots become hvplot+bokeh cells.
    """
    markdown, visuals = V.extract_visuals(markdown)
    rendered: Dict[int, str] = {}
    fig_dir = (out_dir or Path(".")) / "figures"
    for k, (kind, spec) in enumerate(visuals):
        qmd, err = V.render_visual(kind, spec, k + 1, fig_dir, "figures", slug, _escape_inline)
        rendered[k] = qmd
        if err and warnings is not None:
            warnings.append(f"visual not rendered ({err})")
    kinds = {kind for kind, _ in visuals}
    lines = markdown.strip().split("\n")
    title = None
    if lines and re.match(r"^#\s+\S", lines[0]):
        title = re.sub(r"^#\s+", "", lines.pop(0)).strip()
    blocks: List[str] = []
    run: List[str] = []
    i = 0
    while i <= len(lines):
        line = lines[i] if i < len(lines) else ""
        if line.strip() == "$$" or line.lstrip().startswith("|") or not line.strip() or i == len(lines):
            if run:
                blocks += _convert_text_lines(run)
                run = []
        if i == len(lines):
            break
        m = re.fullmatch(r"\s*NVVISUAL(\d+)\s*", line)
        if m:  # rendered visual (already Pandoc-safe)
            if run:
                blocks += _convert_text_lines(run)
                run = []
            blocks.append(rendered[int(m.group(1))])
            i += 1
            continue
        if line.strip() == "$$":  # display math: copied verbatim
            j = i + 1
            while j < len(lines) and lines[j].strip() != "$$":
                j += 1
            blocks.append("\n".join(["$$"] + [l for l in lines[i + 1:j] if l.strip()] + ["$$"]))
            i = j + 1
            continue
        if line.lstrip().startswith("|"):  # pipe table
            j = i
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                j += 1
            blocks.append("\n".join(_escape_table_row(l.rstrip()) for l in lines[i:j]))
            i = j
            continue
        if line.strip():
            run.append(line)
        i += 1
    front = ["---", f"title: {json.dumps(title or Path(source_name).stem or 'Notes', ensure_ascii=False)}"]
    if source_name:
        front.append(f"# transcribed from {source_name} by the transcribe skill")
    if "table" in kinds:
        front += ["format:", "  html:", "    css: figures/nv-visuals.css"]
    if "plot" in kinds:
        front.append("jupyter: ai-learning-gems  # kernel with hvplot + bokeh (AI-Learning-Gems conda env)")
    front.append("---")
    if "table" in kinds:
        fig_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ASSETS_DIR / "nv-visuals.css", fig_dir / "nv-visuals.css")
    blocks = V.group_small_tables(blocks)
    return "\n".join(front) + "\n\n" + "\n\n".join(blocks).strip() + "\n"


def check_qmd(path: Path) -> List[str]:
    """Parse the .qmd with Quarto's own Pandoc and flag constructs that would change the transcription."""
    import shutil
    import subprocess

    cmd = (["quarto", "pandoc"] if shutil.which("quarto") else ["pandoc"] if shutil.which("pandoc") else None)
    if cmd is None:
        return ["quarto/pandoc not installed; skipped Pandoc parse check"]
    import tempfile

    cache_dir = SKILL_DIR.parents[2] / ".cache" / "tmp"
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".json", dir=cache_dir) as tmp:  # file output: no partial pipe reads
        res = subprocess.run(cmd + [str(path), "-f", "markdown", "-t", "json", "-o", tmp.name],
                             capture_output=True, text=True)
        if res.returncode != 0:
            return [f"pandoc failed: {res.stderr.strip()[:300]}"]
        try:
            doc = json.loads(Path(tmp.name).read_text())
        except ValueError as e:
            return [f"could not parse pandoc JSON ({e}); skipped structure check"]
    problems: Dict[str, int] = {}
    raw_details: List[str] = []

    def walk(node) -> None:
        if isinstance(node, dict):
            t = node.get("t")
            if t == "OrderedList" and node["c"][0][1]["t"] != "Decimal":
                key = "letter/roman auto-list (label would be renumbered)"
                problems[key] = problems.get(key, 0) + 1
            elif t in ("Subscript", "Superscript", "Cite", "DefinitionList", "LineBlock"):
                problems[t] = problems.get(t, 0) + 1
            elif t == "CodeBlock" and "python" not in node["c"][0][1] and "yaml" not in node["c"][0][1]:
                problems[t] = problems.get(t, 0) + 1  # plot cells / fallback specs are intended
            elif t == "RawInline" or (t == "RawBlock" and "nv-table" not in node["c"][1]):
                problems["raw HTML/TeX"] = problems.get("raw HTML/TeX", 0) + 1
                fmt = node["c"][0] if isinstance(node.get("c"), list) and node["c"] else "?"
                raw_details.append(f"{t}:{fmt}")
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(doc)
    out = []
    for k, v in problems.items():
        if k == "raw HTML/TeX" and raw_details:
            # Summarize only structural types/formats (never print private document prose)
            counts: Dict[str, int] = {}
            for d in raw_details:
                counts[d] = counts.get(d, 0) + 1
            detail_str = ", ".join(f"{dk} x{dc}" for dk, dc in sorted(counts.items()))
            # Report structural line numbers only when HTML-format raw nodes exist (skip .nv-table blocks)
            loc = ""
            if any("html" in dk for dk in counts):
                lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
                in_nv_table = False
                tag_lines = []
                for idx, ln in enumerate(lines, 1):
                    if "nv-table" in ln:
                        in_nv_table = True
                    if not in_nv_table and re.search(r"<[A-Za-z/!][^>]*>", ln):
                        tag_lines.append(str(idx))
                    if in_nv_table and "</table>" in ln:
                        in_nv_table = False
                if tag_lines:
                    loc = f"; candidate HTML lines: {', '.join(tag_lines[:15])}"
            out.append(f"{k}: {v} ({detail_str}{loc})")
        else:
            out.append(f"{k}: {v}")
    return out


# ---------------------------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------------------------
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".heic", ".tif", ".tiff"}
PHOTO_MAX_SIDE = 2400  # phone photos (e.g. 3456x4608) are downscaled: same legibility, 4x fewer bytes


def prepare_images(images: List[Path], work_dir: Path) -> List[Path]:
    """Apply EXIF rotation and downscale big photos into work_dir; small images are used as-is."""
    from PIL import Image, ImageOps

    out_dir = work_dir / "pages"
    prepared = []
    for img in images:
        with Image.open(img) as im:
            rotated = ImageOps.exif_transpose(im)
            if max(rotated.size) <= PHOTO_MAX_SIDE and rotated is im:
                prepared.append(img)
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            rotated = rotated.convert("RGB")
            rotated.thumbnail((PHOTO_MAX_SIDE, PHOTO_MAX_SIDE), Image.LANCZOS)
            dest = out_dir / f"{img.stem}.jpg"
            rotated.save(dest, "JPEG", quality=90)
            prepared.append(dest)
    return prepared


def transcription_jobs(images: List[Path], title: str) -> List[dict]:
    jobs = []
    for i, img in enumerate(images):
        position = POSITION_FIRST if i == 0 else POSITION_OTHER
        prompt = TRANSCRIBE_USER_PROMPT.format(index=i + 1, total=len(images), title=title, position=position)
        key = _cache_key("chunk", PROMPT_VERSION, TRANSCRIBE_SYSTEM_PROMPT, prompt, img.read_bytes())
        jobs.append(dict(key=key, system=TRANSCRIBE_SYSTEM_PROMPT, prompt=prompt, images=[img]))
    return jobs


MATH_REPAIR_SYSTEM = r"""You check and fix a single inline LaTeX formula from a transcription of a math page image.
The automated check detected unbalanced delimiters (such as missing `)`, `(`, `\}`, or `\{`) in the extracted formula.
Look closely at the image, find that exact formula, and return ONLY the corrected formula (without surrounding `$` signs and without any commentary or explanation).
Keep every symbol identical to the image — only fix missing/extra delimiters or obvious OCR character slips inside that formula."""


def find_unbalanced_inline_math(text: str) -> List[str]:
    """Return inline $...$ formulas (outside visual fences and $$ blocks) with unbalanced () or \\{\\}."""
    stripped = _SPEC_FENCE.sub("", text)
    # Remove $$ ... $$ display blocks
    stripped = re.sub(r"^\$\$\s*\n.*?\n\$\$\s*$", "", stripped, flags=re.DOTALL | re.MULTILINE)
    bad: List[str] = []
    for line in stripped.split("\n"):
        # Only flag parens unbalanced within a single $...$ span (and exclude prose-split set builders with \mid)
        for m in re.finditer(r"(?<![\\$])\$([^$\n]+?)\$", line):
            s = m.group(1).strip()
            p_diff = s.count("(") - s.count(")")
            # Skip single-token fragments like "$q\}$" that are part of prose-split set builders
            b_diff = len(re.findall(r"\\\{", s)) - len(re.findall(r"\\\}", s))
            if p_diff != 0:
                bad.append(s)
            elif b_diff != 0 and line.count(r"\{") != line.count(r"\}"):
                bad.append(s)
    return list(dict.fromkeys(bad))


def repair_unbalanced_math(llm, images: List[Path], texts: List[str], cache_dir: Path, title: str) -> List[str]:
    """Targeted vision-model repair for any inline math span with unbalanced () or \\{\\}."""
    jobs = []
    locs: List[Tuple[int, str]] = []
    for ci, (img, txt) in enumerate(zip(images, texts)):
        for bad in find_unbalanced_inline_math(txt):
            prompt = f"This inline math formula was transcribed with unbalanced delimiters:\n{bad}\n\nReturn ONLY the exact verbatim formula as printed in the image (no $ signs, no commentary)."
            key = _cache_key("mathfix", PROMPT_VERSION, MATH_REPAIR_SYSTEM, prompt, img.read_bytes())
            jobs.append(dict(key=key, system=MATH_REPAIR_SYSTEM, prompt=prompt, images=[img]))
            locs.append((ci, bad))
    if not jobs:
        return texts
    results = run_parallel(llm, jobs, cache_dir, f"{title} math-repair")
    out = list(texts)
    for (ci, bad), raw in zip(locs, results):
        if not raw:
            continue
        fixed = raw.strip().strip("$").strip()
        if not fixed:
            continue
        p_ok = fixed.count("(") == fixed.count(")")
        b_ok = len(re.findall(r"\\\{", fixed)) == len(re.findall(r"\\\}", fixed))
        sim = difflib.SequenceMatcher(None, _squash(bad), _squash(fixed), autojunk=False).ratio()
        if p_ok and b_ok and sim >= 0.85 and f"${bad}$" in out[ci]:
            out[ci] = out[ci].replace(f"${bad}$", f"${fixed}$", 1)
            print(f"[{title}] math-repair fixed unbalanced delimiters in chunk {ci + 1}", flush=True)
    return out


def transcribe_images(llm, images: List[Path], title: str, work_dir: Path, stitch_llm: bool,
                      originals: Optional[List[Path]] = None, visual_rounds: int = 3,
                      fallback_crop_diagrams: bool = False,
                      page_numbers: Optional[List[int]] = None) -> str:
    raw = run_parallel(llm, transcription_jobs(images, title), work_dir / "cache", f"{title} chunks")
    failed = [str(images[i]) for i, r in enumerate(raw) if not (r or "").strip()]
    if failed:
        raise RuntimeError(f"{len(failed)} chunk(s) failed to transcribe (re-run to retry): {failed}")
    texts = [clean_markdown(r) for r in raw]
    texts = repair_unbalanced_math(llm, originals or images, texts, work_dir / "cache", title)
    if visual_rounds > 0:  # fixed multi-turn workflow per visual: crop -> redraft -> (render -> critique) x N
        texts = VL.perfect_visuals(llm, originals or images, texts, work_dir, title,
                                   run_parallel=run_parallel, cache_key=_cache_key,
                                   transcribe_prompt=TRANSCRIBE_SYSTEM_PROMPT, version=PROMPT_VERSION,
                                   rounds=visual_rounds,
                                   fallback_crop_diagrams=fallback_crop_diagrams,
                                   page_numbers=page_numbers)
    chunk_md = work_dir / "chunks_md"
    chunk_md.mkdir(parents=True, exist_ok=True)
    for img, t in zip(images, texts):
        (chunk_md / f"{img.stem}.md").write_text(t + "\n")
    return stitch(llm, texts, work_dir / "cache", title, use_llm=stitch_llm)


def _maybe_presplit_tall_pdf(pdf: Path, shared_work_dir: Path, title: str, auto_split: bool) -> Path:
    """For a single tall continuous PDF (e.g. OneNote/GoodNotes), vector-split into A4 sheets first."""
    if not auto_split:
        return pdf
    with pymupdf.open(pdf) as doc:
        if len(doc) != 1:
            return pdf
        page = doc[0]
        aspect = page.rect.height / page.rect.width if page.rect.width > 0 else 0.0
        if aspect <= WHOLE_PAGE_MAX_ASPECT:
            return pdf
    split_path = shared_work_dir / "split" / pdf.name
    debug_dir = shared_work_dir / "debug_seams"
    if split_path.exists():
        print(f"[{title}] reusing existing split PDF -> {split_path}", flush=True)
        return split_path
    import split_onenote_pdf as SP

    print(
        f"[{title}] tall single-page PDF (aspect={aspect:.2f}) -> vector-splitting into A4 pages...",
        flush=True,
    )
    report = SP.split_pdf(pdf, split_path, paper="a4", debug_dir=debug_dir, save_seam_pngs=True)
    print(
        f"[{title}] split into {report['output_page_count']} pages "
        f"(dirty_cuts={report['dirty_cut_count']}, baked_annots={report['baked_annotations']}, "
        f"warnings={report['mupdf_warnings'] or 'none'}) -> {split_path}",
        flush=True,
    )
    if report["dirty_cut_count"] > 0:
        print(
            f"[{title}] WARNING: {report['dirty_cut_count']} dirty cut(s); inspect {debug_dir / 'report.json'} "
            "and re-run scripts/split_onenote_pdf.py with adjusted --ink-delta / --search-frac / --manual-cuts.",
            flush=True,
        )
    for pos in report.get("cropbox_positions", []):
        if pos != [0.0, 0.0]:
            print(
                f"[{title}] WARNING: non-zero cropbox_position {pos}; verify page 1 alignment.",
                flush=True,
            )
    return split_path


def transcribe_pdf(llm, pdf: Path, out_dir: Path, stitch_llm: bool, crop_only: bool,
                   visual_rounds: int = 3, auto_split: bool = True,
                   page_range: Optional[Tuple[int, int]] = None,
                   fallback_crop: Optional[bool] = None,
                   mistral_api_key: Optional[str] = None) -> Optional[Path]:
    shared_work_dir = out_dir / ".work" / pdf.stem
    source_pdf = _maybe_presplit_tall_pdf(pdf, shared_work_dir, pdf.stem, auto_split=auto_split)
    title = f"{pdf.stem}-p{page_range[0]}-{page_range[1]}" if page_range else pdf.stem
    work_dir = out_dir / ".work" / title
    chunks = crop_pdf(source_pdf, work_dir / "chunks", page_range=page_range)
    (work_dir / "chunks.json").write_text(json.dumps([asdict(c) for c in chunks], indent=1))
    forced = sum(c.forced for c in chunks)
    scope = f"pages {page_range[0]}-{page_range[1]}" if page_range else "all pages"
    print(f"[{title}] cropped {scope} into {len(chunks)} chunks ({forced} forced cuts) -> {work_dir / 'chunks'}", flush=True)
    if crop_only:
        return None
    if mistral_api_key is not None:
        from mistral_ocr import ocr_pdf_to_markdown

        work_dir.mkdir(parents=True, exist_ok=True)
        input_dir = work_dir / "ocr-input"
        input_dir.mkdir(parents=True, exist_ok=True)
        batch_pdf = input_dir / f"{title}.pdf"
        with pymupdf.open(source_pdf) as original:
            first = page_range[0] - 1 if page_range else 0
            last = min(page_range[1], len(original)) - 1 if page_range else len(original) - 1
            if first > last:
                raise ValueError("The requested page range has no source pages.")
            with pymupdf.open() as batch:
                batch.insert_pdf(original, from_page=first, to_page=last)
                batch.save(batch_pdf)
        ocr_dir = work_dir / "ocr"
        markdown_path = ocr_dir / f"{title}.md"
        cache_record = ocr_dir / "request.json"
        fingerprint = {"source_sha256": hashlib.sha256(source_pdf.read_bytes()).hexdigest(),
                       "first_page": first, "last_page": last, "model": "mistral-ocr"}
        previous = None
        if cache_record.exists():
            try:
                previous = json.loads(cache_record.read_text())
            except ValueError:
                pass
        if previous != fingerprint or not markdown_path.exists() or not markdown_path.stat().st_size:
            markdown_path = Path(ocr_pdf_to_markdown(
                str(batch_pdf), str(ocr_dir),
                api_key_override=mistral_api_key, include_header=False,
            ))
            cache_record.write_text(json.dumps(fingerprint, indent=2))
        else:
            print(f"[{title}] reusing completed Mistral OCR batch", flush=True)
        figures = out_dir / "figures"
        figures.mkdir(parents=True, exist_ok=True)
        for image in (ocr_dir / "images").iterdir():
            shutil.copy2(image, figures / image.name)
        body = Path(markdown_path).read_text().replace("](images/", "](figures/")
        return write_qmd(body, out_dir, title, source_name=pdf.name)

    # Default: for standard multi-page (non-split) PDFs, fall back to crisp cropped source images
    # when a Typst diagram redraw scores < 8; keep handwritten/split notes redrawn unless requested.
    if fallback_crop is None:
        fallback_crop = (source_pdf == pdf) and (len({c.page for c in chunks}) > 1)
    page_numbers = [c.page + 1 for c in chunks]
    body = transcribe_images(llm, [Path(c.path) for c in chunks], title, work_dir, stitch_llm,
                             visual_rounds=visual_rounds, fallback_crop_diagrams=fallback_crop,
                             page_numbers=page_numbers)
    return write_qmd(body, out_dir, title, source_name=pdf.name)


def write_qmd(body: str, out_dir: Path, title: str, source_name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / ".work" / title
    work.mkdir(parents=True, exist_ok=True)
    (work / "stitched.md").write_text(body + "\n")  # raw stitched transcription, before .qmd conversion
    out = out_dir / f"{title}.qmd"
    warnings: List[str] = []
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-") or "notes"
    out.write_text(to_qmd(body, source_name, out_dir=out_dir, slug=slug, warnings=warnings))
    n_vis = len(V.extract_visuals(body)[1])
    print(f"[{title}] wrote {out} ({n_vis} visuals)", flush=True)
    issues = warnings + lint_markdown(body) + check_qmd(out)
    if issues:
        diagnostics = work / "lint.json"
        diagnostics.write_text(json.dumps(issues, indent=2))
        print(f"[{title}] LINT: {len(issues)} issue(s); details: {diagnostics}", flush=True)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", type=Path, help="PDF files and/or folders containing PDFs")
    ap.add_argument("-o", "--out-dir", type=Path, help="output folder (default: <pdf folder>/transcribed)")
    ap.add_argument("--images", action="store_true",
                    help="treat inputs as ready-made page images, transcribed in the given order into one file")
    ap.add_argument("--title", help="document title for --images mode (default: first image's folder name)")
    ap.add_argument("--max-parallel", type=int, default=10, help="max concurrent model calls (default 10)")
    ap.add_argument("--timeout", type=float, default=600.0, help="per-call timeout in seconds")
    ap.add_argument("--no-llm-stitch", action="store_true", help="join chunks without the seam-repair LLM pass")
    ap.add_argument("--no-auto-split", action="store_true",
                    help="disable automatic vector A4 splitting for tall single-page PDFs (aspect > 1.8)")
    ap.add_argument("--fallback-crop", dest="fallback_crop", action="store_true", default=None,
                    help="embed crisp cropped source image when a diagram redraw scores < 8")
    ap.add_argument("--no-fallback-crop", dest="fallback_crop", action="store_false",
                    help="always keep Typst/Fletcher redraws even if score < 8")
    ap.add_argument("--pages",
                    help="1-indexed inclusive page range to transcribe, e.g. '1-30' or '31-60' "
                         "(recommended batch size: 30 pages; writes <name>-pSTART-END.qmd)")
    ap.add_argument("--visual-rounds", type=int, default=3,
                    help="render -> critique -> revise rounds per table/diagram/plot (0 = skip the visual workflow)")
    ap.add_argument("--crop-only", action="store_true", help="only render + crop (no model calls)")
    ap.add_argument("--env", type=Path, default=DEFAULT_ENV, help=f"dotenv file (default {DEFAULT_ENV})")
    ap.add_argument("--check-config", action="store_true",
                    help="check backend-specific transcription keys (keys masked) and exit")
    args = ap.parse_args(argv)
    if not 1 <= args.max_parallel <= 10:
        ap.error("--max-parallel must be between 1 and 10")
    try:
        page_range = _parse_page_range(args.pages)
    except ValueError as e:
        ap.error(str(e))

    cfg = load_model_config(args.env, require_subagents=args.check_config)
    _print_env_status(
        {
            "TRANSCRIBE_MODEL": cfg.model,
            "TRANSCRIBE_BASE_URL": cfg.base_url,
            "TRANSCRIBE_API_KEY": cfg.api_key,
            ENV_VERIFICATION_KEY: cfg.verification_model,
            ENV_FIXING_KEY: cfg.fixing_model,
            "MISTRAL_API_KEY": cfg.mistral_api_key,
        }
    )
    if args.check_config:
        return 0
    if not args.inputs:
        ap.error("the following arguments are required: inputs")
    native_ocr = cfg.model == "mistral-ocr"
    llm = None if args.crop_only or native_ocr else make_llm(cfg, args.max_parallel, args.timeout)
    try:
        if args.images:
            images: List[Path] = []
            for p in args.inputs:  # files in the given order; a folder contributes its images sorted by name
                images += sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXTS) if p.is_dir() else [p]
            images = [p.resolve() for p in images]
            if not images:
                ap.error("no images found in the inputs")
            out_dir = (args.out_dir or images[0].parent / "transcribed").resolve()
            title = args.title or images[0].parent.name
            work_dir = out_dir / ".work" / title
            pages = prepare_images(images, work_dir)
            if native_ocr:
                work_dir.mkdir(parents=True, exist_ok=True)
                photo_pdf = work_dir / f"{title}.pdf"
                with pymupdf.open() as document:
                    for image in pages:
                        with pymupdf.open(image) as photo:
                            converted = photo.convert_to_pdf()
                        with pymupdf.open("pdf", converted) as photo_document:
                            document.insert_pdf(photo_document)
                    document.save(photo_pdf)
                transcribe_pdf(None, photo_pdf, out_dir, False, args.crop_only,
                               auto_split=False, page_range=page_range,
                               mistral_api_key=cfg.mistral_api_key)
                return 0
            body = transcribe_images(llm, pages, title, work_dir, not args.no_llm_stitch, originals=images,
                                     visual_rounds=args.visual_rounds)
            write_qmd(body, out_dir, title, source_name=f"{len(images)} page images ({images[0].name} ... {images[-1].name})")
            return 0
        pdfs: List[Path] = []
        for p in args.inputs:
            pdfs += sorted(p.glob("*.pdf")) if p.is_dir() else [p]
        def one(pdf: Path) -> bool:
            out_dir = (args.out_dir or pdf.parent / "transcribed").resolve()
            try:
                transcribe_pdf(llm, pdf.resolve(), out_dir, not args.no_llm_stitch, args.crop_only,
                               visual_rounds=args.visual_rounds, auto_split=not args.no_auto_split,
                               page_range=page_range, fallback_crop=args.fallback_crop,
                               mistral_api_key=cfg.mistral_api_key if native_ocr else None)
                return True
            except Exception as e:
                diagnostic = out_dir / ".work" / pdf.stem / "failure.txt"
                diagnostic.parent.mkdir(parents=True, exist_ok=True)
                diagnostic.write_text(f"{type(e).__name__}: {e}\n")
                print(f"[{pdf.stem}] FAILED: {type(e).__name__}; details: {diagnostic}", flush=True)
                return False

        # PDFs run concurrently; the slowburn concurrency limit keeps total in-flight calls <= max_parallel.
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=max(1, min(4, len(pdfs)))) as pool:
            ok = list(pool.map(one, pdfs))
        print(f"done: {sum(ok)}/{len(ok)} PDFs {'cropped' if args.crop_only else 'transcribed'}", flush=True)
        return 0 if all(ok) else 1
    except Exception as e:
        out_dir = (args.out_dir or args.inputs[0].parent / "transcribed").resolve()
        diagnostic = out_dir / ".work" / "failure.txt"
        try:
            diagnostic.parent.mkdir(parents=True, exist_ok=True)
            diagnostic.write_text(f"{type(e).__name__}: {e}\n")
            detail = f"; details: {diagnostic}"
        except OSError:
            detail = "; private diagnostics unavailable"
        print(f"FAILED: {type(e).__name__}{detail}", flush=True)
        return 1
    finally:
        if llm is not None:
            llm.stop()


if __name__ == "__main__":
    sys.exit(main())
