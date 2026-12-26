# Styling rules

Numbers are tuned for a figure that will be scaled to `\textwidth` in a two-column paper. Keep them unless a layout forces a change, and say why in a comment next to the change.

## Canvas and layout

- `#set page(width: auto, height: auto, margin: 8pt, fill: white)` and default text `("Helvetica Neue", "Arial")` at 8pt.
- `#diagram(spacing: (8mm, 14mm), edge-corner-radius: 4pt, mark-scale: 70%)`.
- Three rows: row 0 numbered steps (top-left to top-right), row 1 artifacts, row 2 model calls. Row 1 cards all share one height (28.6mm) so their tops and bottoms line up; the first row card and row 1 sit on their own baselines.
- After the layout settles, wrap the diagram in `#context { let size = measure(figure-body); box(width: size.width, height: size.height, { place(top + left, figure-body); place(...) }) }`. From then on the page can never be resized by a placed label or wordmark.

## Type scale

| Role | Helper | Font | Size | Weight / tracking |
|---|---|---|---|---|
| Step title | `heading` | Helvetica Neue / Arial | 6.7pt | uppercase, tracking 0.55pt, ink |
| Primary component name | `title` | Helvetica Neue / Arial | 9pt | bold |
| Artifact / model card title | `card-title` | Helvetica Neue / Arial | 8pt | bold |
| Pill label | `pill` | sans (mono when `artifact: true`) | 6.6pt (6.2pt in Task Model, 6.0pt for saved files) | regular, ink |
| Loop sub-box | `mini` | sans | 6pt | regular, ink |
| CLI command | `command`, `command-2` | mono (Menlo) | 6.6pt | regular, gray line `#4d4d4d` |
| Arrow label | `lbl` | sans | 7pt | muted `#666666` |
| Note / caption / `conf` value | `note` or inline | sans | 5–6pt | muted `#666666` |
| `×K` / `×N` repetition marks | inline | sans | 6.5–8pt | ink |
| Wordmark headword | `wordmark` | mono display (PT Mono) | 33pt | regular, ink |
| Wordmark expansion | `wordmark` | PT Mono | 13pt | tracking 0.15pt, `#333333`, acronym letters underlined |

Rules:

- **Mono is for artifacts and commands only.** `*.yml`, `*.md`, and `moose ...` invocations are monospace; conceptual labels (`instruction`, `label definitions`, `Typed decision model`, `pred_c1`) are not (numeric outputs in the result bar are the one numeric exception).
- **Never truncate.** If a label is too long for its box, change the layout (wider card, two-line helper, smaller type). No ellipsis, no clipping.
- **Same role, same styling.** Every step heading uses `heading` with the same padding from the card top; every artifact title uses `card-title` placed at `card-pad = 6pt`; every pill in the same family shares font size, padding and corner.
- **Title-case card names; uppercase only on step headings.** `Parallel LM Gateway`, `Saved Rubrics`, `Optimized Rubric`, `Task Model`; `CONFIGURE`, `OPTIMIZE` via `heading(act)` which uppercases.
- **Symbols** (`⋮`, `↻`, `×K`) use a symbol-capable fallback font (`Apple Symbols`); use `\` escapes for line breaks inside pills (`instruction\ + label definitions`).

## Color system

Ink and neutrals: `ink = #111111`, `muted = #666666`, `flow-c = #4d4d4d` (thick workflow arrows), `link-c = #9e9e9e` (thin links). One `tints` dictionary holds every `(fill, line)` pair:

```typst
#let tints = (
  gray:        (rgb("#ececec"), rgb("#4d4d4d")),
  blue:        (rgb("#dbe7fa"), rgb("#3f63a8")),
  green:       (rgb("#dcefd0"), rgb("#4f8a30")),
  red:         (rgb("#f8ddd6"), rgb("#a4462f")),
  violet:      (rgb("#e5dcf7"), rgb("#5f47a0")),
  "violet-pale": (rgb("#f4eefd"), rgb("#7d6ab8")),
  rose:        (rgb("#f9e2ec"), rgb("#a85070")),
  amber:       (rgb("#fbeacb"), rgb("#9a6a15")),
  teal:        (rgb("#d7efea"), rgb("#25705f")),
)
```

Fills sit at lightness ~0.88–0.93 with lines at ~0.35–0.45: pale enough for ink text on top, dark enough to survive print and projection. Every tinted box takes its pair from this table; never inline a color in a component.

**One hue, one category.** The semantic map for the reference figure (reuse this structure, rename categories for other systems):

| Category | Tint | Boxes |
|---|---|---|
| Input data | amber | `dataset.yml`, `unseen inputs` |
| Live rubric content | blue | `rubric.yml`, `instruction`, `label definitions`, `propose ...` |
| Archived rubrics | rose | saved `prompt-*.yml` files |
| Run config | gray | `experiment.yml`, config-like artifacts |
| Optimizer loop steps | gray (default `mini`) | `predict`, `score`, `accept` — neutral machinery, like config |
| Typed decision backend | violet | `Typed decision model` |
| Generative backend | violet-pale | `Generative LLM (JSON)` — pale companion of violet, same category |
| Agent tooling | teal | `AGENTS.md`, `SKILL.md` |
| Per-criterion result | result ramp | bars and verdict-chip strokes only; never a `pill` fill |
| Selection plot | neutral grey | Pareto front |

- **Do not reuse a hue across unrelated categories.** The fix that made this figure readable was moving saved rubrics to `rose` and agent files to `teal`, leaving `violet` to mean "model backend" only.
- **Companion shades are allowed only inside one category**, as with violet / violet-pale for the two backends. Neutral gray is the shared non-semantic tint (config files and loop machinery); never let gray carry two *content* categories.
- **The result ramp shares the blue family with rubric content** in the reference figure, and that is a deliberate exception: it never appears as a pill fill, only as segment widths and one stroke, while rubric content is pale blue pills. If a reviewer finds the two blues confusing, move rubric content to its own hue (`rose` was tried and rejected by the author; pick one, not both).
- **Results have their own ramp**, so they never compete with a category tint: `bar-tints = (#2f5da8, #7ba3d8, #bfd2ee)` (dark → light), used for probability segments and as the stroke color of the result cards.
- **Plot neutrals:** candidate points `#bdbdbd`, Pareto front (lines and dots) `#6e6e6e` — dark grey, *not* black and not a hue; emphasized selection rings stay `ink`.
- **Red and green stay unused unless a category earns them.** On a safety-labelling figure a red box reads as "unsafe label", so reserve it; `green` was used for the Pareto front once and was reverted to grey for the same reason.
- **If the print looks dull, deepen the fill, not the hue.** Raise fill lightness from ~0.96 to ~0.88–0.93 and the line from ~0.50 to ~0.40–0.45; keep text ink. Never raise saturation into pastel-neon territory.
- **Removing a theme means zero pixels.** After switching a family from one tint to another, count pixels of the old fill: it must report 0 anywhere outside the new use (verified: `#dbe7fa` went to 0 px when rubric content moved off blue, then came back when it moved back).

## Shapes and spacing

- **Step card** (`step`): height fixed `step-h = 32.1mm`; widths sized to content, 34–57mm; inset 6pt; corner-radius 6pt; stroke 0.8pt ink; fill white. Inner box `(width - 12pt, step-h - 12pt)`, align top. Number badge: ink circle r=6.5pt with 1.2pt white ring and 7pt bold white number, placed `(top + left, dx: -10pt, dy: -10pt)` relative to the inner box. After badge: `v(1pt)` then the command.
- **Two-line command** (`command-2`): two `command-box` lines in a `stack(spacing: 0.6pt)` when the one-line invocation is wider than the inner card width. Never shrink the font to fit; `moose infer <conf.yml> --id <prompt-id>` is 155pt at 6.6pt in a 135.5pt space. Measure with `typst` before choosing.
- **Pills** (`pill`): `radius: 50%`, `inset: (x: 5pt, y: 3pt)`, `stroke: 0.6pt + line`, `fill: base`, text centered. Default `width: 100%`; for sibling sub-boxes in one card pass an explicit equal width so they match — `26mm` for the three Configure files and for the two agent files; saved-rubric pills keep `100%`. Compact pills: `pad: 2pt`; agent-file pills: `pad: 5.4pt`; file pills in the rubric stack: `size: 6.0pt`.
- **Minis** (`mini`): `w: 22mm` default, `23mm` for the long `propose ...` label; `inset: (x: 3pt, y: 4.5pt)`; radius 3pt; 6pt text. Default gray fill; explicit `tint` only when the step belongs to a coloured category.
- **Loop grid** inside Optimize: 3 columns × 3 rows, `column-gutter: 2pt`, `row-gutter: 3pt`, centered. The `×N` mark is 8pt ink; arrows between minis are 7pt text. The upward `→` is `rotate(90deg, reflow: true, text(size: 7pt)[→])`.
- **Staggered stacks:** front card at `(0,0)`, preceding copies at `(3pt, 3pt)` and `(6pt, 6pt)`; container is `(w + 6pt, h + 6pt)`; `×K` (6.5pt ink) at `place(dx: w - 1pt, dy: -6pt)`. Task-model stack uses `8pt / 4pt / 0pt` offsets in a `w + 8pt` box. Back copies are plain white outlines — never tinted.
- **Criterion stack card**: `crit-w = 26.5mm`, height 13mm, radius 3pt, stroke 0.6pt grey `#8f8f8f`, inset 2.5pt; two pills in a `stack(spacing: 3.5pt)`.
- **Criterion output card**: width 22mm, title row `Criterion N` (6pt bold) + `conf 0.90` (5pt muted), then `prob-bar(probs, w: 22mm, h: 2.4mm)` — 0.5pt ink outline, 0.5pt radius, segments filled from `bar-tints`; argmax (mono 5.2pt white) printed in the first segment only if that segment exceeds 8mm.
- **Verdict chip**: 30mm × 4.6mm, radius 2.2pt, stroke 0.5pt `bar-tints.at(0)`; 4 columns `(auto, auto, 1fr, auto)` — `pred_c1` (4.9pt mono muted), verdict (5.6pt bold), 9mm × 1.8mm bar, value (5pt mono).
- **Pareto plot**: `20.8mm × 12mm`; axes 0.5pt muted; candidates r=1.2pt `#bdbdbd`; front lines 0.6pt and dots r=1.5pt `#6e6e6e`; selected points ringed r=3.2pt 0.6pt ink; caption `Maximum Hypervolume subset` 6pt muted immediately below.
- **Artifacts**: folder and page are both **36mm × 28.6mm**, radius 3pt, stroke 0.8pt ink; folder tab 15mm × 7pt floating 5pt above the body (`radius: (top-left: 3pt, top-right: 3pt)`); page ear 7pt with `#e6e6e6` fold. Dashed agent card: 34mm wide, `stroke: (paint: ink, thickness: 0.7pt, dash: "dashed")`, radius 6pt, inset 6pt. All place their title at `card-pad = 6pt`.
- **Task stack**: card 46mm × 21mm radius 6pt, inset 5pt sides / `card-pad` top; title `Task Model` at `card-title`; two pills `size: 6.2pt` in a 2-column grid, gutter 4pt.
- **Spacing defaults:** `stack` gaps of 2.4–3.8pt between pills; 3.6pt between pill, arrow and stack in a step; `step` `gap: 3pt` default, `0pt` when the body must rise; Configure uses 3.8pt between files (a little more air), rubric stack 3.5pt. Keep ≥1pt between content and a card's inner bottom edge.

## Arrows and connections

- **Workflow progression** (`<cfg>` → `<opt>` → `<sel>` → `<infer>`): `stroke: 2.4pt + flow-c`, `mark-scale: 40%`. Only these three edges are thick.
- **Links and requests:** `stroke: 0.8pt + link-c` at the diagram's default `mark-scale: 70%`. Requests into the gateway pool use `"<|-|>"` (two-way) with `snap-to: (<step>, none)`.
- **Labels:** single lowercase word or verb (`commands`, `save`, `load`, `select`, `requests`), 7pt `muted`, `label-side: right` with `label-pos` values 15–30% to keep clear of lines. Never phrases. The gateway-to-criterion fan-out is unlabeled because the destination cards name themselves.
- **Orthogonal routing only:** use `"|-"` and `"-|"` waypoint lists. `edge-corner-radius: 4pt` smooths bends. Never add a diagonal edge.
- **Gateway bus geometry (reference figure):** gateway node sits 50mm left of the criterion column; requests leave Optimize/Select/Deploy, join one horizontal bus at `rel: (0pt, 22mm)` above the gateway centre, and drop at the x of the Optimized Rubric left edge (`rel: (-18mm, 0pt)` from the page). The final approach terminates at `#let req-end = 17.4mm` above centre, about 1mm above the `Parallel LM Gateway` title.
- **Criterion fan-out:** one trunk from gateway to `rel: (31mm, 0pt)` then one horizontal branch per criterion card via `snap-to: (<gateway>, c)`.
- **Do not trust boundary snapping for a short connector.** Fletcher places snapped endpoints inside node bounds; a `save` path drew 57.4pt and 9pt of it was hidden inside Optimize and the folder. Use explicit relative endpoints that span only the visible gap (after fix: 40.3pt = the gap), and choose the x of an aligned arrow inside the card if the user asks for "same level" (here x=249.3pt, level with the internal score→propose arrow at x=249.5pt).
- **Arrowheads leave text clear.** Measure title bounding boxes (`pdftotext -bbox`) or iterate with a 1mm gap; don't place heads on top of card text.

## Wordmark

- Position it only in genuinely empty canvas (map ink first; lower-left was free because row 2 lives on the right). Anchor its top to a measured element (the top edge of the `Task Model` card, 278.0pt from the page top) and its width to a measured border (content's left margin 8pt → left border of the `Select` card). Place with `place(top + left, dy: 270.4pt, wordmark)` inside the pinned box; never move the diagram.
- Headword: PT Mono 33pt regular (a different mono from the commands' Menlo; PT Mono has an open licence, SF NS Mono/Monaco/Andale Mono do not). Expansion: PT Mono 13pt, tracking 0.15pt, `#333333`, 13.5pt below the headword.
- Underline only the letters that spell the acronym, 0.85pt stroke at 2.4pt offset: `#let acronym(letter, rest) = [#underline(offset: 2.4pt, stroke: 0.85pt + ink)[#letter]#rest]`.
- The lockup width is fixed to the invisible box (`#let lockup-w = 311.3pt - 8pt`), text wraps naturally if it exceeds it; `pdftotext` must print both lines so the text stays searchable.

## Honesty and semantics

- **Show what the system actually returns.** If a typed decision model returns a label distribution plus confidence, draw the distribution (probability bar) and the confidence, not a single label. If another path in the same figure returns only one-hot vectors (a generative model that picks a label), don't pretend it has calibrated probabilities: the caption should say which path provides the distribution.
- **Don't under-sell downstream use:** the Deploy box shows K verdicts per request as staggered chips (`pred_c1`, `pred_c2`, `pred_cK`) with `×K`, not a single "one label per criterion" pill.
- **Texture is semantic.** Flat fills are the rule; a dotted texture is allowed only when a role needs it ("execution steps inside the loop") and must then be applied to every such box and no other. A texture that decorates every pill is noise; remove it (and its helper) completely when it is not wanted.
- **Consistent titles and fonts across peers:** parallel cards (`Coding Agent`, `Saved Rubrics`, `Optimized Rubric`, `Task Model`) share `card-title` size/weight and the same top padding.
