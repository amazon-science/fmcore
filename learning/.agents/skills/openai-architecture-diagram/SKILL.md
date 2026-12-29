---
name: openai-architecture-diagram
description: 'Creates clean OpenAI-style system architecture figures with Typst and
  Fletcher: numbered workflow cards, tinted artifact pills, dashed agent cards, folder
  and page shapes, staggered xK stacks, probability bars, labelled orthogonal arrows,
  and a wordmark. Use when asked for a system overview diagram, architecture figure,
  or paper Figure 1 in this Typst/Fletcher style.'
disable-model-invocation: true
---

# OpenAI-style architecture diagrams

Build one self-contained Typst/Fletcher figure that tells a system's story in three horizontal rows: numbered workflow steps (row 0), the artifacts they read and write (row 1), and the model calls behind them (row 2). The aesthetic is a calm, literal diagram: white cards with ink outlines, pale fills that mean a category, monospace used only for commands and file names, and arrows that say what they carry.

## Start here

- [Component kit](examples/kit.typ) ([preview](examples/kit.png)): every helper and shape from a finished paper figure on one sheet. Copy the definitions you need from it rather than inventing new ones.
- [Styling rules](#styling-rules): type scale, palette, shape and spacing specifications, arrow grammar, wordmark.
- [Checks](#checks): the failures this style keeps producing, the symptom for each, and the exact command to catch it.
- `scripts/verify.py <file.typ>`: compiles PDF + PNG, checks the canvas and ink bounds, runs static lint, and optionally pixel-diffs against a previous render.

## Workflow

1. **Plan the three rows.** Row 0 lists the numbered steps in execution order with their CLI commands. Row 1 holds the artifacts: files, stores, generated documents, and any external agent. Row 2 holds the model calls and their per-item outputs. If a row is missing, the story is usually incomplete.
2. **Assign categories to tints.** Name every semantic category first, then give each exactly one tint from the palette. Reuse a category's tint for every instance in every row; never give two unrelated categories the same hue, and never use a one-off color for a single box.
3. **Write the helpers once.** Define `pill`, `step`, `mini`, `folder`, `page-shape`, the stacked-card idioms, and `prob-bar` at the top of the `.typ`. Every repeated shape must come from a single definition so a fix propagates.
4. **Build with `#diagram(...)`.** Give every node a Typst label (`<cfg>`, `<rubric>`, ...) and write edges as `edge(<from>, <to>, ...)`; do not rely on positional node order.
5. **Compile and look.** Render both a vector PDF (for the paper) and a 400 ppi PNG, then open the PNG. Walk every arrow from tail to head and read every label; fix overlaps, collisions, and unlabelled flows.
6. **Verify before committing.** Run `scripts/verify.py`, and for any edit after the first render, pixel-diff against the previous PNG to prove only the intended region changed. Commit the `.typ`, `.pdf`, and `.png` together.

## Styling in one screen

- **Canvas.** `#set page(width: auto, height: auto, margin: 8pt, fill: white)` and `diagram(spacing: (8mm, 14mm), edge-corner-radius: 4pt, mark-scale: 70%)`. Once the layout settles, wrap the diagram in a fixed `box(measure(figure-body))` so later placement never changes the page size.
- **Type.** Helvetica Neue / Arial for labels, mono (Menlo, or PT Mono for display) only for commands and `*.yml` / `*.md` artifacts. Step titles: 6.7pt uppercase, tracking 0.55pt. Card titles: 8pt bold. Pills: 6.6pt. Commands: 6.6pt mono. Notes, `conf` values, arrow labels: 5–7pt muted `#666666`.
- **Ink and strokes.** Ink `#111111`; workflow arrows `#4d4d4d`; thin links `#9e9e9e`. Cards 0.8pt ink, radius 6pt, white fill. Pills radius 50%, 0.6pt tinted line. Minis radius 3pt, 0.6pt tinted line.
- **Color.** One hue = one semantic category. Tint pairs are pale fills (lightness ~0.88–0.93) with a darker line of the same hue; deepen them if a printout looks dull. Keep red unused unless the figure is not about risk or safety. Results get their own ramp so they never collide with a category (see styling).
- **Texture.** Flat fills are the default. A dotted texture is allowed only when it names one role across the figure (for example "execution step"); it must cover every box in that role and nothing else. Never decorate for its own sake.
- **Arrows.** Thick 2.4pt workflow arrows (`mark-scale: 40%`) only between numbered steps. Thin 0.8pt links for artifacts and requests. Orthogonal `|-` routing only; no diagonals. Labels are a single lowercase noun or verb (`commands`, `save`, `requests`), never a sentence. Same relationship, same weight.

## Idioms worth copying

### Numbered step card

One fixed height for every step so all badges sit on the same line. The inner box spans the full width and aligns its content to the top, so the badge and the centered heading cannot drift when the body text changes width.

```typst
#let step-h = 32.1mm
#let step(pos, n, act, cmd, name, width: 34mm, gap: 3pt, body) = node(pos, name: name,
  width: width, height: step-h, inset: 6pt, corner-radius: 6pt,
  stroke: 0.8pt + ink, fill: white,
  box(width: width - 12pt, height: step-h - 12pt, align(top, { badge(n); heading(act); v(1pt); cmd; v(gap); body })))
```

Pass `cmd` as preformatted content (`command("moose train <conf.yml>")`). A command wider than its card must not wrap or shrink silently: add a two-line block at the same type size instead (see styling). `gap` controls the space between command and body; set it to `0pt` and drop the `v(1pt)` when the body needs to rise.

### Pills, minis, and the mono rule

```typst
#let pill(body, tint: "gray", size: 6.6pt, pad: 3pt, width: 100%, artifact: false) = {
  let (base, line) = tints.at(tint)
  let font = if artifact { mono } else { ("Helvetica Neue", "Arial") }
  rect(width: width, radius: 50%, inset: (x: 5pt, y: pad), fill: base,
       stroke: 0.6pt + line, align(center, text(font: font, size: size, fill: ink, body)))
}
```

- `artifact: true` switches to mono and is for file names only (`dataset.yml`, `AGENTS.md`, `prompt-3f9a2c.yml`); words like `instruction`, `label definitions`, or step actions stay sans.
- Default `width: 100%` stretches a pill to its parent. When sibling sub-boxes are compared side by side (three files in one card, two files in an agent card), pass the same explicit width (for example `26mm`) to each, rather than letting their text lengths decide.
- `mini` is the dense variant inside loop grids: radius 3pt, inset `(x: 3pt, y: 4.5pt)`, 6pt text, neutral gray fill by default.

### Repeated items: the staggered `×K` stack

Three copies of the same small card, offset 6pt, 3pt, and 0pt up-right, with `×K` in ink at the top-right corner of the stack's bounding box. Reserve the +6pt padding so the label never sits on a neighbouring sub-box.

```typst
#let criterion-stack = box(width: crit-w + 6pt, height: 13mm + 6pt, {
  place(dx: 6pt, dy: 6pt, criterion-card(false))
  place(dx: 3pt, dy: 3pt, criterion-card(false))
  place(criterion-card(true))
  place(dx: crit-w - 1pt, dy: -6pt, text(size: 6.5pt, fill: ink)[×K])
})
```

Use this for anything repeated a variable number of times (K criteria, K verdicts). Back cards are plain white outlines, never tinted; the front card carries the content.

### A truthful output: the probability bar

When the model returns a distribution, draw the distribution rather than one label: segment widths are the probabilities, the argmax is printed inside the leading segment only when it is wide enough (`p * w > 8mm`), and confidence sits on the title row.

```typst
#let bar-tints = (rgb("#2f5da8"), rgb("#7ba3d8"), rgb("#bfd2ee"))
#let prob-bar(probs, w: 22mm, h: 2.4mm) = box(width: w, height: h,
  stroke: 0.5pt + ink, radius: 0.5pt, clip: true,
  grid(columns: probs.map(p => p * w), inset: 0pt,
    ..probs.enumerate().map(((i, p)) => {
      let argmax = if i == 0 and p * w > 8mm { pad(left: 1.8pt, text(font: mono, size: 5.2pt, fill: white, str(p))) }
      rect(align(if i == 0 { left } else { center } + horizon, argmax),
        fill: bar-tints.at(i), height: h)
    })))
```

Keep the example probabilities that differ in shape: a peaked vector (0.81 / 0.15 / 0.04, conf 0.90) and a flat one (0.44 / 0.31 / 0.25, conf 0.46) show the difference at a glance. If one path of the system actually returns one-hot vectors and a trivial confidence, say so in the caption instead of pretending both paths look alike.

### Artifacts carry a shape

- **Folder** (`Saved Rubrics`): a store of files. Tab drawn above the box's bounds (15mm × 7pt, top corners rounded 3pt) so the folder body keeps the same height and vertical position as its row siblings (28.6mm).
- **Dog-eared page** (`Optimized Rubric`): a generated document; folded ear 7pt with a `#e6e6e6` triangle.
- **Dashed card** (`Coding Agent`): an external actor. White fill, `stroke: (paint: ink, thickness: 0.7pt, dash: "dashed")`, same radius and padding as other cards.
- Every artifact card places its title at `card-pad = 6pt` from the top, matching the workflow cards.

```typst
#let page-shape(width: 36mm, height: 28.6mm, body) = box(width: width, height: height, {
  let ear = 7pt
  place(polygon(fill: white, stroke: 0.8pt + ink,
    (0pt, 0pt), (width - ear, 0pt), (width, ear), (width, height), (0pt, height)))
  place(dx: width - ear, polygon(fill: rgb("#e6e6e6"), stroke: 0.8pt + ink,
    (0pt, 0pt), (ear, ear), (0pt, ear)))
  place(dx: 5pt, dy: card-pad, box(width: width - 10pt, body))
})
```

### Wordmark in the empty corner

A figure's lower-left is usually empty because only the model column reaches the bottom row. Put a lockup there only if it can be anchored to real geometry measured from the render: an invisible box from the content's left margin to a card border for the width, and level with a visible card edge for the top. Never push the diagram to make room.

```typst
#let wordmark = block(width: lockup-w, above: 0pt, below: 0pt, stack(spacing: 13.5pt,
  text(font: lockup-mono, size: 33pt, fill: ink)[MOOSe],
  text(font: lockup-mono, size: 13pt, fill: rgb("#333333"))[#acronym("M", "ulti-") ...]))
#context {
  let size = measure(figure-body)
  box(width: size.width, height: size.height, {
    place(top + left, figure-body)
    place(top + left, dy: 270.4pt, wordmark)
  })
}
```

- Headword in a mono face *different from the commands font* (PT Mono over Menlo), non-italic; expansion 13pt with only the letters that spell the acronym underlined (`#let acronym(letter, rest) = [#underline(offset: 2.4pt, stroke: 0.85pt + ink)[#letter]#rest]`).
- `box(measure(figure-body))` pins the page: the placed wordmark can never resize the canvas.
- The text must stay extractable: `pdftotext` should print both lines.

### Arrow grammar

| Purpose | Stroke | Example |
|---|---|---|
| Workflow progression, step to step | 2.4pt `flow-c`, `mark-scale: 40%` | `edge(<cfg>, <opt>, "-|>", stroke: 2.4pt + flow-c, mark-scale: 40%)` |
| Artifact load/store, commands, requests | 0.8pt `link-c` (default `mark-scale: 70%`) | `edge(<rubric>, (<infer>, "|-", <rubric>), <infer>, "-|>", ...)` |
| Two-way requests (step to model pool) | 0.8pt `link-c`, `"<|-|>"` | `edge(..., "<|-|>", snap-to: (<opt>, none), ...)` |

- **Right angles only:** `|-`, `-|`, and multi-waypoint lists; corner rounding comes from `edge-corner-radius: 4pt`. Never add a diagonal.
- **Labels are single words:** `label: lbl[commands]`, `lbl[save]`, `lbl[load]`, `lbl[select]`, `lbl[requests]`. Lowercase, muted 7pt, `label-side: right` and `label-pos` to keep clear of lines and boxes.
- **Tips stay clear of text:** measure how far from the anchor the title sits and stop above it (`#let req-end = 17.4mm`), leaving roughly 1mm.
- **Do not trust boundary snapping for short connectors.** A snapped path ends *inside* the shape: one `save` arrow ran 57.4pt and penetrated 9pt into both Optimize and the folder. Use explicit endpoints (`edge((rel: (41.7pt, -45.5pt), to: <opt>), (rel: (-39pt, 45.4pt), to: <store>), "-|>", ...)`) or measure the drawn length against the visible gap.
- **Same relation, same weight:** draw the upward loop arrow with `rotate(90deg, reflow: true, text(size: 7pt)[→])` so it matches its horizontal twin instead of using a lighter Unicode arrow.
- **Shared bus for parallel requests:** several steps drop to one horizontal bus that enters the pool from the top; every request edge ends at the same `req-end` point.

## Before calling it done

Run `scripts/verify.py <file.typ>` (see [checks](#checks) for the full catalog and for the `--against` diff):

- [ ] **Canvas unchanged.** `Page size` in the PDF equals the previous commit's; a `page(width: auto)` figure can silently grow when a card widens and rescale everything in the paper.
- [ ] **Nothing overflows.** Each card's content ends above its inner bottom edge (`step-h - 12pt`); pills and stacks stay inside their parent; no text crosses a border. Ink margins around the page are all ≥ the page margin.
- [ ] **Only intended pixels changed.** `verify.py --against old.png` shows a changed bounding box that matches the boxes you edited.
- [ ] **Palette is consistent.** One hue per category, counts match the number of boxes of that category, and stale colors from a reverted theme have zero pixels.
- [ ] **Mono is earned.** Only commands and file artifacts are monospace; every file name pill carries `artifact: true`.
- [ ] **Arrows read.** Every arrow has a label of one word; tips stop short of text; no path enters a shape.
- [ ] **Texture is semantic.** Either no dotted fills anywhere, or every box of one role is dotted and no other box is.
- [ ] **Rendered and inspected.** Open the 400 ppi PNG; check at 100% and mentally at the printed size of the paper figure.


---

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


---

# Checks

Every failure below happened while perfecting a system-demo Figure 1. The fix is easy once the defect is measured; the hard part is noticing it. Run these checks after every edit, not just at the end.

## Run the verifier

```bash
conda run -n ai-learning-gems python3 \
  .agents/skills/openai-architecture-diagram/scripts/verify.py figures/architecture.typ
```

It compiles `<file>.typ` to a temp PDF and a 400 ppi PNG and prints:

- **Page** — PDF page size in pt and PNG size in px. Compare with the last commit: with `page(width: auto)` any card-width change can resize the whole canvas and silently rescale the figure in the paper.
- **Ink bounds** — bounding box of non-white pixels and the four margins. Step badges intentionally straddle the card corner and protrude ~3.3pt beyond the text column, so the reference figure reports a minimum margin of 4.68pt; that is expected. A margin under 1pt is flagged as clipped content, under 4pt as a warning.
- **Lint** — static checks on the source: file-name pills that lack `artifact: true`, single-line `command(...)` strings over 22 characters (about 84pt at 6.6pt mono — measure before trusting it in a card), a `dots()` texture helper left defined but unused, and `page(width: auto)` (a reminder to compare page size). It also prints the tint-use counts as a quick palette audit.
- **Diff** — pass `--against previous.png` to get the bounding box of changed pixels; the box must cover only the boxes you edited.

## Recipes

### Read text positions from the PDF

Anchoring one thing to another (wordmark to a card edge, arrow tip to a title) starts with exact coordinates of the text:

```bash
pdftotext -bbox figures/architecture.pdf - | rg 'Parallel|Task|MOOSe'
# <word xMin="349.155" yMin="255.802" xMax="381.123" yMax="266.530">Parallel</word>
```

`yMin=255.802` is the top of `Parallel LM Gateway`; `Task` starts at `yMin=282.289`, while the Task Model card's border row is at `y=278.0`. Match a text edge, not the border, when the instruction says "level with the text".

### Scan the render for borders, ink bands and overflow

```python
import subprocess
W, H = map(int, subprocess.run(["magick", "identify", "-format", "%w %h", "fig.png"],
                               capture_output=True, text=True).stdout.split())
S = W / 597.102  # px per pt: PNG width / PDF page width in pt
gray = subprocess.run(["magick", "fig.png", "-colorspace", "gray", "-depth", "8", "gray:-"],
                      capture_output=True).stdout

# Content bottom inside a card: last y with ink in the card's x-range
def ink_bottom(x0, x1):
    for yi in range(int(97 * S), int(10 * S), -1):
        for xi in range(int(x0 * S), int(x1 * S), 2):
            if gray[yi * W + xi] < 150:
                return yi / S
```

Use it to compare a card's content bottom with its inner floor (`step-h - 12pt = 78.99pt` below content top, border at `99.0pt` from the page top). Same loop with `> 150 dark pixels in a row` finds card borders and the top edge of a card; `min/max of dark pixels` in a region gives the ink bounding box.

### Ask Typst for measured sizes

`measure` needs a `context`. Put the helpers at the top of a temp file, then append a `metadata` probe and read it with `typst eval`:

```typst
#context {
  let pt(x) = calc.round(measure(x).height / 1pt, digits: 2)
  [#metadata("pill=" + str(pt(pill([unseen inputs])))) <probe>]
}
```

```bash
conda run -n ai-learning-gems typst eval 'query(<probe>).map(it => it.value)' --in probe.typ
```

Use this for text widths (`command` 155.0pt vs card inner 135.5pt), `wordmark` size (210.89 × 26.47pt), and stack heights. Wrap an `assert(measure(inner).height <= card_h - 12pt)` around card content while tuning so overflow fails loudly at compile time.

### Prove what changed and what did not

```bash
# 1. Page size: must equal the previous commit unless the change was deliberate
pdfinfo old/architecture.pdf | rg 'Page size'
pdfinfo new/architecture.pdf | rg 'Page size'

# 2. Pixel diff: changed bounding box, plus a per-region count
magick old/architecture.png new/architecture.png -compose difference -composite \
  -colorspace gray -threshold 8% -trim info:
```

A colour-by-colour pixel count confirms a palette switch: count how many pixels equal each old/new fill (`#dbe7fa` → 0 after the revision). Sampling 20×20 px inside a pill returns one flat color if the fill is solid, or two if a dot texture leaked back in.

### Inspect crops, not only the full figure

Full-width renders hide detail at chat size. Crop the changed region at 400 ppi and look at it at 1:1: `magick architecture.png -crop 1500x640+560+30 +repage crop.png`. Text is only 6.6pt; the crop is where misalignment and collisions become obvious.

## Failure catalog

| Symptom | Cause | Check | Fix |
|---|---|---|---|
| Whole figure rescales after a box gets wider | `page(width: auto)` re-measures; Optimize 54→57mm moved the canvas 597.102 → 605.606pt | `pdfinfo` before/after; re-derive every hard-coded offset | Accept the new canvas and re-anchor absolute placements (wordmark `lockup-w` from Select border), or pin the width if the scale must not move |
| Content crosses a card's bottom border | body taller than `step-h - 12pt` (Select plot 15mm → content to 100.27pt vs border 99.0pt; Optimize grid → 95.9pt vs 93.0pt inner floor; wordmark → 347.78pt vs 345.9pt bottom) | `ink_bottom` scan; or `assert(measure(...).height <= ...)` inside the source | Reduce the plot height (20.8 × 12mm), zero the step `gap` and row gutter, tighten the wordmark's stack spacing; re-run the scan |
| A CLI command overflows its card | One-line command at 6.6pt mono is 155pt wide; 52mm card gives 135.5pt inner | Measure `command(...)` width; compare with `width - 12pt` | Two-line `command-2` at the same 6.6pt type; never shrink the font or wrap mid-word |
| Number badge drifts off the card corner | Inner `box` shrinks to content width, so centered headings shift and the badge follows the box | Compare the badge position across cards after editing a label | Inner box is always `width: card_w - 12pt, height: step_h - 12pt`, content `align(top, ...)` |
| `×K` touches a neighbouring sub-box | Stack box is only card-size; the `×K` sits in the overhang at `(w - 1pt, -6pt)` | Crop the stack corner | Stack container `(w + 6pt, h + 6pt)` with explicit `place`, add stack/box spacing |
| Arrowhead lands on a title | Endpoint measured from the node centre, title sits higher | `pdftotext -bbox` top of the title | Stop earlier: `req-end = 17.4mm`, leaving ~1mm above `Parallel LM Gateway` |
| Short connector runs through both shapes | Boundary snapping puts each end 9pt inside the node: `save` arrow 57.4pt for a 40.3pt gap | Measure the drawn vertical's y-extent | Explicit relative endpoints across the gap only; check the length equals the visible gap (and x matches any arrow it should align with: 249.3 vs 249.5pt) |
| Two parallel arrows have different weights | Unicode `↑` is thinner than `→` | Look at 400 ppi crop | `rotate(90deg, reflow: true, text(size: 7pt)[→])` |
| Two categories share one hue (blue rubric AND blue result cards; violet backend AND violet agent file) | Tint assigned per box instead of per category | List each `tint:` in the source; count pixels per fill | One hue per category; use a companion shade only within one category (violet / violet-pale); give results their own ramp |
| A reverted colour is still on screen | Old tint left in another helper (e.g. a chip stroke or card border) | Pixel count of the old fill must be 0; `rg` the hex and tint name | Change every consumer (stroke, border, chart lines), not only the pills |
| Dotted texture appears on artifacts or disappears from loop steps | Texture added as decoration or removed in bulk | Sample the inside of a pill: one flat colour = solid, two = dotted | Use texture only for one semantic role; delete the `dots()` helper entirely when unused; never leave a half-applied texture |
| Label in monospace that is not an artifact/command | `artifact: true` omitted, or mono set directly | `verify.py` lint: file-like pills need `artifact: true` | Only `*.yml` / `*.md` / CLI commands are mono; conceptual labels stay sans |
| Long text wraps and pushes other things | Text wraps inside a fixed box (13pt expansion in a 294pt box wraps to two lines) | `pdftotext -bbox` word positions; render crop | Choose type size/box width deliberately (two lines is fine if intended; otherwise resize) |
| Stale PDF/PNG in review | Build not rerun after a commit | Compare `stat` timestamps of source vs artefact | Rebuild, re-render, re-run the verifier before sharing |
