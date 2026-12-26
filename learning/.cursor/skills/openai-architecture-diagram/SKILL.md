---
name: openai-architecture-diagram
description: Creates clean OpenAI-style system architecture figures with Typst and Fletcher: numbered workflow cards, tinted artifact pills, dashed agent cards, folder and page shapes, staggered xK stacks, probability bars, labelled orthogonal arrows, and a wordmark. Use when asked for a system overview diagram, architecture figure, or paper Figure 1 in this Typst/Fletcher style.
disable-model-invocation: true
---

# OpenAI-style architecture diagrams

Build one self-contained Typst/Fletcher figure that tells a system's story in three horizontal rows: numbered workflow steps (row 0), the artifacts they read and write (row 1), and the model calls behind them (row 2). The aesthetic is a calm, literal diagram: white cards with ink outlines, pale fills that mean a category, monospace used only for commands and file names, and arrows that say what they carry.

## Start here

- [Component kit](examples/kit.typ) ([preview](examples/kit.png)): every helper and shape from a finished paper figure on one sheet. Copy the definitions you need from it rather than inventing new ones.
- [Styling rules](reference/styling.md): type scale, palette, shape and spacing specifications, arrow grammar, wordmark.
- [Checks](reference/checks.md): the failures this style keeps producing, the symptom for each, and the exact command to catch it.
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

Run `scripts/verify.py <file.typ>` (see [checks](reference/checks.md) for the full catalog and for the `--against` diff):

- [ ] **Canvas unchanged.** `Page size` in the PDF equals the previous commit's; a `page(width: auto)` figure can silently grow when a card widens and rescale everything in the paper.
- [ ] **Nothing overflows.** Each card's content ends above its inner bottom edge (`step-h - 12pt`); pills and stacks stay inside their parent; no text crosses a border. Ink margins around the page are all ≥ the page margin.
- [ ] **Only intended pixels changed.** `verify.py --against old.png` shows a changed bounding box that matches the boxes you edited.
- [ ] **Palette is consistent.** One hue per category, counts match the number of boxes of that category, and stale colors from a reverted theme have zero pixels.
- [ ] **Mono is earned.** Only commands and file artifacts are monospace; every file name pill carries `artifact: true`.
- [ ] **Arrows read.** Every arrow has a label of one word; tips stop short of text; no path enters a shape.
- [ ] **Texture is semantic.** Either no dotted fills anywhere, or every box of one role is dotted and no other box is.
- [ ] **Rendered and inspected.** Open the 400 ppi PNG; check at 100% and mentally at the printed size of the paper figure.
