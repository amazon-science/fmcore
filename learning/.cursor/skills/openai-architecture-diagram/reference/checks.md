# Checks

Every failure below happened while perfecting a system-demo Figure 1. The fix is easy once the defect is measured; the hard part is noticing it. Run these checks after every edit, not just at the end.

## Run the verifier

```bash
conda run -n ai-learning-gems python3 \
  .cursor/skills/openai-architecture-diagram/scripts/verify.py figures/architecture.typ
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
