---
name: visualization-rules
description: Choose, design, and inspect technical figures for an assigned explanation. Use for source figures, annotated diagrams, plots, visual accessibility, and teaching with figures. A main agent or a figure worker can read this shared guide.
---

# Visualization rules

Use this guide in any assigned figure task. In chapter workflows, apply it during figure selection, creation, and review.

Start from the question the learner should be able to answer by examining the figure.

---

## Opening scene and technical overview

A new full chapter requires an illustration near the start of `Motivating example` unless the user explicitly opts out. For a human situation, show the person doing the activity, what they can see and the decision or action that follows. Ask the worker to identify the visible detail that makes that action understandable. A documentary photograph can show the activity while the prose supplies the fictional incident. If a form or interface also helps, it can accompany the scene as a detail. Use an object alone as the main image when the activity and its consequence are clearer that way. Keep technical diagrams and plots in the overview after their concepts have been introduced.

Prefer generating a suitable illustration when that capability is available. A licensed photograph can serve the same teaching purpose. When generation is unavailable or unsuitable, look for an original on a service such as Flickr or Wikimedia Commons. For a sourced asset, open its own source page, identify the creator and any supplied title, verify that the stated reuse terms cover the intended display and edits, and return the original source, license or other permission, required credit and changes made. Link the license when available. For a generated illustration, identify it as generated and record its provenance, including any source inputs needing attribution. Return the local file, proposed caption and alt text. Keep the credit with the chapter. When the pictured subject is illustrative, say so if the caption could imply it depicts an actual participant or event.

If a restricted network lookup fails, use the harness’s permitted network-access route and retry before declaring sourcing unavailable. Honor a denied request. If a catalog is reachable but busy or gives poor matches, try a different query, a collection category or another suitable archive. If acquisition fails, try the other available sourcing or generation route. Record what was actually tried and whether the limitation was access, suitability or rights. When accepting a fallback for a failed photo search, the writer checks the recorded lookup and permitted retry or denial. A DNS error before that retry establishes only what happened on the first connection.

The main writer opens the actual image in the rendered motivating subsection at reading size. Identify the activity and the visible detail that helps the learner understand why someone needs the answer. Compare the caption and alt text with what is actually shown. The surrounding prose must also establish the situation. Verify the published credit against the source record and identify the accepted asset bytes in the writing run so a later replacement can be detected. If the image fails this check, revise the brief or obtain another asset. Record an explicit user opt-out, or carry an unavailable, unsuitable or unlicensed image as an open requirement at handoff.

## Briefing a figure worker

For the assigned reader task, identify what the picture alone establishes at reading size and what the prose must still supply before the reader can act. Put a necessary label or spatial relation in the figure when it can show that relation more clearly. Keep the person's goal and any invisible condition in the prose. Check them together where the learner first uses the image.

Give the worker this skill path, the learning question and reader prerequisites, the selected running example and fixed inputs, the section brief, the passage immediately before and after the figure, and the exact source passages or data. Include the figure's job, units, notation, established colors, and the label or comparison the learner should notice. Supply paths the worker can actually open. An inherited conversation may help; check that the worker has the required inputs even when the harness supports inheritance.

Ask the worker to describe what the reader can infer from the figure and return the editable source, render, verified inputs, and any uncertain mapping. Have the main writer inspect the render at reading size alongside its surrounding prose and check labels, scope, and the decision it supports. Use `fletcher-diagram` for drawing diagrams and the plotting instructions below for data figures.

For an authored figure, supply stable category names and the chapter’s existing category-to-color assignments. If final colors are still open, retain the category names in the editable figure source for the editor. Ask which labels a reader encounters for the first time in the figure. Verify that the preceding words or caption teach what those labels mean before the reader needs them. Check that a bound, estimate or observation is labeled as such, and trace the path from the starting object to the stated outcome. Scope a partial-system diagram explicitly when other steps affect that outcome.

### Worker inputs and return

Assign one figure and one reader question per invocation. State whether the worker should reproduce a sourced figure, plot supplied data, or draw a specified relationship. Send the exact passage, data or verified source location, axis units and denominators, required labels, output paths, and elements to preserve. Where a choice changes the interpretation (for example, separate groups versus pooled counts), the main writer supplies that choice. If a required decision or input is missing, return the gap before drawing the dependent part.

Return the figure ID, editable-source path, render path and format, mapping of inputs to marks or nodes, caption and attribution, and the result of the assigned visual check. State what could not be verified at reading size. The worker’s status is distinct from the writer's acceptance. The main writer compares the returned labels, values and arrow directions with the original evidence and checks what the learner can infer from the surrounding text. A renderer exit code establishes only that rendering succeeded.

## Visual Priority Order (CRITICAL)

**For technical concept figures, follow this order. Use the opening-scene procedure above for the human situation.**

1. **Source images from downloaded papers** — Check the TEXTBOOK-PLAN.md Source Image Catalog FIRST. These are canonical, authoritative figures that readers expect to see. Copy them to `{Chapter}/images/` and embed.
2. **Typst/Fletcher diagrams** — for new concept maps, flowcharts, and structural diagrams. Apply `fletcher-diagram`.
3. **Python/hvplot (bokeh backend)** — for data visualizations, distributions, function plots, and ANY visual that must be numerically accurate.
4. **Web downloads** — for images not in .cache/sources/ (search and download during writing).
5. **Generated conceptual illustration** — use only when interpreting it helps answer the learner’s question and the illustration requires no quantitative or technical fidelity. Omit purely decorative art.

> **NEVER use `generate_image` for plots, charts, graphs, reliability diagrams, bar charts, heatmaps, confusion matrices, or ANY visual that needs to display accurate data.**
>
> LLM image generation tools (e.g. Gemini Imagen, DALL-E) produce visually plausible but **factually incorrect** data in plots. The numbers, axis labels, bar heights, curve shapes, and data points will look reasonable but will be WRONG. This is unacceptable in a textbook.
>
> **For any visual that contains numerical data, use one of these instead:**
> - **Source images from papers** — always preferred for canonical results (copy from `.cache/sources/`)
> - **Python code** — generate the plot programmatically with `hvplot` (bokeh backend) or `matplotlib` directly, using real data or carefully constructed synthetic data
> - **Web download** — find the original published figure online and download it
>
> The ONLY acceptable use of `generate_image` is for conceptual illustrations with a specific teaching purpose and no numerical data.

### Choosing the Right Visualization Approach

| Type of Visual | Approach |
|---|---|
| **Canonical figures from papers** (architecture diagrams, attention maps, scaling plots) | **Copy from `.cache/sources/` — see Source Image Catalog** |
| **Data plots** (distributions, functions, comparisons) | **Generate with code (hvplot with bokeh backend) — NEVER use `generate_image`** |
| **Reproducing a paper's plot** (when source image unavailable or low-res) | **Write Python code to recreate it from the paper's reported numbers** |
| **Simple concept maps** (flowcharts, relationships) | Generate with Typst/Fletcher |
| **Mathematical diagrams** (geometric, annotated) | Use Typst/Fletcher for new diagrams |
| **Complex images NOT in sources** (rare) | **Download from web** |
| **Conceptual illustration with a teaching purpose** (no numerical data) | `generate_image` (ONLY case where this is acceptable) |

---

## Source Images (From Downloaded Papers — PREFERRED)

1. Check the TEXTBOOK-PLAN.md **Source Image Catalog** for images assigned to this section
2. **CRITICAL: Always convert from PDF, never just copy the PNG.** arXiv source PNGs are frequently low-resolution thumbnails (e.g., 586x288px) or blank white placeholders. Even when a PNG exists and looks non-empty, it is almost always a low-DPI version of the PDF. The PDF is the authoritative source.
   ```bash
   mkdir -p "{Chapter}/images"
   pdf_source=".cache/sources/arxiv-XXXX/figures/figure.pdf"
   png_source=".cache/sources/arxiv-XXXX/figures/figure.png"
   dest="{Chapter}/images/descriptive-name.png"
   if [ -f "$pdf_source" ]; then
     magick -density 400 "$pdf_source" -flatten -trim +repage "$dest"
   elif [ -f "$png_source" ]; then
     cp "$png_source" "$dest"
     echo "WARNING: No PDF found, copied PNG directly. Verify resolution."
   fi
   ```
   **Why?** LaTeX `\includegraphics{figures/teaser}` picks the PDF (vector, full resolution). PNGs in arXiv sources are low-res fallbacks. Copying the PNG gives a thumbnail (e.g., 586x288); converting the PDF at 400 DPI gives a crisp figure (e.g., 2412x1161). macOS `sips` CANNOT rasterize vector PDFs. Always use ImageMagick (`brew install imagemagick ghostscript`).
3. Name descriptively: `vit-architecture.png`, `dino-attention-maps.png`, `scaling-vs-data.png`
4. Embed with caption and attribution:
   ```markdown
   ![Caption describing the figure. Source: Author et al. (Year), Figure N.]([Topic Name]/images/descriptive-name.png){#fig-label}
   ```
5. **CRITICAL:** Always attribute the source in the caption. Use the format: `Source: Author et al. (Year), Figure N.`
6. **CRITICAL:** Do NOT add explicit `width` tags to images (e.g. `width="60%"`, `width="95%"`). Omit the width entirely and let Quarto's global defaults handle the image sizing.
7. **CRITICAL — image path resolution:** Quarto resolves ALL paths (images, includes) relative to the **index file location**, NOT relative to the section file. Since section files live inside `[Topic Name]/` but the index file is one level up, image paths in section files MUST be prefixed with the folder name: `[Topic Name]/images/filename.png`, NOT `images/filename.png`. If you use bare `images/filename.png`, Quarto will look for the image next to the index file (wrong) instead of inside the chapter folder (correct), resulting in 404 errors.

---

## Web Downloads (Canonical/Complex Images NOT in Sources)

1. Search the web for the best version of the image
2. Download to the chapter's `images/` subfolder
3. Name descriptively: `transformer-architecture.png`, `attention-mechanism.png`
4. Reference in markdown: `![Caption. Image Source: URL]([Topic Name]/images/filename.png){#fig-label}`
5. **CRITICAL:** Do NOT add explicit `width` tags to images (e.g. `width="60%"`, `width="95%"`). Omit the width entirely and let Quarto's global defaults handle the image sizing.
6. **CRITICAL — image path resolution:** Same rule as source images: paths must be relative to the **index file**, not the section file. Use `[Topic Name]/images/filename.png`, not `images/filename.png`.

---

## New diagrams: Typst/Fletcher

Apply [fletcher-diagram](../fletcher-diagram/SKILL.md) for new concept maps, flowcharts, and structural or mathematical diagrams. Keep editable `.typ` source and the requested render in the chapter's image folder. Compile with the project environment, inspect the result, and embed it using a path relative to the chapter index.

Use named nodes, deliberate arrow routes, readable labels, and consistent semantic colors. Follow the maintained Fletcher examples and version. The OpenAI architecture style is optional when explicitly requested.

If a Fletcher diagram fails to compile, diagnose the error and report any unresolved dependency or rendering problem.

---

## Standalone Matplotlib plots

Create writable `.cache/matplotlib/` and `.cache/tmp/` directories in the working checkout. Set `MPLCONFIGDIR` and `TMPDIR` to their absolute paths for each plot and verification command, before importing Matplotlib. If Matplotlib reports a fallback cache, fix the directory settings and rerun the affected check.

## Plots (hvplot with Bokeh Backend)

> **CRITICAL: hvplot + bokeh + Quarto requires a TWO-CELL pattern.**
>
> Each intermediate hvplot operation creates a separate output. Quarto captures ALL of them as sub-figures. **You MUST split into two cells:**
>
> 1. **Cell 1** (`#| output: false`): All imports, computation, and hvplot object construction
> 2. **Cell 2** (`#| echo: false` + `#| label` + `#| fig-cap`): Uses `bokeh.io.output_notebook()` + `bokeh.io.show(hv.render(...))` to produce exactly ONE unified output

**Additional rules:**
- Use **bokeh param names** in hvplot calls: `line_width` (not `linewidth`), `line_dash` (not `linestyle`), `size` for scatter (not `s`)
- `width` and `height` work directly with bokeh (unlike matplotlib which ignores them)

**Three layers of plot options (critical distinction):**

| Layer | How to apply | What goes here |
|---|---|---|
| **`hvplot_opts`** | `df.hvplot.line(**hvplot_opts, ...)` | `width`, `height`, `grid`, `xlabel`, `ylabel`, `title`, `rot`, `color`, `line_width`, `line_dash`, `size` |
| **`hv_opts`** | `.opts(**hv_opts)` chained after hvplot call | `show_grid`, `show_legend`, `gridstyle`, `active_tools`, `toolbar`, `fontsize` |
| **`backend_opts`** (rare) | `.opts(backend_opts={...})` | Raw bokeh model properties like `'xgrid.grid_line_alpha': 0.5` |

**Correct pattern:**

````
```{python}
#| output: false
#| error: true
#| warning: false
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import hvplot.pandas
import holoviews as hv
hv.extension('bokeh')

hvplot_opts = dict(width=700, height=450, grid=True)
hv_opts = dict(
    show_grid=True,
    default_tools=['hover', 'save', 'pan', 'box_zoom', 'reset', 'wheel_zoom'],
    active_tools=['pan'],
)

x = np.linspace(-5, 5, 200)
df = pd.DataFrame({'x': x, 'ReLU': np.maximum(0, x), 'Sigmoid': 1/(1+np.exp(-x))})
df_melted = df.melt(id_vars=['x'], var_name='Function', value_name='f(x)')
final_plot = df_melted.hvplot.line(
    x='x', y='f(x)', by='Function',
    **hvplot_opts,
    line_width=2,
).opts(**hv_opts)
```

```{python}
#| label: fig-activation
#| fig-cap: "Activation functions comparison"
#| echo: false
#| warning: false
from bokeh.io import output_notebook, show
import holoviews as hv
output_notebook(hide_banner=True)
show(hv.render(final_plot, backend='bokeh'))
```
````

---

## Visual Design Rules (Mayer's Principles)

- Integrate labels directly INTO the visual — no separate legends
- Place visuals immediately adjacent to related text
- Use arrows and annotations to guide attention
- Keep visuals simple
- No decorative images that do not aid understanding
