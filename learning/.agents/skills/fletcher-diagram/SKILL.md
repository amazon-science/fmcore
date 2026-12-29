---
name: fletcher-diagram
description: Creates one diagram per invocation using Typst and Fletcher, with gallery-style ML architectures as the default reference for model diagrams.
disable-model-invocation: true
---

# Create one Fletcher diagram

Create exactly one diagram for the subject given with `/fletcher-diagram`. If no subject is given, ask what the diagram should show. Produce an editable `.typ` source and one render: PNG for a Markdown document headed to Google Docs, SVG otherwise, unless the user requests a different format. When asked to prepare the whole document for Google Docs, provide an upload-ready `.docx` using the workflow below. Use Fletcher for new textbook diagrams. Preserve existing D2 diagrams unless the user requests their conversion.

## Start with a runnable example

- Transformer encoder ([source](examples/transformer-encoder.typ), [preview](examples/transformer-encoder.png)): two stacks of color-coded blocks, a shaped input, hexagonal Add & Norm nodes, and dashed residual paths. Start here for figures like the [Fletcher ML architecture gallery example](https://fletcher-package.github.io/gallery/ml-architecture.html).
- Attention inputs ([source](examples/attention-inputs.typ), [preview](examples/attention-inputs.png)): three labeled projections with distinct arrows into one operator. Start here for fan-out and fan-in.

## Compile

From the repository root, using `ai-learning-gems`:

```bash
mkdir -p .cache/figures
conda run -n ai-learning-gems typst --version
conda run -n ai-learning-gems typst compile \
  .agents/skills/fletcher-diagram/examples/transformer-encoder.typ \
  .cache/figures/transformer-encoder.svg
```

[Fletcher 0.6.0](https://typst.app/universe/package/fletcher/) requires Typst 0.15.0 or newer. The examples pin the import to `@preview/fletcher:0.6.0`; do not mix in API snippets written for 0.5.x.

If bootstrapping the environment on another machine, install the compiler and set the environment-local package cache:

```bash
conda install -n ai-learning-gems -c conda-forge typst=0.15.1
conda env config vars set -n ai-learning-gems \
  "TYPST_PACKAGE_CACHE_PATH=$(conda info --base)/envs/ai-learning-gems/share/typst/packages"
```

Fletcher is a Typst package, not a separate CLI or Conda package. The first compile downloads Fletcher and its dependencies into that cache. Use `conda run -n ai-learning-gems` or reactivate the environment after changing the cache setting.

## Draw a gallery-style architecture

1. Write down the blocks in execution order and list the skip paths separately. In the gallery style, the input is at the bottom: use larger row numbers for earlier blocks. Draw a second column if one stack becomes too tall.
2. Create one `block(...)` wrapper around `node(...)` for shared widths, padding, rounded corners, and text alignment. Let node roles determine the tint and shape: use a house for input, a hexagon for Add & Norm, and rounded rectangles for compute. Repeat the same styling when the same kind of block repeats.
3. Give every important node a Typst label such as `<mha>`. Use explicit `edge(<input>, <mha>, "->")` calls so changing node order in the source does not rewire the diagram.
4. Use solid arrows for the main path and dashed arrows for residuals. Route residuals through explicit grid waypoints outside compute nodes. Land each residual at its own addition node, not at the operation it bypasses.
5. For parallel arrows into one block, use distinct target offsets such as `(to: <attention>, rel: (-16mm, 0pt))`. Use `spacing: (horizontal, vertical)` to open up busy routes, `edge-corner-radius` for bends, and `mark-scale` to keep heads proportional to the blocks.
6. Compile to the target format and open the render. Follow each solid path and each dashed path from source to tip; check for overlapped labels, ambiguous crossings, and tips that do not touch their intended blocks. Export PDF by using a `.pdf` output path when the target needs PDF.

## Import Markdown with a Fletcher diagram into Google Docs

Upload a `.docx` rather than the raw `.md`. Google Docs' Markdown importer may drop local image links or show base64 images as broken. [Google Drive can open and convert Word files](https://support.google.com/drive/answer/9406611?hl=en), and the `.docx` can carry the PNG itself. No public image URL or base64 is needed.

1. From the directory containing `report.md`, render `figures/diagram.typ` to a high-resolution PNG. The command assumes `figures/` already contains the Typst source.

```bash
conda run -n ai-learning-gems typst compile --ppi 480 \
  figures/diagram.typ figures/diagram.png
```

2. In `report.md`, put the PNG where it should appear. Use a path relative to the Markdown file and replace the sample text with a description of the diagram.

```markdown
![Transformer encoder with two residual connections](figures/diagram.png)
```

3. Still in the directory containing `report.md`, run Pandoc to embed the PNG in the Word file. If Pandoc warns it could not fetch the image, fix the relative path before uploading.

```bash
pandoc --from=markdown --to=docx --resource-path=. report.md -o report.docx
unzip -l report.docx 'word/media/*'
```

4. Upload `report.docx` to Google Drive and open it with Google Docs. In the editor, choose **File → Save as Google Docs** to create a native Google Doc. Check that the diagram appears in the right place and its labels are readable at the displayed size. You do not need to upload the PNG separately.

If you already uploaded the raw Markdown, [insert the PNG manually](https://support.google.com/docs/answer/97447?hl=en) via **Insert → Image → Upload from computer**, or re-export via `.docx` to bring the images across with the text.

## Upstream reference

Use the [Fletcher repository](https://github.com/fletcher-package/fletcher) for the package source and docs. Use the [ML architecture gallery](https://fletcher-package.github.io/gallery/ml-architecture.html) for the original node styling, relative turn shorthands, and offset arrow endpoints.


## TODO

The preserved operator example was compiled and visually checked with Fletcher 0.6.0 using the current CLI. The old helper on the preserved local branch is an optional Python wrapper that renders SVG, PDF, and PNG by default. It is not required for the current CLI workflow and is not imported: doing so unchanged would add a Python compiler dependency and change output defaults. Keep the example on the preservation branch; do not downgrade Fletcher or change defaults as part of relocation.
