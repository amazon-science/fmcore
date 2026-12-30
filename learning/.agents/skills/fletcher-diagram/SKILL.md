---
name: fletcher-diagram
description: Create or revise a diagram with named operators, groups, mathematical labels, and arrows. Use for textbook concept maps, flowcharts, and directed graphs that need precise placement. Render with Typst and Fletcher and inspect the result.
---

# Fletcher diagram

Create or revise 1 diagram per invocation. Use the subject from the task. If the subject is missing, ask what the figure should show. Deliver its editable `.typ` source and an SVG by default. Use PDF or PNG when requested. Several formats of the same figure can come from the same source.

Use the [syntax guide](references/fletcher.md) for positions, labels, arrows, and groups. Start from the [operator example](examples/operators.typ) for parallel branches, a group, and a bypass connection. See its [SVG preview](examples/rendered/operators.svg).

## Environment

Run the Typst CLI from the `ai-learning-gems` conda environment. Check the compiler with `conda run -n ai-learning-gems typst --version`. Fletcher `0.6.0` requires Typst `0.15.0` or newer. Keep the import explicit in each source file:

```typst
#import "@preview/fletcher:0.6.0" as fletcher: diagram, node, edge
```

The first compile may download packages. Use the environment's Typst package cache. If a dependency cannot be loaded, report the compiler error and keep the source.

## Create or revise the diagram

1. Establish the operators, labels, connections, groups, and desired direction.
   Preserve the user's computation and arrow direction. Ask about missing
   relationships that would change the meaning.
2. Write `.typ` source. Use named nodes and a small row/column grid. Keep related
   operators aligned and use consistent sizes, borders, and text.
3. Choose explicit arrow endpoints. Route branches and bypass connections
   deliberately. Fletcher does not automatically arrange an arbitrary DAG or
   guarantee that arrows avoid every unrelated box.

When revising an existing diagram, preserve the established placement and appearance except where the requested change requires adjustments. Prefer changing coordinates, spacing, and routing to shrinking text. Use an automatically sized page with a small margin for a standalone diagram.

## Render

From the directory containing `diagram.typ`, run:

```sh
conda run -n ai-learning-gems typst compile diagram.typ diagram.svg
```

For a requested PDF, use `diagram.pdf` as the output path. For a PNG, use `conda run -n ai-learning-gems typst compile --ppi 192 diagram.typ diagram.png`. Repeat with the requested extensions when the user needs several formats. For a textbook chapter, keep the source and the requested render in its image directory.

## Inspect and deliver

Open the render at its intended display size. Trace every connection from source to arrowhead. Check the math labels, group boundaries, crossings, and spacing. Correct visible problems and render again. If your viewer needs a PNG, render a preview of the same source in the project cache.

Deliver the editable `.typ` and the requested render or renders. Say which formats you compiled and visually checked. If visual inspection was unavailable, say so.
