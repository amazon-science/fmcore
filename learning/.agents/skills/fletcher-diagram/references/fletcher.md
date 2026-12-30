# Fletcher syntax used by this skill

The operator example uses Fletcher `0.6.0` and requires Typst `0.15.0` or newer.

## Standalone source

```typst
#import "@preview/fletcher:0.6.0" as fletcher: diagram, node, edge
#set page(width: auto, height: auto, margin: 5mm, fill: white)
#set text(font: "New Computer Modern", size: 10pt)
```

Import the public functions you need explicitly. Avoid importing everything.
The font above supports mathematical text and is used in Fletcher's ML example.
Compile and inspect any different font requested by the user.

## Boxes and positions

```typst
node((0, 0), [Input], name: <input>)
node((1, 0), [Operator], name: <operator>)
```

Coordinates without units describe columns and rows. By default, increasing the
first coordinate moves right; increasing the second moves down.
Fletcher sizes the grid from the nodes and spacing. These are not pixels.

Use the diagram settings to control the default appearance:

```typst
#diagram(
  spacing: (10mm, 8mm),
  node-shape: rect,
  node-stroke: 0.8pt,
  node-fill: white,
  node-corner-radius: 3pt,
  edge-stroke: 0.8pt,
  edge-corner-radius: 3pt,
  node((0, 0), [Input], name: <input>),
  node((1, 0), [Operator], name: <operator>),
  edge(<input>, <operator>, "-|>"),
)
```

Use `[Text]` for content and `$x$` for mathematical notation. A label can mix both,
such as `[Input \ $x$]`. Set `width`, `height`, `inset`, `fill`, or `stroke` on a
node when the diagram needs an exception to the defaults.

## Arrows

Named endpoints keep a connection readable when positions change:

```typst
edge(<input>, <operator>, "-|>")
edge(<input.east>, <operator.west>, "-|>")
```

Node names are Typst labels such as `<input>`, rather than strings.
Anchors such as `.east`, `.west`, `.north`, and `.south` choose attachment points.
Explicit anchors should be used deliberately; they do not change the grid.

For a labeled arrow, use content or math:

```typst
edge(<input>, <operator>, [activations], "-|>", label-pos: 0.5)
```

Do not pass an ordinary string as the label's positional argument; Fletcher
uses strings for arrow marks and routing shorthands. Use `label:` explicitly
if a string label is needed.

For an arc, use `bend: 25deg`. For a route through several points, pass explicit
vertices. Relative shorthands such as `"r,u,r"` describe successive steps.
The bundled example demonstrates branches with corners and a bypass route.

Only the first and last vertices automatically attach to nodes. Intermediate
vertices are routing points. Inspect routes for intersections with boxes and
labels.

## Groups

Use an enclosing node to draw a group around named nodes:

```typst
node(
  enclose: (<branch-a>, <branch-b>),
  inset: 5mm,
  stroke: (paint: luma(65%), thickness: 0.6pt, dash: "dashed"),
  fill: rgb("#f8fafc"),
  snap: false,
  layer: -1,
)
```

The enclosure grows with its contents. `snap: false` prevents arrows attaching
to the group by accident. Drawing it behind its contents avoids covering their
labels. Check the group after adding or removing operators.

See the [render commands](../SKILL.md#render) for SVG, PDF, and PNG.

## Official sources

- Fletcher repository: https://github.com/fletcher-package/fletcher
- Fletcher manual: https://github.com/fletcher-package/fletcher/blob/main/docs/manual.typ
- Fletcher ML example: https://github.com/fletcher-package/fletcher/blob/main/docs/gallery/03-ml-architecture.typ

Consult the relevant official source before using additional shapes, custom
arrowheads, direct CeTZ drawing, or advanced coordinate expressions. Do not
invent function names or options.
