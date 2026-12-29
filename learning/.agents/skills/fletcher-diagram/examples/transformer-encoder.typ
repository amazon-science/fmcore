// A post-norm Transformer encoder block, split into two columns.
// Layout adapted from https://fletcher-package.github.io/gallery/ml-architecture.html.
#import "@preview/fletcher:0.6.0" as fletcher: diagram, node, edge, cetz
#set page(width: auto, height: auto, margin: 16pt, fill: white)
#set text(font: ("Arial", "DejaVu Sans", "Libertinus Serif"), size: 10pt)

#let block(pos, body, name, tint: blue, ..opts) = node(
  pos, align(center, body), name,
  width: 28mm, corner-radius: 5pt,
  fill: tint.lighten(78%), stroke: 1pt + tint.darken(28%),
  ..opts,
)

#let solid-arrows = cetz.draw.set-style(fletcher-marks: (
  ">": (inherit: "solid", rev: false),
))

#diagram(
  spacing: (17pt, 15pt),
  edge-stroke: 1pt + rgb("#334155"),
  edge-corner-radius: 5pt,
  mark-scale: 70%,
  solid-arrows,

  block((0, 4), [Token states], <input>, tint: red, shape: "house",
    angle: 30deg, width: auto),
  block((0, 3), [Multi-head\ self-attention], <mha>, tint: orange),
  block((0, 2), [Add & Norm], <norm1>, tint: yellow, shape: "hexagon"),
  block((2, 2), [Feed-forward], <ffn>, tint: blue),
  block((2, 1), [Add & Norm], <norm2>, tint: yellow, shape: "hexagon"),
  block((2, 0), [Output states], <output>, tint: green),

  edge(<input>, <mha>, "->"),
  edge(<mha>, <norm1>, "->"),
  edge(<norm1>, <ffn>, "->"),
  edge(<ffn>, <norm2>, "->"),
  edge(<norm2>, <output>, "->"),
  // Route residuals around the compute blocks; each lands on its own norm.
  edge(<input>, (-0.75, 4), (-0.75, 2), <norm1>, "-->"),
  edge(<norm1>, (0, 1), <norm2>, "-->"),
)
