// Query, key, and value projections for one attention head.
#import "@preview/fletcher:0.6.0": diagram, node, edge
#set page(width: auto, height: auto, margin: 16pt, fill: white)
#set text(font: ("Arial", "DejaVu Sans", "Libertinus Serif"), size: 10pt)

#let block(pos, body, name, fill: rgb("#eff6ff"), ..opts) = node(
  pos, body, name,
  width: 23mm, height: 9mm, corner-radius: 4pt,
  fill: fill, stroke: 0.85pt + rgb("#475569"),
  ..opts,
)

#diagram(
  spacing: (15pt, 21pt),
  edge-stroke: 0.9pt + rgb("#334155"),
  edge-corner-radius: 4pt,
  mark-scale: 75%,

  block((1, 3), [Token states], <tokens>, fill: rgb("#f1f5f9")),
  block((0, 2), [Query $Q$], <query>),
  block((1, 2), [Key $K$], <key>),
  block((2, 2), [Value $V$], <value>),
  block((1, 0), [Scaled dot-product attention], <attention>,
    width: 53mm, fill: rgb("#ffedd5")),

  edge(<tokens>, (0, 3), <query>, "-|>"),
  edge(<tokens>, <key>, "-|>"),
  edge(<tokens>, (2, 3), <value>, "-|>"),
  edge(<query>, (0, 1), (to: <attention>, rel: (-16mm, 0pt)), "-|>"),
  edge(<key>, <attention>, "-|>"),
  edge(<value>, (2, 1), (to: <attention>, rel: (16mm, 0pt)), "-|>"),
)
