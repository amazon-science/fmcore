#import "@preview/fletcher:0.6.0" as fletcher: diagram, node, edge

#set page(width: auto, height: auto, margin: 5mm, fill: white)
#set text(font: "New Computer Modern", size: 10pt)

#diagram(
  spacing: (10mm, 8mm),
  node-shape: rect,
  node-stroke: 0.8pt,
  node-fill: white,
  node-corner-radius: 3pt,
  edge-stroke: 0.8pt,
  edge-corner-radius: 3pt,
  mark-scale: 75%,

  node((0, 0), [Input \ $x$], name: <input>),
  node((1, 0), [Normalize \ $u = N(x)$], name: <normalize>, fill: rgb("#fff3c4")),
  node((2, -0.7), [Operator A \ $a = f(u)$], name: <branch-a>,
    width: 25mm, fill: rgb("#dbeafe")),
  node((2, 0.7), [Operator B \ $b = g(u)$], name: <branch-b>,
    width: 25mm, fill: rgb("#dbeafe")),
  node((3, 0), [Combine \ $y = a + b + x$], name: <combine>, fill: rgb("#dcfce7")),
  node((4, 0), [Output \ $y$], name: <output>),

  node(
    enclose: (<branch-a>, <branch-b>),
    inset: 5mm,
    stroke: (paint: luma(65%), thickness: 0.6pt, dash: "dashed"),
    fill: rgb("#f8fafc"),
    snap: false,
    layer: -1,
  ),

  edge(<input>, <normalize>, "-|>"),
  edge(<normalize.east>, (1.5, 0), (1.5, -0.7), <branch-a.west>, "-|>"),
  edge(<normalize.east>, (1.5, 0), (1.5, 0.7), <branch-b.west>, "-|>"),
  edge(<branch-a.east>, (2.5, -0.7), (2.5, 0), <combine.west>, "-|>"),
  edge(<branch-b.east>, (2.5, 0.7), (2.5, 0), <combine.west>, "-|>"),
  edge(<combine>, <output>, "-|>"),
  edge(<input.south>, (0, 1.8), (3, 1.8), <combine.south>,
    [bypass], "--|>", label-pos: 0.5, label-side: right),
)
