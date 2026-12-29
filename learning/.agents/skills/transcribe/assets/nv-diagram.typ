// nv-diagram: diagram kit for transcribed notes, in the openai-architecture-diagram style.
// Tokens (palette, type scale, strokes) are copied from
// .agents/skills/openai-architecture-diagram/SKILL.md#styling-rules; change them there first.
#import "@preview/fletcher:0.6.0" as fletcher: diagram, node, edge
#import "@preview/mitex:0.2.6": mi

#let sans = ("Helvetica Neue", "Arial")
#let ink = rgb("#111111")
#let muted = rgb("#666666")
#let flow-c = rgb("#4d4d4d")
#let link-c = rgb("#9e9e9e")
#let tints = (
  gray:   (rgb("#ececec"), rgb("#4d4d4d")),
  blue:   (rgb("#dbe7fa"), rgb("#3f63a8")),
  green:  (rgb("#dcefd0"), rgb("#4f8a30")),
  red:    (rgb("#f8ddd6"), rgb("#a4462f")),
  violet: (rgb("#e5dcf7"), rgb("#5f47a0")),
  rose:   (rgb("#f9e2ec"), rgb("#a85070")),
  amber:  (rgb("#fbeacb"), rgb("#9a6a15")),
  teal:   (rgb("#d7efea"), rgb("#25705f")),
)

#let lbl(body) = text(size: 7pt, fill: rgb("#555555"), body)
#let heading(body) = text(size: 6.7pt, tracking: 0.55pt, fill: ink, upper(body))
#let card-title(body) = text(size: 8pt, weight: "bold", fill: ink, body)
#let badge(n) = place(top + left, dx: -12pt, dy: -12pt,
  circle(radius: 6.5pt, fill: ink, stroke: 1.2pt + white,
    align(center + horizon, text(fill: white, weight: "bold", size: 7pt, n))))

// Card body: optional bold title over the label, centred, never narrower than min-w so that
// sibling cards in a row read as one family (styling.md: "same role, same styling").
// Every card body is padded to the same box (min-w x card-h) so a row's tops, bottoms and
// centres line up and arrow tips meet borders at identical distances. Title sits at a fixed
// top offset (styling.md: "card titles at card-pad from the top"), the label below it.
// Cards in one figure share a width: the generator passes the widest measured label as min-w
// via nv-figure(card-w: ...) -> state, so columns line up (styling.md: same role, same size).
#let min-w = 28mm
#let card-w = state("nv-card-w", 28mm)
#let card-h = 10.5mm
#let body-of(label, title, min: min-w) = context {
  let t = if title != none { card-title(title) }
  let l = text(size: 7.5pt, fill: ink, label)
  let inner = align(center, stack(spacing: 3.5pt, ..(t, l).filter(x => x != none)))
  let s = measure(inner)
  let h = if min > 0pt { calc.max(s.height, card-h) } else { s.height }
  let shared = if min > 0pt { card-w.get() } else { 0pt }
  // a little extra width on long labels so text never runs edge-to-edge
  box(width: calc.max(s.width + 8pt, min, shared), height: h, align(center + horizon, inner))
}

// Page (dog-eared, a generated document) and folder (a store) drawn as boxes, like the kit.
#let page-box(content, fill, line) = context {
  let s = measure(box(inset: 7pt, content))
  let (w, h) = (s.width, s.height)
  box(width: w, height: h, {
    place(polygon(fill: fill, stroke: 0.6pt + line,
      (0pt, 0pt), (w - 7pt, 0pt), (w, 7pt), (w, h), (0pt, h)))
    place(dx: w - 7pt, polygon(fill: rgb("#e6e6e6"), stroke: 0.6pt + line,
      (0pt, 0pt), (7pt, 7pt), (0pt, 7pt)))
    place(box(inset: 7pt, content))
  })
}
// The tab is drawn ABOVE the box's bounds (styling.md: "folder body keeps the same height and
// vertical position as its row siblings"), so arrows meet the body and rows stay aligned.
// Same inset as cards (7pt) so a folder is exactly as large as its card siblings; the tab is a
// narrow one at the far left, so an arrow arriving at the top centre lands on the body.
#let folder-box(content, fill, line) = context {
  let s = measure(box(inset: 7pt, content))
  let tab-w = calc.min(11mm, s.width * 0.28)
  box(width: s.width, height: s.height, {
    place(dx: 5pt, dy: -4.5pt, rect(width: tab-w, height: 6pt, fill: fill,
      stroke: 0.6pt + line, radius: (top-left: 2.5pt, top-right: 2.5pt)))
    place(rect(width: s.width, height: s.height, radius: 6pt, fill: fill, stroke: 0.6pt + line))
    place(box(inset: 7pt, content))
  })
}

// One node. shape: card | pill | circle | ellipse | diamond | cylinder | hexagon | page | folder
//                  | dashed (external actor) | text (bare label, no outline).
// tint: category colour (pale fill + darker line). step: number badge on the card corner.
#let nv-node(pos, name, label, shape: "card", tint: none, title: none, step: none) = {
  // Few metaphors, each with one meaning: card (concept / step), pill (value, short label),
  // circle (a single symbol / state), cylinder (data store), page (document / result),
  // folder (collection), dashed (external or hypothetical), text (bare annotation).
  // diamonds/hexagons/cylinders crowd text and hide arrow tips on curved borders: draw as cards
  if shape in ("diamond", "hexagon") { shape = "card" }
  if shape == "cylinder" { shape = "folder" }
  if shape == "ellipse" { shape = "pill" }
  let (fill, line) = if tint == none { (white, ink) } else { tints.at(tint) }
  let min = if shape in ("circle", "text", "pill", "dot") { 0pt } else { min-w }
  let content = body-of(label, title, min: min)
  if step != none and shape == "card" {
    content = { badge(step); content }
  }
  let common = (name: name, inset: 7pt)  // fletcher needs a scalar inset
  if shape == "dot" {
    // a point (an element of a set): small filled dot with its label beside it, in the set's
    // colour when tinted; the node is only the label's size so arrows land beside the text
    node(pos, box(inset: 0pt, stack(dir: ltr, spacing: 4pt,
      circle(radius: 2.4pt, fill: if tint == none { flow-c } else { line }, stroke: none),
      text(size: 8pt, fill: ink, label))), name: name, inset: 3pt, stroke: none)
  } else if shape == "text" {
    node(pos, content, ..common, stroke: none)
  } else if shape in ("page", "folder") {
    // the drawn shape IS the node: outset 0 so tips land on its visible border like cards
    let ln = if tint == none { ink } else { line }
    let drawn = if shape == "page" { page-box(content, fill, ln) } else { folder-box(content, fill, ln) }
    node(pos, drawn, name: name, inset: 0pt, outset: 0pt, stroke: none)
  } else if shape == "dashed" {
    node(pos, content, ..common, corner-radius: 6pt, fill: white,
      stroke: (paint: ink, thickness: 0.7pt, dash: "dashed"))
  } else if shape == "card" {
    let st = if tint == none { 0.8pt + ink } else { 0.6pt + line }
    node(pos, content, ..common, corner-radius: 6pt, fill: fill, stroke: st)
  } else {
    let st = if tint == none { 0.8pt + ink } else { 0.6pt + line }
    node(pos, content, ..common, shape: shape, fill: fill, stroke: st)
  }
}

// A group: a labelled region drawn around member nodes (fletcher `enclose`), for sets, containment
// and "these belong together". Same visual language as the kit's container class: pale fill, thin
// line, title at the top-left. shape: box (rounded rect) | oval (sets / Venn-like regions).
// oval = a set (solid line, very round corners); box = a region / space (dashed line).
// Ellipses are avoided: fletcher fits them tightly and they come out narrow and pointed.
// The region is drawn by fletcher (enclose); its label is a separate, unwrapped text node that the
// generator places on the region's top edge as a "tab" (white backing), centred, so it can never
// overlap member nodes or another group's label (styling.md container: label near the top).
// min-size: (columns, rows) the region must span at least, centred on its members, so a shape the
// author drew wide (or large) keeps that proportion even around a single point.
#let nv-group(name, members, shape: "box", tint: none, inset: 14pt, depth: 1, label: none,
              min-size: none) = {
  let (fill, line) = if tint == none { (rgb("#f6f6f6"), rgb("#9e9e9e")) } else { tints.at(tint) }
  let st = if shape == "oval" { (paint: line, thickness: 0.8pt) }
           else { (paint: line, thickness: 0.8pt, dash: "dashed") }
  // grid points the region must cover, in addition to its members (fletcher encloses coordinates too)
  // sizes are in "cells" of 30mm x 16mm (physical lengths, so the drawn proportion survives no matter
  // how fletcher stretches the grid around other nodes)
  let extra = ()
  if min-size != none {
    let (w, h) = min-size
    let (hw, hh) = (w * 15mm - inset, h * 8mm - inset)
    if hw > 0pt or hh > 0pt {
      extra = (
        (rel: (-calc.max(hw, 0pt), -calc.max(hh, 0pt)), to: members.first()),
        (rel: (calc.max(hw, 0pt), calc.max(hh, 0pt)), to: members.first()),
      )
    }
  }
  node(enclose: (..members, ..extra), name: name, corner-radius: if shape == "oval" { 22pt } else { 8pt },
    fill: fill.transparentize(if tint == none { 0% } else { 30% }), stroke: st,
    inset: inset, outset: 0pt, layer: -depth, snap: false)  // outer groups are drawn further back
}
// Group label as a small white "tab" (thin tinted outline). `pos` is in grid coordinates; `dy`
// shifts it up so it straddles the region's top border.
// Long labels wrap at 42mm (centred) so a tab never runs past its region's borders.
#let nv-group-tab(pos, label, tint: none, dy: 0pt) = {
  let line = if tint == none { rgb("#4d4d4d") } else { tints.at(tint).at(1) }
  let body = text(size: 7.5pt, weight: "bold", fill: line.darken(15%), label)
  // measured inside the node body (a node must be returned directly, not from `context`)
  let tab = context {
    let w = calc.min(measure(body).width, 52mm)
    let t = box(fill: white, inset: (x: 5pt, y: 2.5pt), radius: 3pt, stroke: 0.6pt + line,
      box(width: w, align(center, body)))
    // the tab's BOTTOM sits on the border (it grows upwards when it wraps), so it never covers
    // anything inside the region
    move(dy: dy - (measure(t).height - 12pt), t)
  }
  node(pos, tab, stroke: none, inset: 0pt, layer: 2)
}
// Group label: bold, in the group's line colour, centred above the region.
#let nv-group-label(pos, label, tint: none) = {
  let line = if tint == none { rgb("#4d4d4d") } else { tints.at(tint).at(1) }
  node(pos, text(size: 8pt, weight: "bold", fill: line.darken(20%), label), stroke: none, inset: 2pt)
}

// Arrow grammar (styling.md): flow = thick step-to-step progression; link = thin artifact /
// request arrow; two-way = thin both ends; dashed = thin dashed (implication, "maps to");
// plain = thin line without head. Right angles only: route "-|" or "|-" (default: straight).
#let nv-edge(a, b, kind: "link", route: none, label: none, bend: none, side: right) = {
  let marks = (flow: "-|>", link: "-|>", "two-way": "<|-|>", dashed: "--|>", plain: "-")
  // thin links in flow-c (not link-c): link-c is for dense paper figures; in a single notes
  // diagram the lighter grey read as "floating" and low-contrast at print size
  let stroke = if kind == "flow" { 2.4pt + flow-c } else { 0.9pt + flow-c }
  let extra = (:)
  if kind == "flow" { extra.insert("mark-scale", 40%) }
  if route != none { extra.insert("corner", route) }
  if bend != none and route == none { extra.insert("bend", bend) }
  if label != none {
    // beside the line, never on it (styling.md: labels keep clear of lines and boxes)
    extra.insert("label", lbl(label))
    extra.insert("label-side", side)
    extra.insert("label-sep", if kind == "flow" { 6pt } else { 4.5pt })
  }
  edge(a, b, marks.at(kind), stroke: stroke, ..extra)
}

// Smooth outward circular self-loop on a node (used when edge `from == to`).
// `angle` points outward from the node centre (0deg=right, 90deg=up, 180deg=left, -90deg=down).
// In Fletcher's `rel: (dx, dy)` offset coords, +x is right and +y is UP.
#let nv-loop(a, angle: 90deg, kind: "link", label: none, r-node: 3.4mm, r-loop: 3.0mm) = {
  let stroke = if kind == "flow" { 2.4pt + flow-c } else { 0.9pt + flow-c }
  let cx = calc.cos(angle) * (r-node + r-loop)
  let cy = calc.sin(angle) * (r-node + r-loop)
  // 4 points around the loop circle; for chord span θ, a circular arc uses bend = θ / 2
  let pt(a-deg) = (to: a, rel: (cx + calc.cos(a-deg) * r-loop, cy + calc.sin(a-deg) * r-loop))
  let p0 = pt(angle + 180deg - 32deg)
  let p1 = pt(angle + 180deg - 130deg)
  let p2 = pt(angle + 180deg + 130deg)
  let p3 = pt(angle + 180deg + 32deg)
  edge(p0, p1, "-", bend: 49deg, stroke: stroke)
  edge(p1, p2, "-", bend: 50deg, stroke: stroke)
  let extra = (:)
  if label != none {
    extra.insert("label", lbl(label))
    extra.insert("label-side", right)
    extra.insert("label-sep", 4.5pt)
  }
  edge(p2, p3, if kind == "plain" { "-" } else { "-|>" }, bend: 49deg, stroke: stroke,
    mark-scale: if kind == "flow" { 40% } else { 70% }, ..extra)
}

// node-outset: arrow tips stop 2.5pt short of a border instead of touching it (checks.md:
// "tips stay clear"). Spacing is roomier than the paper figure because labels sit beside lines.
#let nv-diagram(..items) = diagram(spacing: (16mm, 13mm), edge-corner-radius: 4pt,
  mark-scale: 70%, node-corner-radius: 6pt, node-outset: 0pt, ..items)

// Width a card body needs (title over label), measured with the same styles as body-of.
#let needed-w(label, title) = measure(align(center, stack(spacing: 3.5pt,
  ..(if title != none { card-title(title) }, text(size: 7.5pt, fill: ink, label))
    .filter(x => x != none)))).width + 8pt

// Page setup: canvas sized to the figure, white; 14pt margin so step badges never clip.
// cards: list of (label, title) for every card-like node, used to share one card width.
#let nv-figure(cards: (), body) = {
  set page(width: auto, height: auto, margin: 14pt, fill: white)
  set text(font: sans, size: 8pt, fill: ink)
  context card-w.update(calc.max(min-w, ..cards.map(((l, t)) => needed-w(l, t))))
  body
}
