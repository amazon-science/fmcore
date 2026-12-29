// Component kit for the openai-architecture-diagram skill.
// Every helper below is lifted from the reference paper figure (MOOSe, Figure 1).
// Render: conda run -n ai-learning-gems typst compile kit.typ kit.png --ppi 400
#import "@preview/fletcher:0.6.0" as fletcher: diagram, node, edge

#set page(width: auto, height: auto, margin: 12pt, fill: white)
#set text(font: ("Helvetica Neue", "Arial"), size: 8pt)

#let mono = ("Menlo", "DejaVu Sans Mono")
#let ink = rgb("#111111")
#let muted = rgb("#666666")
#let flow-c = rgb("#4d4d4d")
#let link-c = rgb("#9e9e9e")

#let tints = (
  gray:        (rgb("#ececec"), rgb("#4d4d4d")),
  blue:        (rgb("#dbe7fa"), rgb("#3f63a8")),
  green:       (rgb("#dcefd0"), rgb("#4f8a30")),
  red:         (rgb("#f8ddd6"), rgb("#a4462f")),
  violet:      (rgb("#e5dcf7"), rgb("#5f47a0")),
  "violet-pale": (rgb("#f4eefd"), rgb("#7d6ab8")),
  rose:        (rgb("#f9e2ec"), rgb("#a85070")),
  amber:       (rgb("#fbeacb"), rgb("#9a6a15")),
  teal:        (rgb("#d7efea"), rgb("#25705f")),
)

// Monospace is reserved for artifacts (.yml, .md files) and CLI commands.
#let pill(body, tint: "gray", size: 6.6pt, pad: 3pt, width: 100%, artifact: false) = {
  let (base, line) = tints.at(tint)
  let font = if artifact { mono } else { ("Helvetica Neue", "Arial") }
  rect(width: width, radius: 50%, inset: (x: 5pt, y: pad), fill: base,
       stroke: 0.6pt + line, align(center, text(font: font, size: size, fill: ink, body)))
}

#let heading(body) = align(center, text(size: 6.7pt, tracking: 0.55pt, fill: ink, upper(body)))
#let title(body) = align(center, text(size: 9pt, weight: "bold", fill: ink, body))
#let card-title(body) = align(center, text(size: 8pt, weight: "bold", fill: ink, body))
#let card-pad = 6pt
#let note(body) = align(center, text(size: 5.6pt, fill: muted, body))
#let command-box(body) = box(text(font: mono, size: 6.6pt, fill: tints.gray.at(1), body))
#let command(body) = align(center, command-box(body))
#let command-2(first, second) = align(center, stack(spacing: 0.6pt,
  command-box(first), command-box(second)))
#let badge(n) = place(top + left, dx: -10pt, dy: -10pt,
  circle(radius: 6.5pt, fill: ink, stroke: 1.2pt + white,
    align(center + horizon, text(fill: white, weight: "bold", size: 7pt, str(n)))))

#let step-h = 32.1mm

#let step(pos, n, act, cmd, name, width: 34mm, gap: 3pt, body) = node(pos, name: name,
  width: width, height: step-h, inset: 6pt, corner-radius: 6pt,
  stroke: 0.8pt + ink, fill: white,
  box(width: width - 12pt, height: step-h - 12pt, align(top, { badge(n); heading(act); v(1pt); cmd; v(gap); body })))

#let mini(body, tint: "gray", w: 22mm) = {
  let (base, line) = tints.at(tint)
  box(width: w, inset: (x: 3pt, y: 4.5pt), radius: 3pt, fill: base, stroke: 0.6pt + line,
      align(center, text(size: 6pt, fill: ink, body)))
}

#let folder(width: 36mm, height: 28.6mm, body) = {
  let (base, line) = tints.blue
  box(width: width, height: height, {
    place(dx: 6pt, dy: -5pt, rect(width: 15mm, height: 7pt, fill: white, stroke: 0.8pt + ink,
      radius: (top-left: 3pt, top-right: 3pt)))
    place(rect(width: width, height: height, radius: 3pt, fill: white, stroke: 0.8pt + ink))
    place(dx: 5pt, dy: card-pad, box(width: width - 10pt, body))
  })
}

#let page-shape(width: 36mm, height: 28.6mm, body) = box(width: width, height: height, {
  let ear = 7pt
  place(polygon(fill: white, stroke: 0.8pt + ink,
    (0pt, 0pt), (width - ear, 0pt), (width, ear), (width, height), (0pt, height)))
  place(dx: width - ear, polygon(fill: rgb("#e6e6e6"), stroke: 0.8pt + ink,
    (0pt, 0pt), (ear, ear), (0pt, ear)))
  place(dx: 5pt, dy: card-pad, box(width: width - 10pt, body))
})

#let crit-w = 26.5mm
#let criterion-card(front) = rect(width: crit-w, height: 13mm, radius: 3pt, fill: white,
  stroke: 0.6pt + rgb("#8f8f8f"), inset: 2.5pt, if front {
    stack(spacing: 3.5pt,
      pill([instruction], tint: "blue", pad: 2pt),
      pill([label definitions], tint: "blue", pad: 2pt))
  })
#let criterion-stack = box(width: crit-w + 6pt, height: 13mm + 6pt, {
  place(dx: 6pt, dy: 6pt, criterion-card(false))
  place(dx: 3pt, dy: 3pt, criterion-card(false))
  place(criterion-card(true))
  place(dx: crit-w - 1pt, dy: -6pt, text(size: 6.5pt, fill: ink)[×K])
})

#let bar-tints = (rgb("#2f5da8"), rgb("#7ba3d8"), rgb("#bfd2ee"))
#let prob-bar(probs, w: 22mm, h: 2.4mm) = box(width: w, height: h,
  stroke: 0.5pt + ink, radius: 0.5pt, clip: true,
  grid(columns: probs.map(p => p * w), inset: 0pt,
    ..probs.enumerate().map(((i, p)) => {
      let argmax = if i == 0 and p * w > 8mm {
        pad(left: 1.8pt, text(font: mono, size: 5.2pt, fill: white, str(p)))
      }
      rect(align(if i == 0 { left } else { center } + horizon, argmax),
        fill: bar-tints.at(i), height: h)
    })))

#let criterion-out(label, probs, conf) = box(width: 22mm, stack(spacing: 1.3pt,
  grid(columns: (1fr, auto), align: horizon,
    text(size: 6pt, weight: "bold", fill: ink, [Criterion #label]),
    text(size: 5pt, fill: muted, [conf #conf])),
  prob-bar(probs)))

#let chip-w = 30mm
#let verdict-chip(pred, verdict, probs, num) = rect(width: chip-w, height: 4.6mm, radius: 2.2pt,
  stroke: 0.5pt + bar-tints.at(0), fill: white,
  align(center + horizon, grid(columns: (auto, auto, 1fr, auto), column-gutter: 3pt, align: horizon,
    text(font: mono, size: 4.9pt, fill: muted, pred),
    text(size: 5.6pt, weight: "bold", fill: ink, verdict),
    align(center, prob-bar(probs, w: 9mm, h: 1.8mm)),
    text(font: mono, size: 5pt, num))))
#let verdict-stack = box(width: chip-w + 6pt, height: 4.6mm + 6pt, {
  place(dx: 6pt, dy: 6pt, verdict-chip("pred_c2", [no], (0.06, 0.71, 0.23), "0.71"))
  place(dx: 3pt, dy: 3pt, verdict-chip("pred_c1", [yes], (0.81, 0.15, 0.04), "0.81"))
  place(verdict-chip("pred_cK", [yes], (0.44, 0.31, 0.25), "0.44"))
  place(dx: chip-w - 1pt, dy: -6pt, text(size: 6.5pt, fill: ink)[×K])
})

#let front-c = rgb("#6e6e6e")
#let pareto(w: 20.8mm, h: 12mm) = box(width: w, height: h, {
  let (gx, gy) = (w / 10, h / 10)
  place(line(start: (0pt, h), end: (w, h), stroke: 0.5pt + muted))
  place(line(start: (0pt, 0pt), end: (0pt, h), stroke: 0.5pt + muted))
  for (x, y) in ((2, 7), (3, 8.5), (4, 6), (5, 8), (6, 7.5), (3.5, 5), (6.5, 9)) {
    place(dx: x * gx - 1.2pt, dy: y * gy - 1.2pt, circle(radius: 1.2pt, fill: rgb("#bdbdbd"), stroke: none))
  }
  let front = ((1, 2.5), (3, 3), (5.5, 4.2), (8, 6.5), (9, 8.5))
  for i in range(front.len() - 1) {
    let (x1, y1) = front.at(i)
    let (x2, y2) = front.at(i + 1)
    place(line(start: (x1 * gx, y1 * gy), end: (x2 * gx, y1 * gy), stroke: 0.6pt + front-c))
    place(line(start: (x2 * gx, y1 * gy), end: (x2 * gx, y2 * gy), stroke: 0.6pt + front-c))
  }
  for (i, (x, y)) in front.enumerate() {
    place(dx: x * gx - 1.5pt, dy: y * gy - 1.5pt, circle(radius: 1.5pt, fill: front-c, stroke: none))
    if i in (0, 2, 4) {
      place(dx: x * gx - 3.2pt, dy: y * gy - 3.2pt, circle(radius: 3.2pt, fill: none, stroke: 0.6pt + ink))
    }
  }
})

#let task-card(front) = box(width: 46mm, height: 21mm, {
  place(rect(width: 46mm, height: 21mm, radius: 6pt, fill: white, stroke: 0.8pt + ink))
  if front {
    place(dx: 5pt, dy: card-pad, box(width: 46mm - 10pt, {
      card-title[Task Model]; v(3pt)
      grid(columns: (1fr, 1fr), column-gutter: 4pt,
        pill([Typed decision\ model], tint: "violet", size: 6.2pt),
        pill([Generative LLM\ (JSON)], tint: "violet-pale", size: 6.2pt))
    }))
  }
})
#let task-stack = box(width: 46mm + 8pt, height: 21mm + 8pt, {
  place(dx: 8pt, dy: 8pt, task-card(false))
  place(dx: 4pt, dy: 4pt, task-card(false))
  place(task-card(true))
})

#let lbl(body) = text(size: 7pt, fill: muted, body)

#let lockup-w = 311.3pt - 8pt
#let lockup-mono = ("PT Mono", "DejaVu Sans Mono")
#let acronym(letter, rest) = [#underline(offset: 2.4pt, stroke: 0.85pt + ink)[#letter]#rest]
#let wordmark = block(width: lockup-w, above: 0pt, below: 0pt, stack(spacing: 13.5pt,
  text(font: lockup-mono, size: 33pt, fill: ink)[MOOSe],
  text(font: lockup-mono, size: 13pt, fill: rgb("#333333"))[
    #acronym("M", "ulti-")#acronym("O", "bjective") #acronym("O", "ptimization")
    for #acronym("S", "ystem") On#underline(offset: 2.4pt, stroke: 0.85pt + ink)[e] Judges
  ],
))

#let section(body) = text(size: 7pt, tracking: 0.6pt, fill: muted, upper(body))

#stack(spacing: 16pt,
  align(left, section("1 · workflow step cards and progression arrows")),
  diagram(
    spacing: (8mm, 14mm), edge-corner-radius: 4pt, mark-scale: 70%,
    step((0, 0), 1, [Configure], command("moose init <config>"), <kcfg>,
      stack(spacing: 3.8pt,
        pill("dataset.yml", tint: "amber", artifact: true, width: 26mm),
        pill("rubric.yml", tint: "blue", artifact: true, width: 26mm),
        pill("experiment.yml", tint: "gray", artifact: true, width: 26mm))),
    step((1, 0), 2, [Optimize], command("moose train <conf.yml>"), <kopt>, width: 57mm, gap: 0pt,
      align(center, grid(columns: (auto, auto, auto), column-gutter: 2pt, row-gutter: 3pt, align: center + horizon,
        mini[predict], text(size: 7pt)[→], mini[score],
        text(size: 7pt)[↑], text(size: 8pt, fill: ink)[↻ ×N], rotate(90deg, reflow: true, text(size: 7pt)[→]),
        mini[accept], text(size: 7pt)[←], mini(tint: "blue", w: 23mm)[propose instructions\ + label definitions]))),
    step((2, 0), 3, [Select], command("moose eval <conf.yml>"), <ksel>, width: 41mm, gap: 1.5pt,
      align(center, { pareto(w: 20.8mm, h: 12mm); v(-1pt); text(size: 6pt, fill: muted)[Maximum Hypervolume subset] })),
    step((3, 0), 4, [Deploy], command-2("moose infer <conf.yml>", "--id <prompt-id>"), <kinf>, width: 44.5mm, gap: 0pt,
      stack(spacing: 3.6pt,
        align(center, pill([unseen inputs], tint: "amber", width: chip-w)),
        align(center, text(size: 7pt)[↓]),
        align(center, verdict-stack))),
    edge(<kcfg>, <kopt>, "-|>", stroke: 2.4pt + flow-c, mark-scale: 40%),
    edge(<kopt>, <ksel>, "-|>", stroke: 2.4pt + flow-c, mark-scale: 40%),
    edge(<ksel>, <kinf>, "-|>", stroke: 2.4pt + flow-c, mark-scale: 40%),
  ),
  align(left, section("2 · artifact shapes: dashed agent card, folder, dog-eared page")),
  diagram(
    spacing: (8mm, 14mm),
    node((0, 0), name: <kagent>, width: 34mm, inset: 6pt, corner-radius: 6pt,
      stroke: (paint: ink, thickness: 0.7pt, dash: "dashed"),
      { card-title[Coding Agent]; v(1pt); command("moose agents init"); v(4pt)
        stack(spacing: 3.2pt,
          pill([AGENTS.md], tint: "teal", pad: 5.4pt, artifact: true, width: 26mm),
          pill([SKILL.md], tint: "teal", pad: 5.4pt, artifact: true, width: 26mm)) }),
    node((1.5, 0), name: <kstore>, inset: 0pt, stroke: none,
      folder({ card-title[Saved Rubrics]; v(0.7pt)
        stack(spacing: 2.4pt,
          pill("prompt-3f9a2c.yml", tint: "rose", size: 6pt, artifact: true),
          pill("prompt-8c7680.yml", tint: "rose", size: 6pt, artifact: true),
          align(center, text(font: "Apple Symbols", size: 8pt)[⋮]),
          pill("prompt-faed5e.yml", tint: "rose", size: 6pt, artifact: true)) })),
    node((2.5, 0), name: <krubric>, inset: 0pt, stroke: none,
      page-shape({ card-title[Optimized Rubric]; v(1pt); align(center, criterion-stack) })),
  ),
  align(left, section("3 · model call stack, per-criterion distributions, thin fan-out")),
  diagram(
    spacing: (8mm, 14mm), edge-corner-radius: 4pt, mark-scale: 70%,
    node((0, 0), name: <krow2>, inset: 0pt, stroke: none, box(width: 0pt, height: 30mm)),
    node((rel: (-43mm, 0pt), to: <krow2>), name: <kgw>, inset: 0pt, stroke: none,
      { title[Parallel LM Gateway#super[\*]]; v(3pt); task-stack }),
    node((rel: (7mm, 10mm), to: <krow2>), name: <kc1>, inset: 0pt, stroke: none,
      criterion-out(1, (0.81, 0.15, 0.04), "0.90")),
    node((rel: (7mm, 3mm), to: <krow2>), name: <kc2>, inset: 0pt, stroke: none,
      criterion-out(2, (0.06, 0.71, 0.23), "0.78")),
    node((rel: (7mm, -3.2mm), to: <krow2>), name: <kdots>, inset: 0pt, stroke: none,
      text(font: "Apple Symbols", size: 9pt)[⋮]),
    node((rel: (7mm, -10mm), to: <krow2>), name: <kck>, inset: 0pt, stroke: none,
      criterion-out("K", (0.44, 0.31, 0.25), "0.46")),
    ..(<kc1>, <kc2>, <kck>).map(c => edge(<kgw>, (rel: (31mm, 0pt), to: <kgw>),
      ((rel: (31mm, 0pt), to: <kgw>), "|-", c), c, "-|>",
      snap-to: (<kgw>, c), stroke: 0.8pt + link-c)),
  ),
  align(left, section("4 · wordmark lockup, anchored to the empty corner")),
  align(left, wordmark),
)











