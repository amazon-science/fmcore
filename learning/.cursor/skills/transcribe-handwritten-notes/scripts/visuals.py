"""Render the three kinds of visuals in a transcription: TABLE, DIAGRAM, PLOT.

The vision model writes each visual as a small fenced spec block (```table / ```diagram / ```plot);
this module turns the spec into styled Quarto output, deterministically:
  table   -> raw HTML table (Quarto converts it to a native table) + tinted cells + legend pills
  diagram -> Typst/Fletcher figure in the openai-architecture-diagram style, compiled to SVG
  plot    -> two-cell hvplot + bokeh pattern (AI-Learning-Gems visualization standards)
"""
from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import yaml

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
VISUAL_KINDS = ("table", "diagram", "plot")

# One palette for all three kinds, taken from the openai-architecture-diagram skill:
# (pale fill, darker line of the same hue). One tint = one category inside a visual.
TINTS: Dict[str, Tuple[str, str]] = {
    "gray": ("#ececec", "#4d4d4d"),
    "blue": ("#dbe7fa", "#3f63a8"),
    "green": ("#dcefd0", "#4f8a30"),
    "red": ("#f8ddd6", "#a4462f"),
    "violet": ("#e5dcf7", "#5f47a0"),
    "rose": ("#f9e2ec", "#a85070"),
    "amber": ("#fbeacb", "#9a6a15"),
    "teal": ("#d7efea", "#25705f"),
}
INK, MUTED, FLOW_C, LINK_C = "#111111", "#666666", "#4d4d4d", "#9e9e9e"


class SpecError(ValueError):
    pass


def parse_spec(text: str) -> dict:
    try:
        spec = yaml.safe_load(text.replace("\t", "  "))
    except yaml.YAMLError as e:
        raise SpecError(f"invalid YAML: {str(e).splitlines()[0]}") from e
    if not isinstance(spec, dict):
        raise SpecError("spec is not a mapping")
    return spec


def tint_of(name) -> Optional[str]:
    name = str(name or "").strip().lower()
    return name if name in TINTS else None


_TEX_SYMBOLS = {
    "uparrow": "↑", "downarrow": "↓", "rightarrow": "→", "leftarrow": "←", "to": "→", "Rightarrow": "⇒",
    "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "neq": "≠", "approx": "≈", "times": "×", "cdot": "·",
    "infty": "∞", "pm": "±", "in": "∈", "mid": "|", "ldots": "…", "dots": "…", "cdots": "⋯",
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "theta": "θ", "lambda": "λ",
    "mu": "μ", "pi": "π", "sigma": "σ", "tau": "τ", "phi": "φ", "omega": "ω", "Theta": "Θ", "Sigma": "Σ",
}
_SUB = str.maketrans("0123456789+-=()aeoxijklmnprstuv", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓᵢⱼₖₗₘₙₚᵣₛₜᵤᵥ")
_SUP = str.maketrans("0123456789+-=()nic", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱᶜ")


def tex_to_unicode(math: str) -> str:
    """Small LaTeX -> Unicode for labels in bokeh/legends (hat, bar, sub/superscripts, arrows, Greek)."""
    s = re.sub(r"\\(?:text|mathrm|mathbf|mathit|operatorname)\{([^{}]*)\}", r"\1", math)
    s = re.sub(r"\\(hat|widehat)\{(\w)\}|\\hat\s*(\w)", lambda m: (m.group(2) or m.group(3)) + "\u0302", s)
    s = re.sub(r"\\(bar|overline)\{(\w)\}|\\bar\s*(\w)", lambda m: (m.group(2) or m.group(3)) + "\u0304", s)
    s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\([A-Za-z]+)", lambda m: _TEX_SYMBOLS.get(m.group(1), m.group(1)), s)
    s = re.sub(r"_\{([^{}]*)\}|_(\w)", lambda m: (m.group(1) or m.group(2)).translate(_SUB), s)
    s = re.sub(r"\^\{([^{}]*)\}|\^(\w)", lambda m: (m.group(1) or m.group(2)).translate(_SUP), s)
    return s.replace("{", "").replace("}", "").replace("\\,", " ").replace("\\", "")


def plain(text: str) -> str:
    """Markdown/LaTeX label -> plain Unicode text (for alt text, bokeh labels and axis titles)."""
    text = re.sub(r"\$([^$]*)\$", lambda m: tex_to_unicode(m.group(1)), str(text))
    text = re.sub(r"\\(text|mathrm|mathbf|operatorname)\{([^{}]*)\}", r"\2", text)
    return re.sub(r"[*`{}]|(?<!\w)_|_(?!\w)", "", text).replace("\\", "").strip()


# ---------------------------------------------------------------------------------------------
# TABLES: raw HTML table (Quarto converts it to a native table for every format; data-qmd keeps
# Markdown + LaTeX inside cells), tinted cells carry nv-<tint> classes, legend pills above.
# ---------------------------------------------------------------------------------------------
def _cell(raw) -> dict:
    if isinstance(raw, dict):
        return {"text": str(raw.get("text", "")), "tint": tint_of(raw.get("tint")),
                "colspan": int(raw.get("colspan", 1) or 1), "rowspan": int(raw.get("rowspan", 1) or 1),
                "header": bool(raw.get("header", False)), "strong": bool(raw.get("strong", False))}
    return {"text": "" if raw is None else str(raw), "tint": None, "colspan": 1, "rowspan": 1,
            "header": False, "strong": False}


def _cell_html(cell: dict, tag: str, escape: Callable[[str], str]) -> str:
    attrs = []
    if cell["colspan"] > 1:
        attrs.append(f'colspan="{cell["colspan"]}"')
    if cell["rowspan"] > 1:
        attrs.append(f'rowspan="{cell["rowspan"]}"')
    classes = [f"nv-{cell['tint']}"] if cell["tint"] else []
    if cell["strong"]:
        classes.append("nv-strong")
    if classes:
        attrs.append(f'class="{" ".join(classes)}"')
    text = escape(cell["text"].replace("\n", " ").strip())
    inner = f'<span data-qmd="{html.escape(text, quote=True)}"></span>' if text else ""
    return f"<{tag}{(' ' + ' '.join(attrs)) if attrs else ''}>{inner}</{tag}>"


def legend_md(legend) -> str:
    """Legend pills as a Pandoc div of spans: [meaning]{.nv-pill .nv-<tint>}."""
    if not isinstance(legend, dict) or not legend:
        return ""
    pills = [f"[{text}]{{.nv-pill .nv-{t}}}" for t, text in
             ((tint_of(k), str(v)) for k, v in legend.items()) if t]
    return "::: {.nv-legend}\n" + " ".join(pills) + "\n:::" if pills else ""


def render_table(spec: dict, escape: Callable[[str], str], idx: int = 1, slug: str = "notes") -> str:
    header = [[_cell(c) for c in row] for row in (spec.get("header") or []) if isinstance(row, list)]
    rows = [[_cell(c) for c in row] for row in (spec.get("rows") or []) if isinstance(row, list)]
    if not header and not rows:
        raise SpecError("table has no header and no rows")
    row_headers = int(spec.get("row_headers", 1 if header else 0) or 0)
    out = ['```{=html}', '<table class="nv-table">']
    if header:
        out.append("<thead>")
        out += ["<tr>" + "".join(_cell_html(c, "th", escape) for c in r) + "</tr>" for r in header]
        out.append("</thead>")
    out.append("<tbody>")
    for r in rows:
        cells = [_cell_html(c, "th" if (i < row_headers or c["header"]) else "td", escape) for i, c in enumerate(r)]
        out.append("<tr>" + "".join(cells) + "</tr>")
    out += ["</tbody>", "</table>", "```"]
    body = "\n".join(out)
    notes = [str(n) for n in (spec.get("notes") or []) if str(n).strip()]
    if notes:  # annotations the author wrote beside/under the table
        body += "\n\n::: {.nv-notes}\n" + "\\\n".join(escape(n) for n in notes) + "\n:::"
    legend = legend_md(spec.get("legend"))
    caption = spec.get("caption")
    if is_small_table(spec):  # tiny grids (side-by-side matrices): short caption under, no number
        cap = f"\n\n::: {{.nv-caption}}\n{escape(str(caption))}\n:::" if caption else ""
        return f"::: {{.nv-small}}\n\n{legend}\n\n{body}{cap}\n\n:::"
    if caption:  # Quarto table float: numbered "Table N: ..." caption, same treatment as figures
        return f"::: {{#tbl-{slug}-{idx}}}\n\n{legend}\n\n{body}\n\n{escape(str(caption))}\n\n:::"
    return "\n\n".join(p for p in (legend, body) if p)


def is_small_table(spec: dict) -> bool:
    rows = [r for r in (spec.get("header") or []) + (spec.get("rows") or []) if isinstance(r, list)]
    return bool(rows) and len(rows) <= 3 and max(len(r) for r in rows) <= 3


# ---------------------------------------------------------------------------------------------
# DIAGRAMS: Typst + Fletcher in the openai-architecture-diagram style (white cards, ink outlines,
# pale category tints, orthogonal arrows with one-word muted labels), compiled to SVG.
# ---------------------------------------------------------------------------------------------
NODE_SHAPES = {"card", "pill", "circle", "ellipse", "diamond", "cylinder", "hexagon", "page", "folder",
               "dashed", "text", "dot"}
EDGE_KINDS = {"flow", "link", "two-way", "dashed", "plain"}
_ID = re.compile(r"[^A-Za-z0-9_-]+")


def _typ_str(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)  # JSON string literal == valid Typst string literal


def typst_label(text: str) -> str:
    """Markdown-ish label with $math$ -> Typst content: text parts as strings, math via mitex."""
    text = str(text or "").replace("\\n", "\n")
    parts = []
    for i, seg in enumerate(re.split(r"(?<!\\)\$(.+?)(?<!\\)\$", text)):
        if not seg:
            continue
        if i % 2:
            parts.append(f"mi({_typ_str(seg.strip())})")
        else:
            for j, line in enumerate(seg.split("\n")):
                if j:
                    parts.append("linebreak()")
                if line:
                    bold = re.fullmatch(r"\*\*(.+)\*\*", line.strip())
                    parts.append(f"strong({_typ_str(bold.group(1))})" if bold else _typ_str(
                        re.sub(r"[*_`]", "", line)))
    return "[#" + "#".join(f"{p}" for p in parts) + "]" if parts else "[]"


def _pos(raw, i: int) -> Tuple[float, float]:
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        try:
            return float(raw[0]), float(raw[1])
        except (TypeError, ValueError):
            pass
    return float(i), 0.0


def _spread_grouped_columns(spec: dict, nodes: list) -> None:
    """Disjoint groups that sit in adjacent grid columns would overlap once inset: move them apart.

    Each group's members are shifted so consecutive groups (ordered by column) are >= 2 columns apart;
    nodes outside groups keep their place relative to the nearest group on their left.
    """
    groups = [g for g in (spec.get("groups") or []) if isinstance(g, dict)]
    node_ids = {str(n.get("id")) for n in nodes if isinstance(n, dict)}
    top = [g for g in groups if all(str(m) in node_ids for m in g.get("members") or [])]
    if len(top) < 2:
        return
    by_id = {str(n.get("id")): n for n in nodes if isinstance(n, dict)}
    cols = []
    for g in top:
        xs = [_pos(by_id[str(m)].get("pos"), 0)[0] for m in g["members"] if str(m) in by_id]
        if xs:
            cols.append((min(xs), max(xs), g))
    cols.sort(key=lambda c: c[0])
    shift, prev_right = 0.0, None
    shifts: Dict[str, float] = {}
    for lo, hi, g in cols:
        if prev_right is not None and lo + shift - prev_right < 2:
            shift += 2 - (lo + shift - prev_right)
        for m in g["members"]:
            shifts[str(m)] = shift
        prev_right = hi + shift
    for nid, n in by_id.items():
        x, y = _pos(n.get("pos"), 0)
        s = shifts.get(nid, max([shifts[str(m)] for lo, hi, g in cols if lo <= x for m in g["members"]] or [0]))
        n["pos"] = [x + s, y]


def _group_lines(spec: dict, nodes: list, ids: Dict[str, str]) -> List[str]:
    """Groups = labelled regions around member nodes and/or other groups (sets, containment).

    Each group becomes an enclosing node (inset grows with nesting depth so an outer region always
    clears an inner one) plus a bold label as its own text node centred just above the region.
    """
    groups = [g for g in (spec.get("groups") or []) if isinstance(g, dict)]
    if not groups:
        return []
    gid = {str(g.get("id") or f"group{i}"): f"grp-{i}" for i, g in enumerate(groups)}
    pos = {str(n.get("id") or f"n{i}"): _pos(n.get("pos"), i) for i, n in enumerate(nodes) if isinstance(n, dict)}

    def leaves(g, seen=()) -> List[Tuple[float, float]]:
        out = []
        for m in g.get("members") or []:
            m = str(m)
            if m in pos:
                out.append(pos[m])
            elif m in gid and m not in seen:
                out += leaves(groups[list(gid).index(m)], seen + (m,))
        return out

    def depth(g, seen=()) -> int:
        inner = [depth(groups[list(gid).index(str(m))], seen + (str(m),))
                 for m in g.get("members") or [] if str(m) in gid and str(m) not in seen]
        return 1 + max(inner, default=0)

    order = sorted(range(len(groups)), key=lambda i: depth(groups[i]))  # inner groups first
    lines = []
    insets: Dict[int, int] = {}
    for i in order:
        g = groups[i]
        members = [f"<{ids[str(m)]}>" if str(m) in ids else f"<{gid[str(m)]}>"
                   for m in g.get("members") or [] if str(m) in ids or str(m) in gid]
        pts = leaves(g)
        if not members or not pts:
            raise SpecError(f"group {i} has no known members")
        d = depth(g)
        tint = tint_of(g.get("tint"))
        # optional explicit minimum size (grid cells), so a region drawn wide/large stays wide/large
        size = g.get("size") if isinstance(g.get("size"), (list, tuple)) and len(g.get("size")) == 2 else None
        # nested regions: room for the inner region's tab (which may wrap to 2-3 lines) above it
        nested_tab = any(str(m) in gid and groups[list(gid).index(str(m))].get("label")
                         for m in g.get("members") or [])
        shape = "oval" if str(g.get("shape") or "").lower() in ("oval", "ellipse", "circle", "set") else "box"
        if not tint:  # every region gets a colour, and sibling sets get different ones
            tint = ["amber", "violet", "blue", "teal", "rose", "green"][i % 6] if shape == "oval" else None
        # an inner group's tab can wrap to ~3 lines (~34pt): give the outer region room above it
        inset = 12 + 14 * d + (40 if nested_tab else 0)
        insets[i] = inset
        args = [f"<grp-{i}>", "(" + ", ".join(members) + ("," if len(members) == 1 else "") + ")",
                f'shape: "{shape}"', f"inset: {inset}pt", f"depth: {d}"]
        if tint:
            args.append(f'tint: "{tint}"')
        if size:
            try:
                args.append(f"min-size: ({float(size[0])}, {float(size[1])})")
            except (TypeError, ValueError):
                pass
        lines.append(f"  nv-group({', '.join(args)}),")
        if g.get("label"):
            # tab centred over the members, on the region's top border: the region's top is the
            # topmost member row minus the group's inset; the tab node sits on that row and is moved
            # up by inset (+ half a member's height) so it straddles the border
            cx = (min(p[0] for p in pts) + max(p[0] for p in pts)) / 2
            top_row = min(p[1] for p in pts)
            lines.append(f"  nv-group-tab(({cx}, {top_row}), {typst_label(g['label'])}, "
                         f"dy: -{inset + 8}pt{', tint: ' + _typ_str(tint) if tint else ''}),")
    return lines


def diagram_typst(spec: dict, kit_import: str) -> Tuple[str, str]:
    """Diagram spec -> (standalone .typ source using the shared nv-diagram kit, plain caption)."""
    nodes = spec.get("nodes") or []
    if not isinstance(nodes, list) or not nodes:
        raise SpecError("diagram has no nodes")
    ids: Dict[str, str] = {}
    cards = [f"({typst_label(n.get('label', ''))}, {typst_label(n['title']) if n.get('title') else 'none'})"
             for n in nodes if isinstance(n, dict)
             and str(n.get("shape") or "card").lower() not in ("circle", "text", "pill", "ellipse", "dot")]
    lines = [f'#import "{kit_import}": *', f"#nv-figure(cards: ({', '.join(cards)}{',' if len(cards) == 1 else ''}), nv-diagram("]
    nodes = [dict(n) for n in nodes]
    for n in nodes:  # a dot / bare text has one line of text: its label (models sometimes use `title`)
        if str(n.get("shape") or "").lower() in ("dot", "text") and n.get("title"):
            if not n.get("label"):
                n["label"] = n["title"]
            n["title"] = None
    _spread_grouped_columns(spec, nodes)
    for i, n in enumerate(nodes):
        if not isinstance(n, dict):
            raise SpecError(f"node {i} is not a mapping")
        nid = _ID.sub("-", str(n.get("id") or f"n{i}")).strip("-") or f"n{i}"
        ids[str(n.get("id") or f"n{i}")] = nid
        shape = str(n.get("shape") or "card").lower()
        shape = shape if shape in NODE_SHAPES else "card"
        x, y = _pos(n.get("pos"), i)
        tint = tint_of(n.get("tint"))
        args = [f"({x}, {y})", f"<{nid}>", typst_label(n.get("label", "")), f'shape: "{shape}"']
        if tint:
            args.append(f'tint: "{tint}"')
        if n.get("title"):
            args.append(f"title: {typst_label(n['title'])}")
        if n.get("step"):
            args.append(f"step: {_typ_str(str(n['step']))}")
        lines.append(f"  nv-node({', '.join(args)}),")
    lines += _group_lines(spec, nodes, ids)
    edges = [e for e in (spec.get("edges") or []) if isinstance(e, dict)]
    pairs = [frozenset((str(e.get("from")), str(e.get("to")))) for e in edges]
    # edges may also start/end at a group (e.g. a note pointing at a set): same ids as _group_lines
    gids = {str(g.get("id") or f"group{i}"): f"grp-{i}"
            for i, g in enumerate(g for g in (spec.get("groups") or []) if isinstance(g, dict))}
    for j, e in enumerate(edges):
        a = ids.get(str(e.get("from"))) or gids.get(str(e.get("from")))
        b = ids.get(str(e.get("to"))) or gids.get(str(e.get("to")))
        if not a or not b:
            raise SpecError(f"edge {j} references unknown node: {e.get('from')} -> {e.get('to')}")
        kind = str(e.get("kind") or "link").lower()
        kind = kind if kind in EDGE_KINDS else "link"
        route = str(e.get("route") or "").strip()
        args = [f"<{a}>", f"<{b}>", f'kind: "{kind}"']
        if pairs.count(pairs[j]) > 1 and not e.get("bend") and route not in ("-|", "|-"):
            e = {**e, "bend": 18}  # A->B and B->A: two separate arcs, each label on its own outer side
            args.append("side: left")
        if route in ("-|", "|-"):
            args.append(f'route: "{route}"')
        if e.get("label"):
            args.append(f"label: {typst_label(e['label'])}")
        if e.get("bend"):
            args.append(f"bend: {int(e['bend'])}deg")
        lines.append(f"  nv-edge({', '.join(args)}),")
    caption = spec.get("caption")
    lines.append("))")
    return "\n".join(lines) + "\n", plain(caption) if caption else ""


def find_typst() -> Optional[List[str]]:
    for cand in (shutil.which("typst"), str(Path.home() / "miniconda3/envs/ai-learning-gems/bin/typst")):
        if cand and Path(cand).exists():
            return [cand]
    return None


def compile_diagram(spec: dict, fig_dir: Path, stem: str) -> Tuple[Path, str]:
    """Write <stem>.typ next to the output and compile it to <stem>.svg (+ a 200ppi PNG for QA)."""
    typst = find_typst()
    if typst is None:
        raise SpecError("typst not installed (conda env ai-learning-gems has it)")
    fig_dir.mkdir(parents=True, exist_ok=True)
    kit = (ASSETS_DIR / "nv-diagram.typ").resolve()
    src, caption = diagram_typst(spec, str(kit))
    typ, svg, png = fig_dir / f"{stem}.typ", fig_dir / f"{stem}.svg", fig_dir / f"{stem}.png"
    typ.write_text(src)
    for out, extra in ((svg, []), (png, ["--ppi", "200"])):
        res = subprocess.run(typst + ["compile", "--root", "/", *extra, str(typ), str(out)],
                             capture_output=True, text=True)
        if res.returncode != 0:
            msg = (res.stderr or res.stdout).strip().splitlines()
            raise SpecError("typst: " + " | ".join(msg[:3]))
    return svg, caption


def render_diagram(spec: dict, fig_dir: Path, rel_dir: str, stem: str, escape: Callable[[str], str]) -> str:
    svg, caption = compile_diagram(spec, fig_dir, stem)
    cap = escape(str(spec.get("caption") or "Diagram"))
    alt = plain(spec.get("alt") or spec.get("caption") or "diagram transcribed from handwritten notes")
    # numbered figure (#fig-...) so tables, diagrams and plots all carry the same caption style;
    # width scales with the drawing so small diagrams are not blown up and big ones fit the column
    return (f'![{cap}]({rel_dir}/{svg.name}){{#fig-{stem} fig-alt="{html.escape(alt, quote=True)}" '
            f'.nv-diagram width="{_diagram_width(svg)}"}}')


def _diagram_width(svg: Path) -> str:
    """Display width: the SVG's natural width (pt) at 1.35x, capped at the text column."""
    m = re.search(r'<svg[^>]*\bwidth="([\d.]+)pt"', svg.read_text()[:2000])
    pt = float(m.group(1)) if m else 400.0
    return f"{min(100, round(pt * 1.35 / 6.6))}%"  # ~660px column = 100%


# ---------------------------------------------------------------------------------------------
# PLOTS: hvplot + bokeh, two-cell pattern (AI-Learning-Gems visualization-standards.mdc).
# Values come from a hand sketch, so the caption always says they are approximate.
# ---------------------------------------------------------------------------------------------
_SAFE_EXPR = re.compile(r"^[\sx0-9.+\-*/()^,]*$|^[\sx0-9.+\-*/(),]*(np\.(exp|log|sqrt|sin|cos|tanh|abs|"
                        r"minimum|maximum|clip|where|pi|e)[\sx0-9.+\-*/(),]*)+$")
SERIES_KINDS = {"line", "step", "scatter", "dashed", "area"}


def _points(raw) -> Optional[List[Tuple[float, float]]]:
    if not isinstance(raw, list):
        return None
    pts = []
    for p in raw:
        if isinstance(p, (list, tuple)) and len(p) == 2:
            try:
                pts.append((float(p[0]), float(p[1])))
            except (TypeError, ValueError):
                return None
    return pts or None


def _num_pair(raw) -> Optional[Tuple[float, float]]:
    p = _points([raw]) if raw is not None else None
    return p[0] if p else None


def sketch_callout(spec: dict, fig_dir: Path, rel_dir: str, stem: str) -> str:
    """Collapsed callout with the author's original hand drawing (the crop used to digitize it)."""
    src = Path(str(spec.get("sketch") or ""))
    if not src.is_file():
        return ""
    fig_dir.mkdir(parents=True, exist_ok=True)
    dest = fig_dir / f"{stem}-sketch{src.suffix.lower()}"
    shutil.copyfile(src, dest)
    return (f'::: {{.callout-note collapse="true" title="Original hand-drawn sketch"}}\n'
            f'![]({rel_dir}/{dest.name}){{fig-alt="The original handwritten sketch this plot was redrawn from"}}\n:::')


def render_plot(spec: dict, idx: int, slug: str, escape: Callable[[str], str],
                fig_dir: Optional[Path] = None, rel_dir: str = "figures") -> str:
    series = [s for s in (spec.get("series") or []) if isinstance(s, dict)]
    if not series:
        raise SpecError("plot has no series")
    xlim, ylim = _num_pair(spec.get("xlim")), _num_pair(spec.get("ylim"))
    # Annotations / helper lines may sit just outside the axes in a sketch (a label above the curve,
    # a brace beside the plot): grow the visible range to include every annotated point.
    ann_pts = [_num_pair([a.get("x"), a.get("y")]) for a in (spec.get("annotations") or []) if isinstance(a, dict)]
    all_pts = [p for p in ann_pts if p] + [p for s in series for p in (_points(s.get("points")) or [])]
    if all_pts and xlim:
        xlim = (min(xlim[0], *(p[0] for p in all_pts)), max(xlim[1], *(p[0] for p in all_pts)))
    if all_pts and ylim:
        ylim = (min(ylim[0], *(p[1] for p in all_pts)), max(ylim[1], *(p[1] for p in all_pts)))
    var = f"nv_plot_{idx}"
    code = [
        "#| output: false", "#| warning: false", "#| echo: false",
        "import warnings; warnings.filterwarnings('ignore')",
        "import numpy as np, pandas as pd, hvplot.pandas, holoviews as hv, param",
        "hv.extension('bokeh')",
        "param.parameterized.warnings_as_exceptions = False; hv.extension.logo = False",
        "import logging; logging.getLogger('param').setLevel(logging.ERROR)  # stray stdout = extra sub-figures",
        f"hvplot_opts = dict(width=640, height=400, grid=True, xlabel={json.dumps(plain(spec.get('xlabel', 'x')))}, "
        f"ylabel={json.dumps(plain(spec.get('ylabel', 'y')))})",
        "hv_opts = dict(show_grid=True, active_tools=['pan'], legend_position='bottom_right', fontscale=1.05,",
        "               default_tools=['hover', 'save', 'pan', 'box_zoom', 'reset', 'wheel_zoom'],",
        "               toolbar='above', gridstyle=dict(grid_line_alpha=0.35, grid_line_dash=[2, 3]),",
        "               backend_opts={'plot.outline_line_color': None, 'plot.toolbar.logo': None})",
        "layers = []",
    ]
    x0, x1 = xlim or (0.0, 1.0)
    for k, s in enumerate(series):
        name = plain(s.get("name") or "") or plain(spec.get("ylabel") or "") or f"series {k + 1}"  # hover text
        kind = str(s.get("kind") or "line").lower()
        kind = kind if kind in SERIES_KINDS else "line"
        color = TINTS[tint_of(s.get("tint")) or ["blue", "rose", "teal", "amber", "violet", "green"][k % 6]][1]
        if s.get("tint") == "gray":
            color = "#6e6e6e"
        pts, expr = _points(s.get("points")), str(s.get("expr") or "").strip()
        if pts:
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            code.append(f"df = pd.DataFrame({{'x': {xs}, 'y': {ys}}})")
        elif expr and _SAFE_EXPR.match(expr):
            code.append(f"x = np.linspace({x0}, {x1}, 200); df = pd.DataFrame({{'x': x, 'y': {expr.replace('^', '**')}}})")
        else:
            raise SpecError(f"series {name!r} has neither valid points nor a safe expr")
        style = dict(line="line", dashed="line", step="step", area="area", scatter="scatter")[kind]
        extra = {"dashed": ", line_dash='dashed', line_width=1.5", "scatter": ", size=60",
                 "step": ", line_width=2.5, where='post'", "area": ", alpha=0.25"}.get(kind, ", line_width=2.5")
        code.append(f"layers.append(df.hvplot.{style}(x='x', y='y', label={json.dumps(name)}, color={json.dumps(color)}"
                    f"{extra}, **hvplot_opts))")
        # Direct label at the curve's end, in its colour (visualization-standards: "integrate labels into
        # the visual, no separate legends"); the hover tool still names every series.
        if str(s.get("name") or "").strip() and (pts or expr):  # only names the author wrote
            lx, ly = (pts[-1] if pts else (x1, None))
            if ly is None:
                code.append(f"_ly = float(df['y'].iloc[-1])")
            label_y = f"{ly}" if ly is not None else "_ly"
            code.append(f"layers.append(hv.Text({lx}, {label_y}, ' ' + {json.dumps(name)} + ' ', fontsize=10, "
                        f"halign={'\"right\"' if lx >= (x0 + x1) / 2 else '\"left\"'}, valign='bottom')"
                        f".opts(color={json.dumps(color)}))")
        if pts and s.get("markers") and kind != "scatter":  # only dots the author drew
            code.append(f"layers.append(df.hvplot.scatter(x='x', y='y', color={json.dumps(color)}, size=45, "
                        f"line_color='white', line_width=1.2, **hvplot_opts))")
    for a in spec.get("annotations") or []:
        if isinstance(a, dict) and _num_pair([a.get("x"), a.get("y")]) and a.get("text"):
            x_a, y_a = float(a["x"]), float(a["y"])
            if a.get("marker"):  # a dot only where the author drew one
                code.append(f"layers.append(hv.Points([({x_a}, {y_a})]).opts(color='#111111', size=7))")
            # label offset towards the plot centre so it never sits on an axis
            code.append(f"layers.append(hv.Text({x_a}, {y_a}, '  ' + {json.dumps(plain(a['text']))} + '  ', "
                        f"fontsize=10, halign={json.dumps('left' if x_a <= (x0 + x1) / 2 else 'right')}, "
                        f"valign={json.dumps('top' if y_a >= 0.5 * sum(ylim or (0, 1)) else 'bottom')})"
                        ".opts(color='#333333'))")
    pad = lambda lo_hi: (lo_hi[0] - 0.03 * (lo_hi[1] - lo_hi[0]), lo_hi[1] + 0.03 * (lo_hi[1] - lo_hi[0]))
    lims = (f", xlim={pad(xlim)}" if xlim else "") + (f", ylim={pad(ylim)}" if ylim else "")
    for axis in ("xticks", "yticks"):  # only the tick values the author wrote
        ticks = [t for t in (spec.get(axis) or []) if isinstance(t, (int, float))]
        if ticks:
            lims += f", {axis}={sorted(float(t) for t in ticks)}"
    lims += ", show_legend=False"  # curves are labelled directly (see above), never in a legend box
    code.append(f"{var} = hv.Overlay(layers).opts(**hv_opts{lims}, title='')  # caption carries the title")
    cap = escape(str(spec.get("caption") or spec.get("title") or "Plot")).rstrip(".")
    cap += ". Redrawn from a hand sketch; values are approximate."
    show = ["#| echo: false", "#| warning: false", f"#| label: fig-{slug}-plot-{idx}",
            f"#| fig-cap: {json.dumps(cap)}",
            "from bokeh.io import output_notebook, show", "import holoviews as hv",
            "output_notebook(hide_banner=True)", f"show(hv.render({var}, backend='bokeh'))"]
    cells = "```{python}\n" + "\n".join(code) + "\n```\n\n```{python}\n" + "\n".join(show) + "\n```"
    sketch = sketch_callout(spec, fig_dir, rel_dir, f"{slug}-plot-{idx}") if fig_dir else ""
    return cells + (f"\n\n{sketch}" if sketch else "")


# ---------------------------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------------------------
FENCE = re.compile(r"^```(table|diagram|plot)[ \t]*\n(.*?)\n```[ \t]*$", re.DOTALL | re.MULTILINE)


def extract_visuals(markdown: str) -> Tuple[str, List[Tuple[str, str]]]:
    """Replace each ```table/diagram/plot block with a placeholder line; return (text, [(kind, body)])."""
    found: List[Tuple[str, str]] = []

    def sub(m):
        found.append((m.group(1), m.group(2)))
        return f"\n\nNVVISUAL{len(found) - 1}\n\n"

    return FENCE.sub(sub, markdown), found


def group_small_tables(blocks: List[str]) -> List[str]:
    """Wrap runs of 2+ adjacent small tables in one .nv-row div so they sit side by side, as drawn."""
    out: List[str] = []
    run: List[str] = []
    for b in blocks + [""]:
        if b.startswith("::: {.nv-small}"):
            run.append(b)
            continue
        if len(run) >= 2:
            out.append("::::: {.nv-row}\n\n" + "\n\n".join(run) + "\n\n:::::")
        else:
            out += run
        run = []
        if b:
            out.append(b)
    return out


def render_visual(kind: str, body: str, idx: int, fig_dir: Path, rel_dir: str, slug: str,
                  escape: Callable[[str], str]) -> Tuple[str, Optional[str]]:
    """Return (qmd, error). On a bad spec, fall back to a readable block instead of losing content."""
    try:
        spec = parse_spec(body)
        if kind == "table":
            return render_table(spec, escape, idx, slug), None
        if kind == "diagram":
            return render_diagram(spec, fig_dir, rel_dir, f"{slug}-diagram-{idx}", escape), None
        return render_plot(spec, idx, slug, escape, fig_dir, rel_dir), None
    except Exception as e:  # SpecError, typst failure, bad YAML...
        fallback = f"::: {{.callout-note collapse=\"true\" title=\"{kind} (could not be rendered)\"}}\n" \
                   f"```yaml\n{body}\n```\n:::"
        return fallback, f"{kind} {idx}: {e}"
