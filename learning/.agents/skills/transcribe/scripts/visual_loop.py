"""Fixed multi-turn workflow that perfects every visual (table / diagram / plot) of a transcription.

For each visual found by the page transcription:
  1. crop    - cut the visual (its bbox) from the full-resolution page: the reference sketch
  2. redraft - model call: close-up sketch + first-draft spec -> corrected spec
  3. render  - fixed renderer -> PNG (typst for diagrams, quarto+playwright for tables and plots)
  4. critique- model call: sketch + render + spec + measured defects -> score, issues, revised spec
  5. repeat 3-4 up to `rounds` times; stop early on "accept"; keep the best-scoring spec
All visuals of a document advance in lock-step, so each step is one parallel batch (<= 10 calls).
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import visuals as V


def _find_playwright_python() -> Path:
    """Locate a Python interpreter with playwright installed (prefer current env)."""
    explicit = os.environ.get("TRANSCRIBE_PLAYWRIGHT_PY", "").strip()
    if explicit and Path(explicit).exists():
        return Path(explicit)
    if importlib.util.find_spec("playwright") is not None:
        return Path(sys.executable)
    for cand in (
        Path.home() / ".conda" / "envs" / "ai-learning-gems" / "bin" / "python",
        Path.home() / "miniconda3" / "envs" / "ai-learning-gems" / "bin" / "python",
        Path.home() / "anaconda3" / "envs" / "ai-learning-gems" / "bin" / "python",
    ):
        if cand.exists():
            return cand
    found = shutil.which("python3")
    return Path(found) if found else Path(sys.executable)


AI_ENV_PY = _find_playwright_python()
SNAPSHOT = Path(__file__).resolve().parent / "snapshot_html.py"
FENCE = re.compile(r"^```(table|diagram|plot)[ \t]*\n(.*?)\n```[ \t]*$", re.DOTALL | re.MULTILINE)


@dataclass
class Visual:
    vid: int  # 1-based, document order
    kind: str
    chunk: int  # index of the page/chunk it came from
    block: str  # the original fenced block text (to replace later)
    spec_text: str  # current YAML body
    sketch: Optional[Path] = None  # close-up crop of the hand drawing
    folder: Optional[Path] = None  # .work/<name>/visuals/vNN-kind/
    history: List[Tuple[str, float, str]] = field(default_factory=list)  # (spec_text, score, critique)
    done: bool = False


def strip_fence(raw: str, kinds: Tuple[str, ...] = ("yaml", "table", "diagram", "plot")) -> str:
    raw = (raw or "").strip()
    m = re.search(r"```(?:%s)?[ \t]*\n(.*?)\n```" % "|".join(kinds), raw, re.DOTALL)
    return (m.group(1) if m else raw).strip()


def valid_spec(kind: str, text: str) -> bool:
    try:
        spec = V.parse_spec(text)
    except Exception:
        return False
    if kind == "diagram" and spec.get("venn"):
        return True
    need = {"table": ("rows", "header"), "diagram": ("nodes", "groups"), "plot": ("series",)}[kind]
    return any(spec.get(k) for k in need)


def find_visuals(texts: List[str]) -> List[Visual]:
    out = []
    for ci, text in enumerate(texts):
        for m in FENCE.finditer(text):
            out.append(Visual(vid=len(out) + 1, kind=m.group(1), chunk=ci, block=m.group(0),
                              spec_text=m.group(2)))
    return out


def crop_sketch(img: Path, spec_text: str, dest: Path, pad: float = 0.04) -> Optional[Path]:
    """Crop the visual's bbox ([l, t, r, b] fractions) from the full-resolution image, ~1600px long side."""
    from PIL import Image, ImageOps

    try:
        l, t, r, b = (float(v) for v in V.parse_spec(spec_text).get("bbox"))
        assert 0 <= l < r <= 1 and 0 <= t < b <= 1
    except Exception:
        return None
    with Image.open(img) as raw_im:
        im = ImageOps.exif_transpose(raw_im).convert("RGB")
        W, H = im.size
        crop = im.crop((int(max(0, l - pad) * W), int(max(0, t - pad) * H),
                        int(min(1, r + pad) * W), int(min(1, b + pad) * H)))
        if dest.suffix.lower() == ".png":
            if max(crop.size) > 1800:
                scale = 1800 / max(crop.size)
                crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.LANCZOS)
            dest.parent.mkdir(parents=True, exist_ok=True)
            crop.save(dest, "PNG")
        else:
            scale = 1600 / max(crop.size)
            crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.LANCZOS)
            dest.parent.mkdir(parents=True, exist_ok=True)
            crop.save(dest, "JPEG", quality=92)
    return dest


# ---------------------------------------------------------------------------------------------
# Render: every kind of visual -> one PNG, with the same renderer the final document uses
# ---------------------------------------------------------------------------------------------
def render_png(v: Visual, round_no: int) -> Tuple[Optional[Path], List[str]]:
    """Render the current spec. Returns (png, measured defects); png None means it did not render."""
    out_dir = v.folder / f"round{round_no}"
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    try:
        spec = V.parse_spec(v.spec_text)
    except Exception as e:
        return None, [f"spec is not valid YAML: {e}"]
    try:
        if v.kind == "diagram":
            V.compile_diagram(spec, out_dir, "render")
            png = out_dir / "render.png"
            typ = out_dir / "render.typ"
            return png, (diagram_defects(typ) if typ.exists() else [])
        return render_via_quarto(v, spec, out_dir)
    except Exception as e:
        return None, [f"render failed: {str(e)[:300]}"]


def diagram_defects(typ: Path) -> List[str]:
    """Measured layout problems: text lines that overlap each other (pdftotext word boxes)."""
    typst = V.find_typst()
    pdf = typ.with_suffix(".pdf")
    if not typst or not shutil.which("pdftotext"):
        return []
    if subprocess.run(typst + ["compile", "--root", "/", str(typ), str(pdf)], capture_output=True).returncode:
        return []
    xml = subprocess.run(["pdftotext", "-bbox", str(pdf), "-"], capture_output=True, text=True).stdout
    words = [(float(a), float(b), float(c), float(d), w) for a, b, c, d, w in
             re.findall(r'xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">([^<]*)<', xml)
             if re.search(r"\w", w)]  # skip lone accents / combining marks (hats, bars) in math
    lines: List[List] = []  # group words into text lines; sub/superscripts join the line they hang off
    for x0, y0, x1, y1, w in sorted(words, key=lambda t: (t[0], t[1])):
        for ln in lines:
            v_overlap = min(ln[3], y1) - max(ln[1], y0)
            if v_overlap > 0.4 * min(ln[3] - ln[1], y1 - y0) and -2 < x0 - ln[2] < 6:
                ln[1], ln[2], ln[3], ln[4] = min(ln[1], y0), max(ln[2], x1), max(ln[3], y1), ln[4] + " " + w
                break
        else:
            lines.append([x0, y0, x1, y1, w])
    issues = []
    for i, a in enumerate(lines):
        for b in lines[i + 1:]:
            ox = min(a[2], b[2]) - max(a[0], b[0])
            oy = min(a[3], b[3]) - max(a[1], b[1])
            if ox > 2 and oy > 2:
                issues.append(f'text "{a[4][:40]}" overlaps text "{b[4][:40]}"')
    return issues[:8]


_CSS = Path(__file__).resolve().parent.parent / "assets" / "nv-visuals.css"


def render_via_quarto(v: Visual, spec: dict, out_dir: Path) -> Tuple[Optional[Path], List[str]]:
    """Tables and plots: render a one-visual .qmd with Quarto, screenshot it with Playwright."""
    from transcribe_notes import _escape_inline  # same escaping as the final document

    qmd, err = V.render_visual(v.kind, v.spec_text, 1, out_dir / "figures", "figures", "v", _escape_inline)
    if err:
        return None, [err]
    front = ["---", 'title: ""', "format:", "  html:", "    css: figures/nv-visuals.css",
             "    page-layout: article", "    toc: false"]
    if v.kind == "plot":
        front.append("jupyter: ai-learning-gems")
    (out_dir / "figures").mkdir(exist_ok=True)
    shutil.copyfile(_CSS, out_dir / "figures" / "nv-visuals.css")
    page = out_dir / "render.qmd"
    page.write_text("\n".join(front + ["---", "", qmd, ""]))
    quarto_env = dict(os.environ)
    env_bin = str(AI_ENV_PY.parent)
    if env_bin not in quarto_env.get("PATH", "").split(os.pathsep):
        quarto_env["PATH"] = f"{env_bin}{os.pathsep}{quarto_env.get('PATH', '')}"
    for _attempt in range(2):  # quarto occasionally segfaults under parallel load: retry once
        res = subprocess.run(["quarto", "render", page.name, "--to", "html"], cwd=out_dir,
                             env=quarto_env, capture_output=True, text=True, timeout=300)
        if res.returncode == 0:
            break
    if res.returncode:
        err_text = (res.stderr or res.stdout).strip()
        return None, ["quarto render failed: " + err_text[:600]]
    shots = out_dir / "shots"
    res = subprocess.run([str(AI_ENV_PY), str(SNAPSHOT), str(out_dir / "render.html"), "-o", str(shots),
                          "--width", "900"], capture_output=True, text=True, timeout=180)
    png = shots / "visual-01.png"
    if res.returncode or not png.exists():
        err_text = (res.stderr or res.stdout).strip()
        return None, ["screenshot failed: " + err_text[:600]]
    final = out_dir / "render.png"
    shutil.copyfile(png, final)
    return final, []


# ---------------------------------------------------------------------------------------------
# Prompts (the spec format itself is defined in TRANSCRIBE_SYSTEM_PROMPT, passed in as `spec_rules`)
# ---------------------------------------------------------------------------------------------
KIND_CHECKS = {
    "table": """- every cell's text, in the right row and column; merged cells (colspan/rowspan) as drawn
- header row(s) and row headers as drawn; nothing invented, nothing missing; NEVER drop a leading column (e.g. P) or a row (verify exact row count, e.g. an 8x8 grid has 8 rows)
- keep the exact printed caption (e.g. "Figure 2") if shown above/below the table
- use single-quoted YAML strings for any cell containing LaTeX backslashes (e.g. '$\\neg P$', '$\\bigcup \\mathcal{F}$') so backslashes stay literal
- annotations written beside / under the table (totals, braces, formulas) kept as an extra column, row or `notes:`
- colours: cells the author coloured or hatched use a matching tint, with a legend entry per tint""",
    "diagram": """- for Venn diagrams (2 or 3 overlapping or disjoint circles inside a universal box U, with or without shaded regions), use the `venn:` spec (`sets`, `universe`, `shade`, `disjoint`, `label`, `caption`) instead of nodes/groups
- every box / point / label the author drew is a node or group; nothing invented (no "icon", "person" titles)
- every arrow: right direction, right ends, right label, right kind (main flow vs secondary vs dashed); for a self-loop (arrow from a vertex back to itself), emit `{from: id, to: id, kind: link}`
- containment / sets / regions are `groups` (nested if drawn nested), never edges
- a note written beside a shape with a leader line pointing at it: the note is a `text` node placed on that side
  (pos), joined to what it names by a `plain` edge; a set/region's own name is its group `label`
- relative sizes and aspect: a region drawn wide is laid out wide (members spread over columns), not tall
- layout mirrors the drawing (which is left/right/above/below); no crossing edges if avoidable
- the render: no text overlapping text, lines or borders; nothing cramped or clipped""",
    "plot": """- trace each curve as a dense polyline in drawing order (8-25 points): every corner, peak, dip, plateau,
  vertical rise (same x), horizontal run (same y), crossing; a staircase stays a staircase, never diagonals
- read coordinates against the drawn axes (origin and written end ticks fix the scale); keep the drawing's proportions
- each curve starts and ends exactly where the drawn line does; never extend it to a corner it does not reach
- axis labels as written; xticks/yticks only for numbers written on the axes; curve names written on a curve go in its name
- braces / arrows that only point at a spot are annotations (marker: false), not series; marker: true only for drawn dots
- reference lines the author drew (dashed diagonal, perfect corner) are series; nothing else is added""",
}

REDRAFT_SYSTEM = """You convert ONE hand-drawn {kind} into a YAML spec that a fixed renderer draws.
You get a close-up photo/scan of the drawing and a first-draft spec written from the whole page.
Return a corrected spec that reproduces the drawing as faithfully as possible. Check:
{checks}
Keep the `bbox` key unchanged. Text values are Markdown with $...$ LaTeX. Never invent content.

Spec format (excerpt of the transcription rules):
{spec_rules}

Output ONLY the YAML (no fences, no commentary)."""

CRITIQUE_SYSTEM = """You are a strict reviewer of a {kind} that a renderer re-drew from a hand drawing.
IMAGE 1 is the original hand drawing (ground truth). IMAGE 2 is the current render, made from the YAML spec given.
The typeset style (fonts, pastel tints, rounded boxes, thick/thin arrows, an interactive-plot toolbar) is intentional.
Everything else is your job. Before scoring, compare the two images element by element and list every difference:
- CONTENT: anything drawn that is missing, anything rendered that was not drawn, wrong text, wrong numbers
- STRUCTURE: wrong connections, wrong nesting/containment, wrong relative position (left/right/above/below), wrong
  proportions (a wide shape rendered tall, a big region rendered small), labels detached from what they name
- LAYOUT of IMAGE 2: text overlapping text, lines or borders; cramped or clipped labels; large empty areas
Checklist for this kind:
{checks}

Scoring: 10 = indistinguishable in content and structure, clean layout. Subtract at least 1 per CONTENT or STRUCTURE
issue and 0.5 per LAYOUT issue. Only answer "accept" when ISSUES is "none" or purely cosmetic.

Reply in exactly this format:
SCORE: <0-10, 10 = faithful and clean>
VERDICT: <accept | revise>
ISSUES:
- <one concrete problem per line, or "none">
SPEC:
```yaml
<the complete corrected spec if VERDICT is revise; repeat the spec unchanged if accept>
```
Fix every listed issue in the spec. Keep `bbox`. Use only spec features from these rules:
{spec_rules}"""


def parse_critique(raw: str) -> Tuple[float, bool, str, Optional[str]]:
    """-> (score, accept, issues text, revised spec or None)."""
    raw = raw or ""
    m = re.search(r"SCORE:\s*([\d.]+)", raw)
    score = min(10.0, float(m.group(1))) if m else 0.0
    accept = bool(re.search(r"VERDICT:\s*accept", raw, re.IGNORECASE))
    issues = raw.split("ISSUES:", 1)[1].split("SPEC:", 1)[0].strip() if "ISSUES:" in raw else ""
    spec = None
    if "SPEC:" in raw:
        spec = strip_fence(raw.split("SPEC:", 1)[1])
    return score, accept, issues, spec


def spec_rules_for(kind: str, transcribe_prompt: str) -> str:
    """The V1/V2/V3 section of the transcription prompt that defines this kind's spec format."""
    tag = {"table": "V1.", "diagram": "V2.", "plot": "V3."}[kind]
    start = transcribe_prompt.find(tag)
    nxt = [transcribe_prompt.find(t, start + 3) for t in ("V1.", "V2.", "V3.", "\nOUTPUT")]
    end = min([n for n in nxt if n > start] or [len(transcribe_prompt)])
    head = transcribe_prompt[transcribe_prompt.find("VISUALS:"):transcribe_prompt.find("V1.")]
    return (head + transcribe_prompt[start:end]).strip() if start >= 0 else ""


# ---------------------------------------------------------------------------------------------
# The workflow
# ---------------------------------------------------------------------------------------------
def perfect_visuals(llm, images: List[Path], texts: List[str], work_dir: Path, title: str, *,
                    run_parallel: Callable, cache_key: Callable, transcribe_prompt: str, version: str,
                    rounds: int = 3, accept_score: float = 9.0,
                    fallback_crop_diagrams: bool = False,
                    crop_threshold: float = 8.0,
                    page_numbers: Optional[List[int]] = None) -> List[str]:
    """Run crop -> redraft -> (render -> critique) x rounds for every visual; return updated texts."""
    from concurrent.futures import ThreadPoolExecutor

    visuals = find_visuals(texts)
    if not visuals:
        return texts
    vdir = work_dir / "visuals"
    for v in visuals:
        v.folder = vdir / f"v{v.vid:02d}-{v.kind}"
        v.folder.mkdir(parents=True, exist_ok=True)
        v.sketch = crop_sketch(images[v.chunk], v.spec_text, v.folder / "sketch.jpg")
        (v.folder / "draft0.yaml").write_text(v.spec_text + "\n")
    print(f"[{title}] visual workflow: {len(visuals)} visuals "
          f"({sum(v.sketch is not None for v in visuals)} with a sketch crop), up to {rounds} critique rounds",
          flush=True)
    rules = {k: spec_rules_for(k, transcribe_prompt) for k in ("table", "diagram", "plot")}
    checks = KIND_CHECKS

    # -- step 2: redraft from the close-up (one parallel batch) --
    todo = [v for v in visuals if v.sketch]
    jobs = []
    for v in todo:
        system = REDRAFT_SYSTEM.format(kind=v.kind, checks=checks[v.kind], spec_rules=rules[v.kind])
        prompt = f"First-draft spec:\n```yaml\n{v.spec_text}\n```\nReturn the corrected YAML spec."
        jobs.append(dict(key=cache_key("redraft", version, system, prompt, v.sketch.read_bytes()),
                         system=system, prompt=prompt, images=[v.sketch]))
    for v, raw in zip(todo, run_parallel(llm, jobs, work_dir / "cache", f"{title} visuals: redraft")):
        cand = strip_fence(raw or "")
        if valid_spec(v.kind, cand):
            v.spec_text = cand
        (v.folder / "draft1.yaml").write_text(v.spec_text + "\n")

    # -- steps 3-4, repeated: render every open visual, then critique them all in one batch --
    for rnd in range(1, rounds + 1):
        open_v = [v for v in visuals if v.sketch and not v.done]
        if not open_v:
            break
        with ThreadPoolExecutor(max_workers=3) as pool:  # quarto / typst / chromium are CPU-bound
            renders = list(pool.map(lambda v: render_png(v, rnd), open_v))
        jobs, live = [], []
        for v, (png, defects) in zip(open_v, renders):
            system = CRITIQUE_SYSTEM.format(kind=v.kind, checks=checks[v.kind], spec_rules=rules[v.kind])
            if png is None:  # the spec did not render: the error goes back to the model as the critique input
                print(f"[{title}] v{v.vid} {v.kind}: round {rnd} did not render; details stay in the worker logs", flush=True)
                v.history.append((v.spec_text, -1.0, "; ".join(defects)))
                prompt = (f"Current spec:\n```yaml\n{v.spec_text}\n```\n"
                          f"The renderer REJECTED this spec with: {'; '.join(defects)}\n"
                          "There is no IMAGE 2. Fix the error (use only the documented spec features) and "
                          "reply in the required format with SCORE: 0 and VERDICT: revise.")
                job_images = [v.sketch]
            else:
                measured = "\n".join(f"- {d}" for d in defects) or "- none"
                prompt = (f"Current spec:\n```yaml\n{v.spec_text}\n```\n"
                          f"Measured layout defects in the render:\n{measured}\n"
                          "IMAGE 1 = hand drawing, IMAGE 2 = render. Review and reply in the required format.")
                job_images = [v.sketch, png]
            jobs.append(dict(key=cache_key("critique", version, system, prompt,
                                           *[p.read_bytes() for p in job_images]),
                             system=system, prompt=prompt, images=job_images))
            live.append((v, png is not None))
        results = run_parallel(llm, jobs, work_dir / "cache", f"{title} visuals: critique round {rnd}")
        for (v, rendered), raw in zip(live, results):
            score, accept, issues, revised = parse_critique(raw or "")
            (v.folder / f"round{rnd}" / "critique.md").write_text(raw or "(no response)")
            real_issues = issues and not re.fullmatch(r"[-\s]*none\.?\s*", issues, re.IGNORECASE)
            if rendered:
                v.history.append((v.spec_text, score, issues))
                ok = (accept and not real_issues) or score >= accept_score
                print(f"[{title}] v{v.vid} {v.kind}: round {rnd} score {score:g} -> "
                      f"{'accept' if ok else 'revise'}", flush=True)
            else:
                ok = False
                print(f"[{title}] v{v.vid} {v.kind}: round {rnd} repair requested", flush=True)
            if ok or not revised or not valid_spec(v.kind, revised) or revised.strip() == v.spec_text.strip():
                v.done = True
            else:
                v.spec_text = revised
                (v.folder / f"draft{rnd + 1}.yaml").write_text(revised + "\n")

    # -- pick each visual's best spec and write it back into the page text --
    # A revision after the last critique is unscored, so it is only kept if the loop ran out of rounds
    # while still improving; otherwise the best-scoring critiqued spec wins.
    out = list(texts)
    summary = []
    details = []
    for v in visuals:
        scored = [h for h in v.history if h[1] >= 0]
        best = max(scored, key=lambda h: h[1]) if scored else None
        if best is None:  # nothing ever rendered in the loop: keep the page transcription's own spec
            final = v.block.split("\n", 1)[1].rsplit("\n```", 1)[0]
            status = "failed"
        elif not v.done and scored[-1][1] >= best[1] and render_png(v, 99)[0] is not None:
            final = v.spec_text  # ran out of rounds while still improving, and the last revision renders
            status = "accepted" if best[1] >= accept_score else ("kept_best" if best[1] >= crop_threshold else "below_threshold")
        else:
            final = best[0]  # best-scoring spec that was actually rendered and critiqued
            status = "accepted" if best[1] >= accept_score else ("kept_best" if best[1] >= crop_threshold else "below_threshold")
        # For typeset PDFs, fall back to a crisp tight crop of the original figure when a Typst redraw scores < 8.
        if (
            fallback_crop_diagrams
            and v.kind == "diagram"
            and (best is None or best[1] < crop_threshold)
        ):
            orig_spec = (v.folder / "draft0.yaml").read_text() if (v.folder / "draft0.yaml").is_file() else v.spec_text
            bbox_spec = orig_spec if V.parse_spec(orig_spec).get("bbox") else v.spec_text
            tight = crop_sketch(images[v.chunk], bbox_spec, v.folder / "source_crop.png", pad=0.006)
            if tight is not None:
                final = re.sub(r"^source_image:.*$", "", final, flags=re.MULTILINE).strip()
                final += f"\nsource_image: {json.dumps(str(tight))}"
                status = "cropped_source"
                print(
                    f"[{title}] v{v.vid} diagram: best={best[1] if best else 'err'} < {crop_threshold:g} "
                    "-> embedding crisp cropped source figure",
                    flush=True,
                )
        if v.kind == "plot" and v.sketch:  # the page shows the original sketch next to the redraw
            final = re.sub(r"^sketch:.*$", "", final, flags=re.MULTILINE).strip()
            final += f"\nsketch: {json.dumps(str(v.sketch))}"
        (v.folder / "final.yaml").write_text(final + "\n")
        out[v.chunk] = out[v.chunk].replace(v.block, f"```{v.kind}\n{final.strip()}\n```", 1)
        page_no = (
            page_numbers[v.chunk]
            if page_numbers and v.chunk < len(page_numbers)
            else v.chunk + 1
        )
        # Keep summary.json strictly numeric/metadata-only so the main agent never reads document text.
        summary.append({
            "visual": v.vid,
            "kind": v.kind,
            "page": page_no,
            "rounds": len(v.history),
            "scores": [h[1] for h in v.history],
            "best": best[1] if best else None,
            "status": status,
        })
        details.append({"visual": v.vid, "kind": v.kind, "page": page_no, "status": status,
                        "last_issues": v.history[-1][2][:400] if v.history else ""})
    (vdir / "summary.json").write_text(json.dumps(summary, indent=1))
    (vdir / "details.json").write_text(json.dumps(details, indent=1))
    return out
