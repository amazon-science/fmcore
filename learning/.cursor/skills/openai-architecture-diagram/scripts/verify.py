#!/usr/bin/env python3
"""Verify a Typst/Fletcher architecture figure.

Usage:
  conda run -n ai-learning-gems python3 verify.py figure.typ
  ... verify.py figure.typ --against old.png     # changed-region check
  ... verify.py figure.typ --keep                 # keep PDF/PNG next to source

Compiles the .typ to PDF (vector) and a 400 ppi PNG, reports the canvas size,
ink bounding box and margins, static source lint, and (with --against) the
bounding box of pixels that changed. Exit code 1 means compilation failed or the
ink touches the page edge; warnings are printed but do not fail.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NoReturn

DATA_DIR = Path(__file__).resolve().parent


def die(message: str) -> NoReturn:
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(1)


def run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if check and proc.returncode != 0:
        die(f"{' '.join(cmd)}\n{proc.stderr.strip() or proc.stdout.strip()}")
    return proc


def find_typst() -> list[str]:
    exe = shutil.which("typst")
    if exe:
        return [exe]
    if shutil.which("conda"):
        return ["conda", "run", "-n", "ai-learning-gems", "typst"]
    die("typst not found on PATH and conda not available")


def require_tools() -> None:
    for tool in ("magick", "pdfinfo"):
        if shutil.which(tool) is None:
            die(f"{tool} is required (ImageMagick for pixel checks, poppler for page size)")


def compile_figure(source: Path, outdir: Path, ppi: int) -> tuple[Path, Path]:
    pdf = outdir / "figure.pdf"
    png = outdir / "figure.png"
    typst = find_typst()
    run(typst + ["compile", str(source), str(pdf)])
    run(typst + ["compile", f"--ppi={ppi}", str(source), str(png)])
    return pdf, png


def page_size_pt(pdf: Path) -> tuple[float, float]:
    info = run(["pdfinfo", str(pdf)]).stdout
    match = re.search(r"Page size:\s+([\d.]+)\s+x\s+([\d.]+)\s+pts", info)
    if not match:
        die("could not read Page size from pdfinfo")
    return float(match.group(1)), float(match.group(2))


def png_size(png: Path) -> tuple[int, int]:
    out = run(["magick", "identify", "-format", "%w %h", str(png)]).stdout.split()
    return int(out[0]), int(out[1])


def load_gray(png: Path) -> tuple[bytes, int, int]:
    width, height = png_size(png)
    raw = subprocess.run(
        ["magick", str(png), "-colorspace", "gray", "-depth", "8", "gray:-"],
        capture_output=True,
        check=True,
    ).stdout
    if len(raw) != width * height:
        die(f"unexpected raw size {len(raw)} for {width}x{height}")
    return raw, width, height


def ink_bounds(png: Path, page_w: float, page_h: float, threshold: int = 250) -> dict[str, float]:
    raw, width, height = load_gray(png)
    scale = width / page_w
    minx, maxx, miny, maxy = width, -1, height, -1
    for y in range(0, height, 2):
        row = raw[y * width : (y + 1) * width]
        xs = [x for x in range(0, width, 2) if row[x] < threshold]
        if xs:
            minx = min(minx, xs[0])
            maxx = max(maxx, xs[-1])
            miny = min(miny, y)
            maxy = max(maxy, y)
    if maxx < 0:
        return {"empty": True}
    return {
        "x0": minx / scale, "x1": maxx / scale, "y0": miny / scale, "y1": maxy / scale,
        "left": minx / scale, "right": page_w - maxx / scale,
        "top": miny / scale, "bottom": page_h - maxy / scale,
    }


def iter_calls(text: str, name: str) -> list[str]:
    """Return the text inside every `name(...)` call, parens balanced, strings skipped."""
    out: list[str] = []
    for match in re.finditer(rf"(?<![\w-]){name}\(", text):
        start = match.end()
        depth, i, in_str = 1, start, False
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == '"' and (i == 0 or text[i - 1] != "\\"):
                in_str = not in_str
            elif not in_str:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
            i += 1
        if depth == 0:
            out.append(text[start : i - 1])
    return out


def lint_source(text: str) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    notes: list[str] = []
    for body in iter_calls(text, "pill"):
        if re.search(r"\.(yml|yaml|md)\b", body) and "artifact: true" not in body:
            first = body.split(",")[0].strip()[:40]
            errors.append(f"pill({first}...) names a file but lacks `artifact: true` (mono rule)")
    for body in iter_calls(text, "command"):
        literal = re.match(r'\s*"([^"]*)"', body)
        if literal and len(literal.group(1)) > 22:
            width = len(literal.group(1)) * 3.8
            errors.append(
                f"command(\"{literal.group(1)}\") is {len(literal.group(1))} chars ≈ {width:.0f}pt wide; "
                "verify it fits the card's inner width (width - 12pt) or use command-2"
            )
    tint_uses: dict[str, int] = {}
    for body in iter_calls(text, "pill") + iter_calls(text, "mini"):
        if re.match(r"\s*body\s*,", body):
            continue  # function definition, not a call
        found = re.search(r'tint:\s*"([a-z-]+)"', body)
        name = found.group(1) if found else "default"
        tint_uses[name] = tint_uses.get(name, 0) + 1
    summary = ", ".join(f"{name}×{count}" for name, count in sorted(tint_uses.items()))
    notes.append("tint use: " + (summary or "none"))
    if re.search(r"#let\s+dots\(", text):
        used = len(re.findall(r"(?<![\w-])dots\(", text)) - 1
        if used == 0:
            errors.append("`#let dots(...)` is defined but never used; delete the unused texture helper")
        else:
            notes.append(f"dotted texture is active ({used} uses): confirm it marks one role only")
    if "width: auto" in text or "width:auto" in text:
        notes.append("page width is `auto`: compare Page size with the previous commit after any layout edit")
    return errors, notes


def diff_report(new_png: Path, old_png: Path, page_w: float, page_h: float) -> dict[str, float]:
    new_raw, w, h = load_gray(new_png)
    old_raw, w2, h2 = load_gray(old_png)
    if (w, h) != (w2, h2):
        die(f"cannot diff: PNG sizes differ ({w}x{h} vs {w2}x{h2}); the page size changed")
    scale = w / page_w
    minx, maxx, miny, maxy, count = w, -1, h, -1, 0
    for y in range(0, h, 2):
        row = y * w
        for x in range(0, w, 2):
            if abs(new_raw[row + x] - old_raw[row + x]) > 14:
                count += 1
                minx, maxx = min(minx, x), max(maxx, x)
                miny, maxy = min(miny, y), max(maxy, y)
    if maxx < 0:
        return {"count": 0, "pct": 0.0}
    total = (w // 2) * (h // 2)
    return {
        "count": count, "pct": count / total * 100,
        "x0": minx / scale, "x1": maxx / scale, "y0": miny / scale, "y1": maxy / scale,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify a Typst/Fletcher architecture figure.")
    parser.add_argument("source", type=Path)
    parser.add_argument("--against", type=Path, help="previous PNG to pixel-diff against")
    parser.add_argument("--ppi", type=int, default=400)
    parser.add_argument("--keep", action="store_true", help="write <stem>.pdf and .png beside the source")
    parser.add_argument("--strict", action="store_true", help="exit 1 on any warning")
    args = parser.parse_args()
    source = args.source.resolve()
    if not source.exists():
        die(f"no such file: {source}")
    if args.against and not args.against.exists():
        die(f"no such previous render: {args.against}")
    require_tools()
    text = source.read_text()
    warnings: list[str] = []
    fatal = False
    cache_dir = DATA_DIR.parents[3] / ".cache" / "tmp"
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="verify-diagram-", dir=cache_dir) as tmp:
        pdf, png = compile_figure(source, Path(tmp), args.ppi)
        if args.keep:
            shutil.copy2(pdf, source.with_suffix(".pdf"))
            shutil.copy2(png, source.with_suffix(".png"))
        page_w, page_h = page_size_pt(pdf)
        print(f"page    {page_w:.3f} x {page_h:.3f} pt   (png {png_size(png)[0]}x{png_size(png)[1]} @ {args.ppi} ppi)")
        bounds = ink_bounds(png, page_w, page_h)
        if bounds.get("empty"):
            warnings.append("no ink found on the page")
        else:
            print(f"ink     x {bounds['x0']:.1f}-{bounds['x1']:.1f}   y {bounds['y0']:.1f}-{bounds['y1']:.1f} pt")
            print(f"margin  left {bounds['left']:.2f}  top {bounds['top']:.2f}  right {bounds['right']:.2f}  bottom {bounds['bottom']:.2f} pt")
            smallest = min(bounds["left"], bounds["top"], bounds["right"], bounds["bottom"])
            if smallest < 1.0:
                warnings.append(f"ink comes within {smallest:.2f} pt of the page edge (clipped content?)")
                fatal = True
            elif smallest < 4.0:
                warnings.append(f"ink margin is only {smallest:.2f} pt (< 4 pt); text may be touching the edge")
        lint_warnings, notes = lint_source(text)
        warnings.extend(lint_warnings)
        print("notes   " + " | ".join(notes))
        if args.against:
            diff = diff_report(png, args.against.resolve(), page_w, page_h)
            if diff["count"] == 0:
                print("diff    0 px changed")
            else:
                print(f"diff    {diff['count']} px ({diff['pct']:.2f}% of sampled canvas) change inside "
                      f"x {diff['x0']:.1f}-{diff['x1']:.1f}  y {diff['y0']:.1f}-{diff['y1']:.1f} pt")
    for item in warnings:
        print("warn    " + item)
    if fatal or (args.strict and warnings):
        return 1
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())





