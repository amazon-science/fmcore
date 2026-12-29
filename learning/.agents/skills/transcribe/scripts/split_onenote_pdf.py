#!/usr/bin/env python3
"""Split tall single-page PDFs (e.g. OneNote/GoodNotes) into vector-preserving sheets.

Scans narrow horizontal strips at low DPI (avoiding full-canvas rasterization limits),
cuts at the thickest completely blank horizontal band near each target sheet height
(falling back to the smoothed minimum-ink row and flagging it as `dirty`), and grafts
the source page once via `show_pdf_page(..., clip=...)` rather than `clip_to_rect()`.

Key safety details:
- Uses `import pymupdf` (never legacy `fitz`).
- Calls `src.bake(annots=True, widgets=True)` in memory if annotations exist.
- Calls `spage.remove_rotation()` in memory if a page is rotated.
- Saves with `garbage=4, deflate=1, use_objstms=True` (explicit Flate, never `deflate=2`).
- Note: clipped strokes remain inside the PDF stream (hidden, not redacted).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pymupdf


def gray_array(spage: "pymupdf.Page", clip_rect: "pymupdf.Rect", dpi: int):
    pix = spage.get_pixmap(
        clip=clip_rect,
        colorspace=pymupdf.csGRAY,
        dpi=dpi,
        alpha=False,
    )
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)[
        :, : pix.width
    ]
    return arr, pix.height, pix.width


def detect_x_bounds(
    spage: "pymupdf.Page",
    pad_pt: float = 18.0,
    dpi: int = 36,
    chunk_pt: float = 4000.0,
) -> tuple[float, float]:
    """Chunked low-DPI horizontal projection to trim empty side margins safely."""
    r = spage.rect
    y = r.y0
    col_has_ink = None
    last_w = None

    while y < r.y1 - 0.5:
        y_next = min(r.y1, y + chunk_pt)
        arr, _h, w = gray_array(spage, pymupdf.Rect(r.x0, y, r.x1, y_next), dpi)
        bg = int(np.percentile(arr, 95))
        cutoff = max(0, bg - 15)
        hits = (arr < cutoff).any(axis=0)
        if col_has_ink is None:
            col_has_ink = hits
            last_w = w
        elif w == last_w:
            col_has_ink |= hits
        y = y_next

    if col_has_ink is None or not col_has_ink.any():
        return float(r.x0), float(r.x1)

    xs = np.where(col_has_ink)[0]
    scale = (r.x1 - r.x0) / last_w
    x0 = max(r.x0, r.x0 + xs[0] * scale - pad_pt)
    x1 = min(r.x1, r.x0 + (xs[-1] + 1) * scale + pad_pt)
    return float(x0), float(x1)


def find_cut_y(
    spage: "pymupdf.Page",
    x0: float,
    x1: float,
    y_lo: float,
    y_hi: float,
    scan_dpi: int = 72,
    ink_delta: int = 15,
) -> tuple[float, bool, int]:
    """Pick center of thickest blank band; fallback to smoothed min-ink row."""
    clip = pymupdf.Rect(x0, y_lo, x1, y_hi)
    arr, h, w = gray_array(spage, clip, scan_dpi)
    if h == 0 or w == 0:
        return (y_lo + y_hi) / 2.0, True, -1

    bg = int(np.percentile(arr, 95))
    cutoff = max(0, bg - ink_delta)
    ink_rows = (arr < cutoff).sum(axis=1)
    blank = np.where(ink_rows == 0)[0]

    if len(blank) > 0:
        splits = np.where(np.diff(blank) > 1)[0] + 1
        runs = np.split(blank, splits)
        best_run = max(runs, key=len)
        best_row = int(best_run[len(best_run) // 2])
        dirty = False
        min_ink = 0
    else:
        kernel = np.ones(5) / 5.0
        smoothed = np.convolve(ink_rows, kernel, mode="same")
        best_row = int(np.argmin(smoothed))
        dirty = True
        min_ink = int(ink_rows[best_row])

    cut_y = y_lo + ((best_row + 0.5) / h) * (y_hi - y_lo)
    return float(cut_y), dirty, min_ink


def save_seam_preview(
    src: "pymupdf.Document",
    spage_num: int,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    cut_y: float,
    out_png: Path,
    half_pt: float = 40.0,
) -> None:
    strip = pymupdf.Rect(x0, max(y0, cut_y - half_pt), x1, min(y1, cut_y + half_pt))
    seam_doc = pymupdf.open()
    seam_page = seam_doc.new_page(width=strip.width, height=strip.height)
    seam_page.show_pdf_page(
        seam_page.rect,
        src,
        spage_num,
        clip=strip,
        keep_proportion=True,
        overlay=True,
    )
    rel_y = cut_y - strip.y0
    seam_page.draw_rect(
        pymupdf.Rect(0, rel_y - 0.5, strip.width, rel_y + 0.5),
        color=(1, 0, 0),
        fill=(1, 0, 0),
    )
    seam_page.get_pixmap(dpi=100, alpha=False).save(str(out_png))
    seam_doc.close()


def split_pdf(
    input_path: Path,
    output_path: Path,
    *,
    paper: str = "a4",
    margin: float = 18.0,
    search_frac: float = 0.18,
    scan_dpi: int = 72,
    ink_delta: int = 15,
    trim_x: bool = True,
    manual_cuts: Optional[list[float]] = None,
    debug_dir: Optional[Path] = None,
    save_seam_pngs: bool = True,
) -> dict:
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if debug_dir is not None:
        debug_dir = Path(debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)

    src = pymupdf.open(str(input_path))
    baked = False
    if any(list(page.annots() or []) for page in src):
        src.bake(annots=True, widgets=True)
        baked = True

    out = pymupdf.open()
    page_w, page_h = pymupdf.paper_size(paper)
    inner_w = page_w - 2.0 * margin
    inner_h = page_h - 2.0 * margin

    manual_ys = sorted(manual_cuts) if manual_cuts else []
    report: dict = {
        "input": str(input_path),
        "output": str(output_path),
        "paper": paper,
        "page_size_pt": [page_w, page_h],
        "baked_annotations": baked,
        "cropbox_positions": [],
        "cuts": [],
        "dirty_cut_count": 0,
    }

    last_x_bounds: Optional[list[float]] = None
    for pno in range(len(src)):
        spage = src[pno]
        if spage.rotation != 0:
            spage.remove_rotation()
            spage = src[pno]

        report["cropbox_positions"].append(list(spage.cropbox_position))
        r = spage.rect
        if trim_x:
            x0, x1 = detect_x_bounds(spage, pad_pt=18.0)
        else:
            x0, x1 = float(r.x0), float(r.x1)
        last_x_bounds = [round(x0, 2), round(x1, 2)]

        trim_w = x1 - x0
        target_h = trim_w * (inner_h / inner_w)
        y0, y1 = float(r.y0), float(r.y1)

        if manual_ys and len(src) == 1:
            cut_specs = [(y, False, 0) for y in manual_ys if y0 < y < y1]
            cut_specs.append((y1, False, 0))
        else:
            cut_specs = []
            y = y0
            while y < y1 - 1.0:
                if y1 - y <= target_h * 1.05:
                    cut_specs.append((y1, False, 0))
                    break
                y_ideal = y + target_h
                win = target_h * search_frac
                y_lo = max(y + target_h * 0.45, y_ideal - win)
                y_hi = min(y1, y_ideal + win)
                cut_y, dirty, min_ink = find_cut_y(
                    spage, x0, x1, y_lo, y_hi, scan_dpi, ink_delta
                )
                if cut_y <= y + 10.0:
                    cut_y = min(y1, y_ideal)
                    dirty = True
                cut_specs.append((cut_y, dirty, min_ink))
                y = cut_y

        prev_y = y0
        for idx, (cut_y, dirty, min_ink) in enumerate(cut_specs):
            slice_rect = pymupdf.Rect(x0, prev_y, x1, cut_y)
            out_page = out.new_page(width=page_w, height=page_h)
            scale = min(inner_w / slice_rect.width, inner_h / slice_rect.height)
            draw_w = slice_rect.width * scale
            draw_h = slice_rect.height * scale
            dx = margin + (inner_w - draw_w) / 2.0
            dy = margin
            target_rect = pymupdf.Rect(dx, dy, dx + draw_w, dy + draw_h)

            out_page.show_pdf_page(
                target_rect,
                src,
                spage.number,
                clip=slice_rect,
                keep_proportion=True,
                overlay=True,
            )

            is_final = cut_y >= y1 - 0.5
            seam_png = None
            if not is_final:
                if save_seam_pngs and debug_dir is not None:
                    png_path = debug_dir / f"p{pno}_cut{idx:03d}_y{cut_y:.1f}.png"
                    save_seam_preview(src, spage.number, x0, x1, y0, y1, cut_y, png_path)
                    seam_png = str(png_path)
                if dirty:
                    report["dirty_cut_count"] += 1
                report["cuts"].append(
                    {
                        "source_page": pno,
                        "after_output_page": len(out),
                        "y_pt": round(cut_y, 2),
                        "dirty": dirty,
                        "min_ink_px": min_ink,
                        "seam_png": seam_png,
                    }
                )

            prev_y = cut_y

    out.save(str(output_path), garbage=4, deflate=1, use_objstms=True)
    report["output_page_count"] = len(out)
    report["x_bounds"] = last_x_bounds
    report["mupdf_warnings"] = pymupdf.TOOLS.mupdf_warnings()
    out.close()
    src.close()

    if debug_dir is not None:
        (debug_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--paper", default="a4", help="e.g. a4, letter, a4-l")
    p.add_argument("--margin", type=float, default=18.0, help="points per side")
    p.add_argument(
        "--search-frac",
        type=float,
        default=0.18,
        help="search +/- fraction of target height",
    )
    p.add_argument("--scan-dpi", type=int, default=72)
    p.add_argument(
        "--ink-delta",
        type=int,
        default=15,
        help="darkness below 95th-pct background",
    )
    p.add_argument("--no-trim-x", action="store_true")
    p.add_argument(
        "--manual-cuts",
        default="",
        help="comma-separated Y coords in pt to override auto",
    )
    p.add_argument("--debug-dir", default="debug_seams")
    p.add_argument("--no-seam-pngs", action="store_true")
    args = p.parse_args()

    manual_ys = [float(v.strip()) for v in args.manual_cuts.split(",") if v.strip()]
    report = split_pdf(
        Path(args.input),
        Path(args.output),
        paper=args.paper,
        margin=args.margin,
        search_frac=args.search_frac,
        scan_dpi=args.scan_dpi,
        ink_delta=args.ink_delta,
        trim_x=not args.no_trim_x,
        manual_cuts=manual_ys or None,
        debug_dir=Path(args.debug_dir),
        save_seam_pngs=not args.no_seam_pngs,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
