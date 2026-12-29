#!/usr/bin/env python3
"""Structural pre-flight inspector for PDFs before splitting or transcribing.

Reports geometry, rotation, cropbox offset, annotation count, bbox content types,
horizontal content bounds, and MuPDF warnings as JSON — without extracting text
or rendering any document content.
"""
from __future__ import annotations

import json
import sys
from collections import Counter

import pymupdf


def inspect_pdf(path: str) -> dict:
    with pymupdf.open(path) as doc:
        info = {
            "path": path,
            "page_count": len(doc),
            "is_repaired": doc.is_repaired,
            "pages": [],
        }
        for pno in range(len(doc)):
            page = doc[pno]
            annots = list(page.annots() or [])
            bboxlog = page.get_bboxlog()
            type_counts = Counter(item[0] for item in bboxlog)

            # Estimate horizontal content bounds from bboxlog, skipping full-page fills
            page_h = page.rect.height
            x_mins, x_maxs = [], []
            for kind, rect in bboxlog:
                if kind == "ignore-text":
                    continue
                r = pymupdf.Rect(rect)
                if kind == "fill-path" and r.height > 0.95 * page_h:
                    continue
                if r.width > 0 and r.height > 0:
                    x_mins.append(r.x0)
                    x_maxs.append(r.x1)

            info["pages"].append(
                {
                    "page": pno,
                    "rect": list(page.rect),
                    "mediabox": list(page.mediabox),
                    "cropbox": list(page.cropbox),
                    "cropbox_position": list(page.cropbox_position),
                    "rotation": page.rotation,
                    "aspect_h_over_w": round(page.rect.height / page.rect.width, 3)
                    if page.rect.width > 0
                    else None,
                    "exceeds_acrobat_200in": max(page.rect.width, page.rect.height) > 14400,
                    "annot_count": len(annots),
                    "bbox_types": dict(type_counts),
                    "content_x_range": [round(min(x_mins), 2), round(max(x_maxs), 2)]
                    if x_mins
                    else None,
                    "mupdf_warnings": pymupdf.TOOLS.mupdf_warnings(),
                }
            )
    return info


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <input.pdf>", file=sys.stderr)
        return 2
    print(json.dumps(inspect_pdf(sys.argv[1]), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
