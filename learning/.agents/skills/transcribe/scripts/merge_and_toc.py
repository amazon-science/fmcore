#!/usr/bin/env python3
"""Merge 30-page batch .qmd files into one document and extract its heading TOC safely.

Privacy-safe by design: NEVER prints document prose, titles, or heading text to stdout.
Only writes files to disk and prints paths + numeric counts.

Usage:
  python merge_and_toc.py merge <transcribed_dir> --stem <name> --output <out.qmd>
  python merge_and_toc.py toc <input.qmd> --output <extracted-toc.md>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

BATCH_RE = re.compile(r"^(?P<stem>.+)-p(?P<start>\d+)-(?P<end>\d+)\.qmd$")
FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
FENCE_RE = re.compile(r"^(`{3,}|~{3,})")


def split_frontmatter(text: str) -> tuple[str, str]:
    match = FRONTMATTER_RE.match(text)
    if not match:
        return "", text.strip()
    return match.group(1), text[match.end() :].strip()


def merge_batches(
    transcribed_dir: Path,
    stem: str,
    output_path: Path,
    *,
    toc: bool = True,
) -> dict:
    batches: list[tuple[int, int, Path]] = []
    for path in transcribed_dir.glob(f"{stem}-p*-*.qmd"):
        m = BATCH_RE.match(path.name)
        if m and m.group("stem") == stem:
            batches.append((int(m.group("start")), int(m.group("end")), path))
    if not batches:
        single = transcribed_dir / f"{stem}.qmd"
        if single.is_file():
            raise SystemExit(
                f"No batch files matching {stem}-p*-*.qmd in {transcribed_dir} "
                f"(single file already exists: {single})."
            )
        raise SystemExit(f"No batch files matching {stem}-p*-*.qmd in {transcribed_dir}.")

    batches.sort(key=lambda item: (item[0], item[1]))
    title: str | None = None
    has_css = False
    has_jupyter = False
    bodies: list[str] = []
    for _start, _end, path in batches:
        fm, body = split_frontmatter(path.read_text(encoding="utf-8"))
        if title is None:
            tm = re.search(r'^title:\s*(.+)$', fm, re.MULTILINE)
            if tm:
                title = tm.group(1).strip()
        if "nv-visuals.css" in fm:
            has_css = True
        if re.search(r"^jupyter:\s*", fm, re.MULTILINE):
            has_jupyter = True
        if body:
            bodies.append(body)

    front = ["---", f"title: {title or json.dumps(stem)}"]
    front.append(f"# merged from {len(batches)} batch file(s) by merge_and_toc.py")
    if has_css or toc:
        front.append("format:")
        front.append("  html:")
        if has_css:
            front.append("    css: figures/nv-visuals.css")
        if toc:
            front.append("    toc: true")
    if has_jupyter:
        front.append("jupyter: ai-learning-gems")
    front.append("---")

    merged = "\n".join(front) + "\n\n" + "\n\n".join(bodies) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(merged, encoding="utf-8")
    return {
        "output": str(output_path),
        "batch_count": len(batches),
        "page_span": f"{batches[0][0]}-{batches[-1][1]}",
        "line_count": len(merged.splitlines()),
        "has_css": has_css,
        "has_jupyter": has_jupyter,
    }


def extract_toc(input_qmd: Path, output_path: Path) -> dict:
    """Extract Markdown ATX headings with 1-indexed line numbers (skipping fences & $$)."""
    text = input_qmd.read_text(encoding="utf-8")
    lines = text.splitlines()
    in_frontmatter = bool(lines and lines[0].strip() == "---")
    fm_closed = not in_frontmatter
    fence_marker: str | None = None
    in_display_math = False

    entries: list[tuple[int, int, str]] = []
    for lineno, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if not fm_closed:
            if lineno > 1 and stripped == "---":
                fm_closed = True
            continue
        fm = FENCE_RE.match(raw.lstrip())
        if fm:
            marker = fm.group(1)
            if fence_marker is None:
                fence_marker = marker[0]
            elif marker[0] == fence_marker:
                fence_marker = None
            continue
        if fence_marker is not None:
            continue
        if stripped == "$$":
            in_display_math = not in_display_math
            continue
        if in_display_math:
            continue
        hm = HEADING_RE.match(raw)
        if hm:
            entries.append((lineno, len(hm.group(1)), hm.group(2).strip()))

    out_lines = [
        "# Extracted Table of Contents",
        "",
        f"- source: `{input_qmd}`",
        f"- total_headings: {len(entries)}",
        "",
    ]
    if not entries:
        out_lines.append("(no headings found)")
    else:
        for lineno, level, title in entries:
            indent = "  " * (level - 1)
            out_lines.append(f"{indent}- L{lineno} (H{level}): {title}")
    out_lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(out_lines), encoding="utf-8")
    level_counts: dict[str, int] = {}
    for _, level, _ in entries:
        key = f"H{level}"
        level_counts[key] = level_counts.get(key, 0) + 1
    return {
        "input": str(input_qmd),
        "toc_output": str(output_path),
        "heading_count": len(entries),
        "level_counts": dict(sorted(level_counts.items())),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pm = sub.add_parser("merge", help="Merge <stem>-p*-*.qmd batches into one .qmd")
    pm.add_argument("transcribed_dir", type=Path)
    pm.add_argument("--stem", required=True)
    pm.add_argument("--output", type=Path, required=True)
    pm.add_argument("--no-toc-option", action="store_true", help="Do not set toc: true in YAML")

    pt = sub.add_parser("toc", help="Extract heading outline with line numbers (no stdout leak)")
    pt.add_argument("input_qmd", type=Path)
    pt.add_argument("--output", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "merge":
        info = merge_batches(
            args.transcribed_dir,
            args.stem,
            args.output,
            toc=not args.no_toc_option,
        )
        print(f"MERGED_QMD={info['output']}")
        print(f"BATCH_COUNT={info['batch_count']}")
        print(f"PAGE_SPAN={info['page_span']}")
        print(f"LINE_COUNT={info['line_count']}")
        print(f"HAS_CSS={info['has_css']}")
        print(f"HAS_JUPYTER={info['has_jupyter']}")
        return 0
    if args.cmd == "toc":
        info = extract_toc(args.input_qmd, args.output)
        print(f"TOC_OUTPUT={info['toc_output']}")
        print(f"HEADING_COUNT={info['heading_count']}")
        print(f"LEVEL_COUNTS={json.dumps(info['level_counts'])}")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
