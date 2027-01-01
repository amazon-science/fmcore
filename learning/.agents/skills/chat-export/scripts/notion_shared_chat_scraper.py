#!/usr/bin/env python3
"""
Notion Shared-Chat HTML → Markdown converter.

Usage:
    python .agents/skills/chat-export/scripts/notion_shared_chat_scraper.py <notion-shared-chat-file.html> [-o output.md]

Parses the DOM exported from a Notion shared-chat page (the "shared by the author"
style transcript) and produces a clean Markdown transcript with user/assistant
turns, inline formatting (bold, italic), headings, bullet lists, numbered lists,
blockquotes, tables, code blocks, and dividers.
"""

import argparse
import re
import sys
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag

from chat_turns import html_export_destination, rebase_html_links, save_html_export


# ---------------------------------------------------------------------------
# Inline text extraction
# ---------------------------------------------------------------------------

def _extract_inline(node: Tag) -> str:
    """Recursively extract text from a node, converting bold/italic/code spans.

    Returns raw text with possible HTML-indentation whitespace; the caller
    is responsible for collapsing whitespace at the block level.
    """
    parts: list[str] = []
    for child in node.children:
        if isinstance(child, NavigableString):
            parts.append(str(child))
        elif isinstance(child, Tag):
            style = child.get("style", "")
            text = _extract_inline(child)
            if not text.strip():
                parts.append(text)
                continue
            is_bold = "font-weight:600" in style or "font-weight: 600" in style
            is_italic = "font-style:italic" in style or "font-style: italic" in style
            inner = " ".join(text.split())
            if child.name == "code":
                inner = f"`{inner}`"
            if is_bold:
                inner = f"**{inner}**"
            if is_italic:
                inner = f"*{inner}*"
            parts.append(inner)
    return "".join(parts)


def _collapse(text: str) -> str:
    """Collapse all runs of whitespace into single spaces and strip."""
    return " ".join(text.split())


# ---------------------------------------------------------------------------
# Block-level extraction from Notion shared-chat markdown blocks
# ---------------------------------------------------------------------------

def _block_to_md(block: Tag, indent: int = 0) -> str | None:
    """Convert a single block from a notion-shared-chat-markdown container
    to a Markdown string.

    *indent* is the nesting level for list items (0 = top-level).
    """
    tag = block.name
    prefix = "  " * indent

    # Divider
    if tag == "hr":
        return f"{prefix}---"

    # Headings
    if tag in ("h1", "h2", "h3", "h4"):
        level = int(tag[1])
        return f"{'#' * level} {_collapse(_extract_inline(block))}"

    # Paragraph
    if tag == "p":
        return f"{prefix}{_collapse(_extract_inline(block))}"

    # Blockquote
    if tag == "blockquote":
        inner_lines: list[str] = []
        for child in block.children:
            if isinstance(child, Tag) and child.name:
                md = _block_to_md(child)
                if md is not None:
                    inner_lines.append(md)
        if not inner_lines:
            return None
        quoted = "\n".join(f"> {line}" for line in inner_lines)
        return quoted

    # Unordered list
    if tag == "ul":
        lines: list[str] = []
        for li in block.find_all("li", recursive=False):
            li_md = _li_to_md(li, bullet="-", indent=indent)
            if li_md is not None:
                lines.append(li_md)
        return "\n".join(lines) if lines else None

    # Ordered list
    if tag == "ol":
        lines = []
        for idx, li in enumerate(block.find_all("li", recursive=False), start=1):
            li_md = _li_to_md(li, bullet=f"{idx}.", indent=indent)
            if li_md is not None:
                lines.append(li_md)
        return "\n".join(lines) if lines else None

    # Table
    if tag == "table":
        return _table_to_md(block)

    # Code block (pre > code)
    if tag == "pre":
        code_el = block.find("code")
        code_text = code_el.get_text() if code_el else block.get_text()
        lang = ""
        if code_el:
            classes = code_el.get("class", [])
            for c in classes:
                if c.startswith("language-"):
                    lang = c[len("language-"):]
                    break
        return f"```{lang}\n{code_text}\n```"

    # Fallback for any other block: try inline extraction
    text = _collapse(_extract_inline(block))
    return text if text.strip() else None


def _li_to_md(li: Tag, bullet: str = "-", indent: int = 0) -> str | None:
    """Convert a single <li> to a Markdown list item, handling nested lists."""
    prefix = "  " * indent
    parts: list[str] = []
    for child in li.children:
        if isinstance(child, NavigableString):
            text = str(child).strip()
            if text:
                parts.append(text)
        elif isinstance(child, Tag):
            if child.name in ("ul", "ol"):
                nested = _block_to_md(child, indent=indent + 1)
                if nested:
                    parts.append(nested)
            elif child.name:
                md = _block_to_md(child)
                if md:
                    parts.append(md)

    if not parts:
        return None

    first_line = parts[0]
    rest = "\n".join(parts[1:]) if len(parts) > 1 else ""
    result = f"{prefix}{bullet} {first_line}"
    if rest:
        result += "\n" + rest
    return result


def _table_to_md(table: Tag) -> str:
    """Convert an HTML <table> to a Markdown table."""
    rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        cells: list[str] = []
        for cell in tr.find_all(["th", "td"]):
            cells.append(_collapse(_extract_inline(cell)))
        if cells:
            rows.append(cells)

    if not rows:
        return ""

    ncols = max(len(r) for r in rows)
    for r in rows:
        while len(r) < ncols:
            r.append("")

    lines: list[str] = []
    lines.append("| " + " | ".join(rows[0]) + " |")
    lines.append("| " + " | ".join(["---"] * ncols) + " |")
    for row in rows[1:]:
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Top-level parsing: user vs assistant turns
# ---------------------------------------------------------------------------

def _find_conversation_container(soup: BeautifulSoup) -> Tag | None:
    """Locate the main conversation container div (flex-direction: column; max-width: 710px)."""
    for div in soup.find_all("div"):
        style = div.get("style", "")
        if "flex-direction: column" in style and "max-width: 710px" in style:
            return div
    return None


def _is_user_turn(child: Tag) -> bool:
    """Return True if this child div wraps a user message bubble."""
    bg_div = child.find(
        "div",
        style=lambda s: s and "background-color: var(--ca-bacTerTra)" in s,
    )
    return bg_div is not None


def _is_assistant_turn(child: Tag) -> bool:
    """Return True if this child div wraps a notion-shared-chat-markdown block."""
    return child.find("div", class_="notion-shared-chat-markdown") is not None


def _extract_user_text(child: Tag) -> str:
    """Extract text from a user message bubble."""
    bg_div = child.find(
        "div",
        style=lambda s: s and "background-color: var(--ca-bacTerTra)" in s,
    )
    if bg_div is None:
        return ""
    # User messages can contain pre/code blocks (e.g. fenced code)
    parts: list[str] = []
    for el in bg_div.children:
        if isinstance(el, NavigableString):
            text = str(el).strip()
            if text:
                parts.append(text)
        elif isinstance(el, Tag):
            if el.name == "pre":
                code = el.find("code")
                text = code.get_text() if code else el.get_text()
                parts.append(f"```\n{text}\n```")
            elif el.name:
                text = " ".join(el.get_text().split())
                if text:
                    parts.append(text)
    return "\n\n".join(parts) if parts else ""


def _extract_assistant_blocks(child: Tag) -> list[str]:
    """Extract notion-shared-chat-markdown content as Markdown lines."""
    md_div = child.find("div", class_="notion-shared-chat-markdown")
    if md_div is None:
        return []

    lines: list[str] = []
    for block in md_div.children:
        if isinstance(block, Tag) and block.name:
            md = _block_to_md(block)
            if md is not None:
                lines.append(md)
    return lines


def parse_shared_chat(html: str, records: list[dict] | None = None, *, link_prefix: str = "") -> str:
    """Parse Notion shared-chat HTML and return a Markdown transcript."""
    soup = BeautifulSoup(html, "html.parser")
    rebase_html_links(soup, link_prefix)

    container = _find_conversation_container(soup)
    if container is None:
        # Fallback: treat the whole body as the container
        container = soup.body or soup

    children = [c for c in container.children if isinstance(c, Tag) and c.name]

    md_parts: list[str] = []

    for child in children:
        if _is_user_turn(child):
            text = _extract_user_text(child)
            if text.strip():
                md_parts.append(f"# User\n\n{text}")
                if records is not None:
                    records.append({"role": "user", "text": text})

        elif _is_assistant_turn(child):
            blocks = _extract_assistant_blocks(child)
            if blocks:
                md_parts.append(f"# Assistant\n\n" + "\n\n".join(blocks))
                if records is not None:
                    records.append({"role": "assistant", "text": "\n\n".join(blocks)})

    return "\n\n---\n\n".join(md_parts) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Convert Notion shared-chat HTML export to Markdown.",
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to the Notion shared-chat HTML file.",
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Output Markdown path. Defaults to a new export under .cache/chat-exports/notion-shared-html/ in the repository.",
    )
    args = parser.parse_args()

    input_path: Path = args.input
    if not input_path.exists():
        print(f"Error: file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    html = input_path.read_text(encoding="utf-8")
    with html_export_destination(input_path, "notion-shared-html", args.output) as (output_path, prefix):
        records = []
        md = parse_shared_chat(html, records=records, link_prefix=prefix)

        save_html_export(input_path, output_path, md, records)
    print(f"Wrote {len(md):,} chars → {output_path}")


if __name__ == "__main__":
    main()
