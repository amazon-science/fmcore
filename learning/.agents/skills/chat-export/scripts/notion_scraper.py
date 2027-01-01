#!/usr/bin/env python3
"""
Notion AI Chat HTML → Markdown converter.

Usage:
    python .agents/skills/chat-export/scripts/notion_scraper.py <notion-chat-file.html> [-o output.md]

Parses the DOM exported from a Notion AI chat and produces a clean Markdown
transcript with user/assistant turns, inline formatting (bold, italic),
headings, bullet lists, numbered lists, quotes, code blocks, tables, edit
references, links, and dividers.

Two DOM variants are supported:

1. **Shared-chat export** — turns are marked by ``data-agent-chat-user-step-id``
   (user) and ``data-content-editable-root`` (assistant), and content blocks
   carry ``notion-*-block`` classes.
2. **Saved app page** ("Save Page As" from a logged-in Notion tab) — turns are
   marked by ``data-agent-service-find-row`` and their role is encoded in the
   row's ``justify-content`` style. Content is plain semantic HTML (``p``,
   ``h2``, ``ul``, ``table``, ...) with no Notion block classes, so it is
   rendered structurally rather than through block selectors.
"""

import argparse
import re
import sys
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag

from chat_turns import html_export_destination, rebase_html_links, save_html_export

# Timestamp rows such as "October 4 at 10:13 PM" appear as standalone rows in
# the saved app page and also inside each user bubble.
_TS_RE = re.compile(
    r"^(January|February|March|April|May|June|July|August|September|October|"
    r"November|December)\s+\d{1,2}\s+at\s+\d{1,2}:\d{2}\s*(AM|PM)$"
)


# ---------------------------------------------------------------------------
# Inline text extraction
# ---------------------------------------------------------------------------

def _extract_inline(node: Tag) -> str:
    """Recursively extract text from a node, converting inline formatting.

    Returns raw text with possible HTML-indentation whitespace; the caller
    is responsible for collapsing whitespace at the block level.
    """
    parts: list[str] = []
    for child in node.children:
        if isinstance(child, NavigableString):
            # Notion uses zero-width spaces around some rendered tokens.
            parts.append(str(child).replace("\u200b", ""))
        elif isinstance(child, Tag):
            child_classes = set(child.get("class", []))

            # Preserve explicit line breaks.
            if child.name == "br":
                parts.append("\n")
                continue

            # Notion renders equations twice: once as MathML and once as
            # visible KaTeX HTML. Prefer the original TeX annotation so the
            # Markdown contains one faithful, non-duplicated expression.
            if "notion-text-equation-token" in child_classes:
                annotation = child.find("annotation", attrs={"encoding": "application/x-tex"})
                if annotation:
                    parts.append(f"${annotation.get_text(strip=True)}$")
                else:
                    parts.append(_collapse(child.get_text(" ", strip=True)))
                continue

            if child.name == "math":
                annotation = child.find("annotation", attrs={"encoding": "application/x-tex"})
                if annotation:
                    parts.append(f"${annotation.get_text(strip=True)}$")
                else:
                    parts.append(_collapse(child.get_text(" ", strip=True)))
                continue

            # Inline code is represented by a wrapper div in Notion exports.
            if child.name == "code" or "notion-inline-code-container" in child_classes:
                # Code content is literal: do not carry bold/italic markers
                # from the styled Notion token into the fenced Markdown.
                inner = _collapse(child.get_text(" ", strip=True).replace("\u200b", ""))
                if inner:
                    parts.append(f"`{inner}`")
                continue

            # Preserve destination URLs for linked source names and page
            # mentions instead of retaining only their visible labels.
            if child.name == "a":
                if "notion-page-mention-token" in child_classes:
                    # Page mentions contain separate emoji/title spans with
                    # no literal whitespace between them in the HTML.
                    inner = _collapse(child.get_text(" ", strip=True))
                else:
                    inner = _collapse(_extract_inline(child))
                href = child.get("href")
                if inner and href:
                    parts.append(f"[{inner}]({href})")
                elif inner:
                    parts.append(inner)
                elif href:
                    # Citation tokens in the saved app page are icon-only
                    # anchors; keep the target as a footnote marker.
                    parts.append(f"[^{href}]")
                continue

            style = child.get("style", "")
            text = _extract_inline(child)
            if not text.strip():
                # Keep whitespace-only fragments so spacing is preserved
                parts.append(text)
                continue
            is_bold = (
                child.name in {"b", "strong"}
                or "font-weight:600" in style
                or "font-weight: 600" in style
            )
            is_italic = (
                child.name in {"i", "em"}
                or "font-style:italic" in style
                or "font-style: italic" in style
            )
            inner = " ".join(text.split())  # collapse whitespace inside the span
            if is_bold:
                # A bold span nested inside bold text would otherwise emit
                # "****"; the outer emphasis already covers the inner text.
                inner = f"**{inner.replace('**', '')}**"
            if is_italic:
                inner = f"*{inner}*"
            # Adjacent bold siblings (Notion often splits a bold phrase at a
            # date token) would otherwise meet as "**...****...**". Merge them
            # into one continuous run.
            if (is_bold and not is_italic and inner.startswith("**")
                    and parts and parts[-1].endswith("**")):
                parts[-1] = parts[-1][:-2]
                inner = inner[2:]
            parts.append(inner)
    return "".join(parts)


def _collapse(text: str) -> str:
    """Collapse all runs of whitespace into single spaces and strip."""
    return " ".join(text.split())


def _leaf(block: Tag) -> Tag | None:
    """Return the editable content leaf for a Notion block, if present."""
    return block.find(attrs={"data-content-editable-leaf": "true"})


def _leaf_text(block: Tag, *, preserve_newlines: bool = False) -> str | None:
    """Extract normalized inline text from a Notion block's editable leaf."""
    leaf = _leaf(block)
    if leaf is None:
        return None

    text = _extract_inline(leaf).replace("\u200b", "")
    if preserve_newlines:
        # Keep deliberate line breaks (used by a few quoted blocks), while
        # removing HTML indentation around each line.
        text = "\n".join(_collapse(line) for line in text.splitlines()).strip()
    else:
        text = _collapse(text)
    return text or None


def _code_block_to_md(block: Tag) -> str | None:
    """Convert a Notion code block while preserving its whitespace."""
    leaf = _leaf(block)
    if leaf is None:
        return None

    code = leaf.get_text().replace("\u200b", "")
    # Avoid adding an accidental blank line before the closing fence, but do
    # not otherwise normalize the code's indentation or line structure.
    code = code.rstrip("\n")
    return f"```\n{code}\n```"


def _quote_to_md(block: Tag) -> str | None:
    """Convert a Notion quote block to a Markdown blockquote."""
    text = _leaf_text(block, preserve_newlines=True)
    if not text:
        return None
    return "\n".join(f"> {line}" if line else ">" for line in text.splitlines())


# ---------------------------------------------------------------------------
# Block-level extraction from Notion blocks
# ---------------------------------------------------------------------------

def _block_to_md(block: Tag) -> str | None:
    """Convert a single notion-selectable block to Markdown."""
    classes = " ".join(block.get("class", []))

    # Divider
    if "notion-divider-block" in classes:
        return "---"

    # Headings. The class suffix reflects the Notion heading level, including
    # newer exports such as notion-header_4-block.
    header_match = re.search(r"\bnotion-header_(\d+)-block\b", classes)
    if header_match:
        level = max(1, min(int(header_match.group(1)), 6))
        text = _leaf_text(block)
        return f"{'#' * level} {text}" if text else None

    # Headings: sub_header → ##, sub_sub_header → ###
    if "notion-sub_header-block" in classes:
        text = _leaf_text(block)
        return f"## {text}" if text else None

    if "notion-sub_sub_header-block" in classes:
        text = _leaf_text(block)
        return f"### {text}" if text else None

    if "notion-header-block" in classes:
        text = _leaf_text(block)
        return f"# {text}" if text else None

    # Quote
    if "notion-quote-block" in classes:
        return _quote_to_md(block)

    # Code
    if "notion-code-block" in classes:
        return _code_block_to_md(block)

    # Bulleted list
    if "notion-bulleted_list-block" in classes:
        text = _leaf_text(block)
        return f"- {text}" if text else None

    # Numbered list
    if "notion-numbered_list-block" in classes:
        num_span = block.find(class_="pseudoBefore")
        num = "1."
        if num_span:
            content = num_span.get("style", "")
            if '--pseudoBefore--content' in content:
                m = re.search(r'--pseudoBefore--content:\s*["\u0022]([^"]+)["\u0022]', content)
                if m:
                    num = m.group(1).strip()
                else:
                    m = re.search(r'--pseudoBefore--content:\s*&quot;([^&]+)&quot;', content)
                    if m:
                        num = m.group(1).strip()
        text = _leaf_text(block)
        return f"{num} {text}" if text else None

    # Table
    if "notion-table-block" in classes:
        table = block.find("table")
        if table:
            return _table_to_md(table)
        return None

    # Plain text block (the most common)
    if "notion-text-block" in classes:
        return _leaf_text(block)

    # Edit-reference cards are visible in the exported chat and may contain
    # the title/action of a generated Notion page. Capture their visible text
    # rather than silently dropping the block.
    if "notion-edit_reference-block" in classes:
        text = _collapse(block.get_text(" ", strip=True))
        return f"> **Notion edit reference:** {text}" if text else None

    # Last-resort fallback: retain visible content for any future Notion block
    # type instead of omitting it from the transcript.
    text = _leaf_text(block)
    if text:
        return text
    text = _collapse(block.get_text(" ", strip=True))
    return text or None


def _table_to_md(table: Tag) -> str:
    """Convert an HTML <table> to a Markdown table."""
    rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        cells: list[str] = []
        for cell in tr.find_all(["th", "td"]):
            leaf = _leaf(cell)
            if leaf is not None:
                text = _collapse(_extract_inline(leaf))
            else:
                # Saved app pages have no editable leaf; render the cell's
                # inline markup directly so links and bold survive.
                text = _collapse(_extract_inline(cell))
            # Escape table syntax without losing the cell's content.
            cells.append(text.replace("|", r"\|").replace("\n", "<br>"))
        if cells:
            rows.append(cells)

    if not rows:
        return ""

    # Determine max column count across all rows
    ncols = max(len(r) for r in rows)
    # Pad short rows
    for r in rows:
        while len(r) < ncols:
            r.append("")

    lines: list[str] = []
    # First row is the header
    lines.append("| " + " | ".join(rows[0]) + " |")
    lines.append("| " + " | ".join(["---"] * ncols) + " |")
    for row in rows[1:]:
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Saved app page: structural rendering (no notion-* block classes)
# ---------------------------------------------------------------------------

_APP_BLOCK_TAGS = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "li",
                   "table", "pre", "blockquote", "hr"}

# Reusable empty wrapper used by ``_inline_of`` to force child-level rendering.
_INLINE_WRAPPER = BeautifulSoup("<span></span>", "html.parser").span


def _inline_of(node: Tag | NavigableString) -> str:
    """Inline Markdown for a node, whether it is a string or an element.

    ``_extract_inline`` applies formatting to a node's *children*, so a node
    passed in directly (for example an ``<a>`` that is a direct child of a
    list item) would otherwise lose its own link target or styling. Render it
    through a throwaway wrapper so the same child-level rules apply.
    """
    if isinstance(node, NavigableString):
        return str(node).replace("\u200b", "")
    wrapper = _INLINE_WRAPPER.__copy__()
    wrapper.append(node.__copy__())
    return _extract_inline(wrapper)


def _li_inline(li: Tag) -> str:
    """Inline text of a list item, excluding any nested list."""
    parts: list[str] = []
    for child in li.children:
        if isinstance(child, Tag) and child.name in {"ul", "ol"}:
            continue
        parts.append(_inline_of(child))
    # Children are rendered independently, so adjacent bold runs still meet as
    # "****"; merge them once the item's inline text is assembled.
    return _collapse("".join(parts)).replace("****", "")


def _render_block(block: Tag, depth: int = 0) -> str | None:
    """Render one semantic HTML block from a saved app page to Markdown."""
    name = block.name
    indent = "  " * depth

    if name == "hr":
        return "---"

    if re.fullmatch(r"h[1-6]", name):
        text = _collapse(_extract_inline(block))
        return f"{'#' * int(name[1])} {text}" if text else None

    if name == "p":
        text = _collapse(_extract_inline(block))
        return text or None

    if name in {"ul", "ol"}:
        lines: list[str] = []
        for i, li in enumerate(block.find_all("li", recursive=False), start=1):
            marker = "-" if name == "ul" else f"{i}."
            lines.append(f"{indent}{marker} {_li_inline(li)}".rstrip())
            for nested in li.find_all(["ul", "ol"], recursive=False):
                sub = _render_block(nested, depth + 1)
                if sub:
                    lines.append(sub)
        return "\n".join(lines) if lines else None

    if name == "table":
        return _table_to_md(block)

    if name == "pre":
        code = block.get_text().replace("\u200b", "").rstrip("\n")
        return f"```\n{code}\n```"

    if name == "blockquote":
        text = _collapse(_extract_inline(block))
        if not text:
            return None
        return "\n".join(f"> {line}" if line else ">" for line in text.splitlines())

    text = _collapse(_extract_inline(block))
    return text or None


def _md_from_html(root: Tag) -> str:
    """Render the outermost semantic blocks under ``root`` as Markdown."""
    blocks = [el for el in root.find_all(True) if el.name in _APP_BLOCK_TAGS]
    emitted: list[Tag] = []
    out: list[str] = []
    for block in blocks:
        if any(parent in emitted for parent in block.parents):
            continue
        emitted.append(block)
        md = _render_block(block)
        if md:
            out.append(md)
    if out:
        return "\n\n".join(out)
    return _collapse(_extract_inline(root))


# ---------------------------------------------------------------------------
# Top-level parsing: user vs assistant turns
# ---------------------------------------------------------------------------

def _extract_user_date(user_step_div: Tag) -> str | None:
    """Try to find the date label near a user turn (e.g. 'Apr 13')."""
    for desc in user_step_div.descendants:
        if not isinstance(desc, Tag):
            continue
        style = desc.get("style", "")
        if "font-size: 12px" not in style or "color: var(--c-texTer)" not in style:
            continue
        text = desc.get_text(strip=True)
        # Full timestamps ("October 4 at 10:13 PM") exceed a naive length bound,
        # so recognise them explicitly as well as short date labels.
        if text and (_TS_RE.match(text) or len(text) < 20):
            return text
    return None


def _app_row_role(row: Tag) -> str:
    """Saved app pages encode the author by alignment: right = user."""
    style = row.get("style") or ""
    return "user" if "flex-end" in style else "assistant"


def _app_row_nodes(row: Tag) -> list[Tag]:
    """Outermost elements carrying the row's actual message text."""
    hits = [el for el in row.find_all(True)
            if "user-select: text" in (el.get("style") or "")]
    nodes: list[Tag] = []
    for el in hits:
        if any(parent in nodes for parent in el.parents):
            continue
        nodes.append(el)
    return nodes


def _format_messages(messages: list[dict], records: list[dict] | None = None) -> str:
    """Render collected turns as a Markdown transcript."""
    parts: list[str] = []
    if records is not None:
        records.extend({**msg, "text": msg["text"].replace("****", "")} for msg in messages)
    for msg in messages:
        # Adjacent bold runs can still meet as "****" wherever a message is
        # rendered child-by-child (list items, user bubbles); collapse them.
        text = msg["text"].replace("****", "")
        if msg["role"] == "user":
            date_str = f" ({msg['date']})" if msg.get("date") else ""
            parts.append(f"# User{date_str}\n\n{text}")
        elif msg["role"] == "meta":
            # Tool/status rows are not messages; keep them as italic notes.
            parts.append(f"*{text}*")
        else:
            parts.append(f"# Assistant\n\n{text}")
    return "\n\n---\n\n".join(parts) + "\n"


def _parse_app_page(soup: BeautifulSoup, records: list[dict] | None = None) -> str:
    """Parse a saved Notion app page into a Markdown transcript."""
    rows = soup.find_all(attrs={"data-agent-service-find-row": True})
    messages: list[dict] = []
    pending_ts: str | None = None

    for row in rows:
        nodes = _app_row_nodes(row)
        if not nodes:
            text = _collapse(row.get_text(" ", strip=True))
            if not text:
                continue
            if _TS_RE.match(text):
                pending_ts = text
            else:
                messages.append({"role": "meta", "text": text})
            continue

        if _app_row_role(row) == "user":
            body = "\n".join(
                "\n".join(_collapse(line) for line in _inline_of(n).splitlines())
                for n in nodes
            ).strip()
            if not body:
                continue
            messages.append({
                "role": "user",
                "text": body,
                "date": _extract_user_date(row) or pending_ts,
            })
            pending_ts = None
            continue

        body = "\n\n".join(md for md in (_md_from_html(n) for n in nodes) if md)
        if body:
            messages.append({"role": "assistant", "text": body})

    return _format_messages(messages, records)


def parse_notion_chat(html: str, records: list[dict] | None = None, *, link_prefix: str = "") -> str:
    """Parse Notion AI chat HTML and return a Markdown transcript."""
    soup = BeautifulSoup(html, "html.parser")
    rebase_html_links(soup, link_prefix)

    # Saved app pages carry neither user-step nor editable-root markers; they
    # expose one data-agent-service-find-row per turn instead.
    if not soup.find_all(attrs={"data-agent-chat-user-step-id": True}) and \
            soup.find(attrs={"data-agent-service-find-row": True}):
        return _parse_app_page(soup, records)

    messages: list[dict] = []

    # Strategy: walk the top-level structure.
    # User messages: divs with data-agent-chat-user-step-id
    # Assistant messages: divs with data-content-editable-root="true"
    #
    # The DOM alternates: user-step → assistant-response → user-step → ...
    # We collect them in document order and pair them.

    # Collect all user step containers and assistant content roots in order
    all_user_steps = soup.find_all(attrs={"data-agent-chat-user-step-id": True})
    all_assistant_roots = soup.find_all(attrs={"data-content-editable-root": "true"})

    # Build ordered list of (type, element) by their position in the document
    elements = []
    for el in all_user_steps:
        elements.append(("user", el))
    for el in all_assistant_roots:
        elements.append(("assistant", el))

    # Sort by document order using sourceline and sourcepos if available,
    # otherwise fall back to the order they appear in the combined list.
    # BeautifulSoup with html.parser doesn't always set sourceline,
    # so we use a position-finding approach instead.
    positions = {id(tag): index for index, tag in enumerate(soup.descendants)}

    def _doc_position(tag: Tag) -> int:
        return positions.get(id(tag), float("inf"))

    elements.sort(key=lambda x: _doc_position(x[1]))

    # Now process in order
    for kind, el in elements:
        if kind == "user":
            # Extract user message text
            leaf = el.find(attrs={"data-content-editable-leaf": "true"})
            if leaf:
                text = leaf.get_text(separator=" ", strip=False)
                # Normalize whitespace (the HTML has line breaks for wrapping)
                text = " ".join(text.split())
                date = _extract_user_date(el)
                messages.append({
                    "role": "user",
                    "text": text.strip(),
                    "date": date,
                })
        elif kind == "assistant":
            # Collect all notion-selectable blocks inside this root.
            # Use recursive=False-like filtering: skip blocks that are nested
            # inside another notion-selectable block (e.g. inner table blocks).
            blocks = el.find_all(
                class_=lambda c: c and "notion-selectable" in c
            )
            # Deduplicate: skip a block if any of its ancestors (up to el)
            # is also in the block set.
            block_set = set(id(b) for b in blocks)
            top_blocks = []
            for block in blocks:
                parent = block.parent
                is_nested = False
                while parent and parent is not el:
                    if id(parent) in block_set:
                        is_nested = True
                        break
                    parent = parent.parent
                if not is_nested:
                    top_blocks.append(block)

            lines: list[str] = []
            for block in top_blocks:
                md = _block_to_md(block)
                if md is not None:
                    lines.append(md)
            if lines:
                messages.append({
                    "role": "assistant",
                    "text": "\n\n".join(lines),
                })

    return _format_messages(messages, records)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Convert Notion AI chat HTML export to Markdown.",
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to the Notion chat HTML file.",
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Output Markdown path. Defaults to a new export under .cache/chat-exports/notion-html/ in the repository.",
    )
    args = parser.parse_args()

    input_path: Path = args.input
    if not input_path.exists():
        print(f"Error: file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    html = input_path.read_text(encoding="utf-8")
    with html_export_destination(input_path, "notion-html", args.output) as (output_path, prefix):
        records = []
        md = parse_notion_chat(html, records=records, link_prefix=prefix)

        save_html_export(input_path, output_path, md, records)
    print(f"Wrote {len(md):,} chars → {output_path}")


if __name__ == "__main__":
    main()
