#!/usr/bin/env python3
"""Export a saved claude.ai chat page (Save Page As... HTML) to Markdown.

DOM structure this relies on (claude.ai, Nov 2026):

- Each turn is a ``[data-transcript-row]`` element, alternating user/assistant.
- User text lives in ``[data-testid="user-message"]``.
- Assistant replies are ``[data-cds="AssistantMessage"]``. Their first child div
  holds an ordered sequence of blocks:
    * ``[data-cds="TurnStatus"]``: a tool/thinking status line ("Read 6 pages",
      "Searched the web"), optionally with source links.
    * ``div.contents > [data-cds="Prose"] .standard-markdown``: reply text.
    * anything else (e.g. "Create a spreadsheet" suggestion buttons) is skipped.
- Inline citations are pills: ``span[data-not-prose] a[href]``.
- ``<time datetime=...>`` gives the message timestamp when present.

Usage:
    python .agents/skills/chat-export/scripts/claude_chat_html_to_md.py "chat.html" [-o out.md] [--no-status]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

from bs4 import BeautifulSoup, NavigableString, Tag

from chat_turns import html_export_destination, rebase_html_links, save_html_export

# Private-use-area glyphs are icon-font characters (chevrons, copy icons, ...).
PUA_RE = re.compile(r"[\ue000-\uf8ff]")

# --- helpers ---


def clean(text: str) -> str:
    return PUA_RE.sub("", text).replace("\xa0", " ")


def citation_md(span: Tag) -> str:
    """Render a citation pill group as ` [label](url)` links."""
    links = []
    for a in span.find_all("a", href=True):
        label = clean(a.get_text(" ", strip=True)).strip() or urlparse(a["href"]).netloc
        links.append(f"[{label}]({a['href']})")
    return (" " + " ".join(links)) if links else ""


def inline(el: Tag | NavigableString) -> str:
    """Convert inline HTML (p, li, td contents) to Markdown."""
    if isinstance(el, NavigableString):
        return clean(str(el))
    if el.has_attr("data-not-prose"):
        return citation_md(el)
    if el.name in ("ul", "ol", "table", "div"):
        return ""  # block children are handled by block()
    inner = "".join(inline(c) for c in el.children)
    if el.name in ("strong", "b"):
        return f"**{inner.strip()}**" if inner.strip() else ""
    if el.name in ("em", "i"):
        return f"*{inner.strip()}*" if inner.strip() else ""
    if el.name == "code":
        return f"`{el.get_text()}`"
    if el.name == "a" and el.get("href"):
        href, text = el["href"], inner.strip()
        return f"<{href}>" if text in ("", href) else f"[{text}]({href})"
    if el.name == "br":
        return "  \n"
    return inner


def squash(text: str) -> str:
    return re.sub(r"[ \t]+", " ", text).strip()


def table_md(table: Tag) -> str:
    rows = []
    for tr in table.find_all("tr"):
        cells = [squash(inline(c)).replace("|", "\\|") for c in tr.find_all(["th", "td"])]
        rows.append("| " + " | ".join(cells) + " |")
    if not rows:
        return ""
    ncols = rows[0].count(" | ") + 1
    rows.insert(1, "|" + "---|" * ncols)
    return "\n".join(rows)


def list_md(lst: Tag, depth: int = 0) -> str:
    lines = []
    start = int(lst.get("start", 1) or 1)
    for n, li in enumerate(lst.find_all("li", recursive=False), start):
        marker = f"{n}." if lst.name == "ol" else "-"
        pad = "  " * depth
        # Loose items (<li><p>a</p><p>b</p></li>) need a space between paragraphs.
        parts = [inline(c) + (" " if getattr(c, "name", None) == "p" else "")
                 for c in li.children]
        text = squash("".join(parts))
        lines.append(f"{pad}{marker} {text}")
        for sub in li.find_all(["ul", "ol"], recursive=False):
            lines.append(list_md(sub, depth + 1))
    return "\n".join(lines)


def blocks_md(container: Tag) -> str:
    """Convert a .standard-markdown container to Markdown paragraphs."""
    out = []
    for el in container.find_all(recursive=False):
        name = el.name
        if name and re.fullmatch(r"h[1-6]", name):
            # Turn/role headings use ## and ###, so reply headings start at ####.
            level = min(6, max(4, int(name[1]) + 1))
            out.append("#" * level + " " + squash(inline(el)))
        elif name in ("ul", "ol"):
            out.append(list_md(el))
        elif name == "table":
            out.append(table_md(el))
        elif name == "pre":
            code = el.find("code")
            lang = ""
            for c in (code.get("class") or []) if code else []:
                if c.startswith("language-"):
                    lang = c[len("language-"):]
            out.append(f"```{lang}\n{el.get_text().rstrip()}\n```")
        elif name == "blockquote":
            inner = blocks_md(el) or squash(inline(el))
            out.append("\n".join("> " + ln for ln in inner.splitlines()))
        elif name == "hr":
            out.append("---")
        elif name == "div":  # wrappers such as div.md-table-scroll
            out.append(blocks_md(el))
        else:
            out.append(squash(inline(el)))
    return "\n\n".join(b for b in out if b.strip())


def status_md(ts: Tag) -> str:
    """Render a TurnStatus block (tool use / thinking line) as a quote line."""
    label_el = ts.select_one("[data-morph-key]")
    label = squash(clean(label_el.get_text(" ", strip=True))) if label_el else ""
    links = [a["href"] for a in ts.find_all("a", href=True)]
    # Collapsed preview text (e.g. "I'll dig into his site...") sits in div.h-0.
    preview = [squash(clean(d.get_text(" ", strip=True)))
               for d in ts.find_all("div") if "h-0" in (d.get("class") or [])]
    line = f"> *[{label or 'status'}]*"
    if links:
        line += " " + ", ".join(f"<{u}>" for u in links)
    for p in preview:
        if p:
            line += f"\n>\n> {p}"
    return line


def parse_row(row: Tag, with_status: bool) -> dict | None:
    t = row.find("time")
    ts = t.get("datetime") if t else None
    user = row.select_one('[data-testid="user-message"]')
    if user is not None:
        body = user.select_one("div.contents") or user
        return {"role": "user", "time": ts, "text": blocks_md(body)}
    msg = row.select_one('[data-cds="AssistantMessage"]')
    if msg is None:
        return None
    seq = msg.find("div", recursive=False)
    parts = []
    for ch in (seq.find_all(recursive=False) if seq else []):
        if ch.get("data-cds") == "TurnStatus":
            if with_status:
                parts.append(status_md(ch))
        elif ch.select_one('[data-cds="Prose"]') is not None:
            for md in ch.select(".standard-markdown"):
                parts.append(blocks_md(md))
        # other children (suggestion buttons like "Create a spreadsheet") skipped
    return {"role": "assistant", "time": ts, "text": "\n\n".join(p for p in parts if p)}


def parse_chat(html: str, with_status: bool = True, *, link_prefix: str = "") -> dict:
    soup = BeautifulSoup(html, "lxml")
    rebase_html_links(soup, link_prefix)
    title = soup.title.get_text(strip=True) if soup.title else "Claude chat"
    title = re.sub(r"\s*-\s*Claude\s*$", "", title)
    m = re.search(r"saved from url=\(\d+\)(\S+)", html[:2000])
    url = m.group(1).rstrip("->").strip() if m else None
    msgs = [p for r in soup.select("[data-transcript-row]")
            if (p := parse_row(r, with_status))]
    return {"title": title, "url": url, "messages": msgs}


def to_markdown(chat: dict) -> str:
    out = [f"# {chat['title']}", ""]
    if chat["url"]:
        out += [f"Source: <{chat['url']}>", ""]
    turn = 0
    for msg in chat["messages"]:
        if msg["role"] == "user":
            turn += 1
            out += ["---", "", f"## Turn {turn}"]
            head = "### User"
        else:
            head = "### Claude"
        if msg["time"]:
            head += f" ({msg['time']})"
        out += ["", head, "", msg["text"], ""]
    return "\n".join(out).rstrip() + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("html", type=Path, help="Saved claude.ai chat HTML file")
    ap.add_argument("-o", "--output", type=Path,
                    help="Output Markdown path. Defaults to a new export under .cache/chat-exports/claude-ai/ in the repository.")
    ap.add_argument("--no-status", action="store_true",
                    help="Omit tool/thinking status lines")
    args = ap.parse_args()

    with html_export_destination(args.html, "claude-ai", args.output) as (out, prefix):
        chat = parse_chat(args.html.read_text(encoding="utf-8", errors="replace"),
                          with_status=not args.no_status, link_prefix=prefix)
        if not chat["messages"]:
            print("No [data-transcript-row] messages found.", file=sys.stderr)
            return 1
        save_html_export(args.html, out, to_markdown(chat), chat["messages"])
    n_user = sum(m["role"] == "user" for m in chat["messages"])
    print(f"Wrote {out} ({n_user} turns, {len(chat['messages'])} messages)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

