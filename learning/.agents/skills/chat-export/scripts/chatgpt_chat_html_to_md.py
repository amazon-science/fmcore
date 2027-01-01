#!/usr/bin/env python3
"""Export a saved chatgpt.com chat page (Save Page As... HTML) to Markdown.

DOM structure this relies on (chatgpt.com, Nov 2026):

- Each turn is a ``[data-turn-key]`` element. Inside it, an ``h4`` with
  ``data-conversation-role="user"|"assistant"`` precedes each message.
- User text: ``.whitespace-pre-wrap`` inside the user message block.
- Assistant replies use the "Dil" renderer: ``[data-dil-response]`` whose
  elements carry ``data-d-component`` = title | text | list | list-item |
  table | table-row | table-cell | box | row | image | caption | divider |
  popover-trigger (citation pill, or inline link when it wraps an ``<a>``).
  Older replies may use plain ``.markdown`` HTML; that is handled too.
- ``<time datetime=...>`` separators give turn timestamps.

CAVEAT: chatgpt.com virtualizes the transcript. "Save Page As" only captures
turns that were rendered on screen, so long chats often contain just the last
turn or two. Scroll through the whole chat (or use print view) before saving.

Usage:
    python .agents/skills/chat-export/scripts/chatgpt_chat_html_to_md.py "chat.html" [-o out.md]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag

from chat_turns import html_export_destination, rebase_html_links, save_html_export

UTM_RE = re.compile(r"[?&]utm_source=chatgpt\.com$")

# --- helpers ---


def comp(el) -> str | None:
    return el.get("data-d-component") if isinstance(el, Tag) else None


def squash(text: str) -> str:
    return re.sub(r"[ \t\xa0]+", " ", text).strip()


def pill_md(trigger: Tag) -> str:
    """A popover-trigger is either an inline link or a source pill."""
    a = trigger.find("a", href=True)
    if a is not None:
        href = UTM_RE.sub("", a["href"])
        return f"[{squash(a.get_text(' ', strip=True))}]({href})"
    label = squash(trigger.get_text(" ", strip=True))
    # Source pills only store the site name; the URL lives in a popover
    # that is not rendered into the saved HTML.
    return f" *(source: {label})*" if label else ""


def is_favicon(img: Tag) -> bool:
    return img.find_parent(attrs={"data-d-component": "favicon"}) is not None


def image_md(img: Tag) -> str:
    alt = squash(img.get("alt", "")).replace("[", "(").replace("]", ")")
    return f"![{alt}]({img.get('src', '')})"


def inline(el) -> str:
    if isinstance(el, NavigableString):
        return str(el).replace("\xa0", " ")
    if not isinstance(el, Tag) or el.name in ("svg", "button", "style", "script"):
        return ""
    if comp(el) == "popover-trigger":
        return pill_md(el)
    if el.name == "img":
        return "" if is_favicon(el) else image_md(el)
    inner = "".join(inline(c) for c in el.children)
    if el.name in ("strong", "b"):
        return f"**{inner.strip()}**" if inner.strip() else ""
    if el.name in ("em", "i"):
        return f"*{inner.strip()}*" if inner.strip() else ""
    if el.name == "code":
        return f"`{el.get_text()}`"
    if el.name == "a" and el.get("href"):
        return f"[{inner.strip()}]({UTM_RE.sub('', el['href'])})"
    if el.name == "br":
        return "  \n"
    return inner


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
    ordered = lst.name == "ol" or lst.get("data-d-marker") == "number"
    lines = []
    for n, li in enumerate(lst.find_all("li", recursive=False), 1):
        marker = f"{n}." if ordered else "-"
        parts = [inline(c) + (" " if getattr(c, "name", None) == "p" else "")
                 for c in li.children if getattr(c, "name", None) not in ("ul", "ol")]
        lines.append("  " * depth + f"{marker} {squash(''.join(parts))}")
        for sub in li.find_all(["ul", "ol"], recursive=False):
            lines.append(list_md(sub, depth + 1))
    return "\n".join(lines)


def row_md(row: Tag) -> str:
    """Dil rows: image+text cards, stat lines, or key/value pairs."""
    kids = row.find_all(recursive=False)
    if row.find("img") is not None and any(not is_favicon(i) for i in row.find_all("img")):
        return blocks_md(row)
    texts = [squash(inline(k)) for k in kids]
    texts = [t for t in texts if t]
    sep = ": " if row.get("data-d-justify") == "between" else " "
    return sep.join(texts)


def heading_md(el: Tag) -> str:
    # Turn/role headings use ## and ###, so reply headings start at ####.
    level = min(6, int(el.name[1]) + 3)
    return "#" * level + " " + squash(el.get_text(" ", strip=True))


def blocks_md(container: Tag) -> str:
    """Convert the children of a block container to Markdown blocks."""
    out = []
    for el in container.find_all(recursive=False):
        c, name = comp(el), el.name
        if name and re.fullmatch(r"h[1-6]", name):
            out.append(heading_md(el))
        elif name in ("ul", "ol"):
            out.append(list_md(el))
        elif name == "table":
            out.append(table_md(el))
        elif c == "table":
            out.append(table_md(el.find("table")))
        elif c == "row":
            out.append(row_md(el))
        elif c == "divider" or name == "hr":
            continue
        elif c == "image":
            imgs = [i for i in el.find_all("img") if not is_favicon(i)]
            out.extend(image_md(i) for i in imgs)
        elif name == "pre":
            out.append(f"```\n{el.get_text().rstrip()}\n```")
        elif name == "blockquote":
            out.append("\n".join("> " + ln for ln in blocks_md(el).splitlines()))
        elif name in ("p", "span") or c in ("text", "caption"):
            out.append(squash(inline(el)))
        else:  # generic wrappers (div / box)
            out.append(blocks_md(el))
    return "\n\n".join(b for b in out if b and b.strip())


def message_md(role: str, block: Tag) -> str:
    if role == "user":
        parts = [squash(t.get_text()) for t in block.select(".whitespace-pre-wrap")]
        return "\n\n".join(p for p in parts if p)
    parts = []
    for root in block.select("[data-dil-response]"):
        parts.append(blocks_md(root))
    if not parts:  # classic renderer
        for md in block.select(".markdown"):
            parts.append(blocks_md(md))
    return "\n\n".join(p for p in parts if p)


def parse_chat(html: str, *, link_prefix: str = "") -> dict:
    soup = BeautifulSoup(html, "lxml")
    rebase_html_links(soup, link_prefix)
    for s in soup.find_all(["script", "style"]):
        s.decompose()
    title = soup.title.get_text(strip=True) if soup.title else "ChatGPT chat"
    msgs, pending_time = [], None
    for el in soup.find_all(["time", "h4"]):
        if el.name == "time":
            pending_time = el.get("datetime")
            continue
        role = el.get("data-conversation-role")
        if role not in ("user", "assistant"):
            continue
        text = message_md(role, el.parent)
        msgs.append({"role": role, "time": pending_time, "text": text})
        pending_time = None
    return {"title": title, "messages": msgs}



def to_markdown(chat: dict) -> str:
    out = [f"# {chat['title']}", ""]
    turn = 0
    for msg in chat["messages"]:
        if msg["role"] == "user":
            turn += 1
            out += ["---", "", f"## Turn {turn}"]
        head = "### User" if msg["role"] == "user" else "### ChatGPT"
        if msg["time"]:
            head += f" ({msg['time']})"
        out += ["", head, "", msg["text"], ""]
    return "\n".join(out).rstrip() + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("html", type=Path, help="Saved chatgpt.com chat HTML file")
    ap.add_argument("-o", "--output", type=Path,
                    help="Output Markdown path. Defaults to a new export under .cache/chat-exports/chatgpt/ in the repository.")
    args = ap.parse_args()
    with html_export_destination(args.html, "chatgpt", args.output) as (out, prefix):
        chat = parse_chat(args.html.read_text(encoding="utf-8", errors="replace"), link_prefix=prefix)
        if not chat["messages"]:
            print("No messages found (data-conversation-role headings).", file=sys.stderr)
            return 1
        save_html_export(args.html, out, to_markdown(chat), chat["messages"])
    n_user = sum(m["role"] == "user" for m in chat["messages"])
    print(f"Wrote {out} ({n_user} turns, {len(chat['messages'])} messages)")
    if n_user < 2:
        print("WARNING: only the rendered (virtualized) turns were saved; "
              "earlier turns are not in this HTML.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
