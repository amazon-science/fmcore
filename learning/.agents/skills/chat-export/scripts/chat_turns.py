"""Shared turn counting, complete reads, and structured chat archives."""

from __future__ import annotations

DEFAULT_TURNS = 30

import argparse
from contextlib import contextmanager
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from urllib.parse import quote


def group_messages(messages):
    turns, index = [], 0
    for message in messages:
        if message["role"] == "user" or not turns:
            index += message["role"] == "user"
            turns.append({"index": index, "messages": []})
        turns[-1]["messages"].append(message)
    return turns


def choose(turns, count=DEFAULT_TURNS, first=None, last=None):
    if count < 0 or (first is not None and first < 1) or (last is not None and last < 1):
        raise ValueError("Turn counts must be nonnegative; turn ranges start at 1.")
    if first is not None and last is not None and first > last:
        raise ValueError("The first turn cannot follow the last turn.")
    if first is not None or last is not None:
        return [t for t in turns if (first is None or t["index"] >= first)
                and (last is None or t["index"] <= last)]
    return turns if count == 0 else [t for t in turns if t["index"] > 0][-count:]


def save_archive(path, turns, info=None, exclusive=False):
    path = Path(path)
    archive = Path(str(path) + ".turns.json")
    data = {"version": 1, "markdown_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "turns": turns, "info": info or {}}
    with archive.open("x" if exclusive else "w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
    return archive


@contextmanager
def html_export_destination(source: Path, provider: str, output: Path | None):
    """Choose the destination and the URL prefix for links back to the HTML’s directory."""
    directory = None
    if output is None:
        cache = Path(__file__).resolve().parents[4] / ".cache" / "chat-exports" / provider
        cache.mkdir(parents=True, exist_ok=True)
        # Leave room for the unique suffix, including for multibyte input names.
        directory = Path(tempfile.mkdtemp(prefix=source.stem[:48] + "-", dir=cache))
        output = directory / "conversation.md"
    completed = False
    try:
        source_dir = source.parent.resolve()
        destination_dir = output.parent.resolve()
        if source_dir.drive.casefold() != destination_dir.drive.casefold():
            # A relative URL cannot reach a different Windows volume.
            prefix = source_dir.as_uri().rstrip("/") + "/"
        else:
            relative = os.path.relpath(source_dir, destination_dir)
            prefix = "" if relative == "." else quote(Path(relative).as_posix()) + "/"
        yield output, prefix
        completed = output.is_file()
    finally:
        if directory is not None and not completed:
            shutil.rmtree(directory)


def rebase_html_links(soup, prefix: str):
    """Keep relative HTML links and images pointing to the same place after a move."""
    if not prefix:
        return
    for tag in soup.select("a[href], img[src]"):
        attr = "href" if tag.name == "a" else "src"
        url = tag[attr]
        if url and not url.startswith(("/", "#", "?")) and not re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:", url):
            tag[attr] = prefix + url


def save_html_export(source: Path, destination: Path, markdown: str, messages):
    destination.write_text(markdown, encoding="utf-8")
    save_archive(destination, group_messages(messages), {"source": str(source)})


def fenced(text):
    width = max([2, *(len(m) for m in re.findall(r"`+", text))]) + 1
    marker = "`" * width
    return f"{marker}\n{text}\n{marker}\n"


def render(turns, title="Chat", context=None):
    out = [f"# {title}\n"]
    if context:
        out += ["## Recorded context before the selected turns\n", *context]
    for turn in turns:
        out.append(f"\n## Turn {turn['index']}\n" if turn["index"] else "\n## Recorded preamble\n")
        for message in turn["messages"]:
            role = message["role"].replace("_", " ").title()
            phase = f" ({message['phase']})" if message.get("phase") else ""
            stamp = message.get("timestamp") or message.get("time") or message.get("date")
            phase += f" [{stamp}]" if stamp else ""
            text = message.get("text", message.get("body", ""))
            out.append(f"\n### {role}{phase}\n\n" + fenced(text))
    digest = hashlib.sha256(json.dumps(turns, ensure_ascii=False).encode()).hexdigest()
    indexes = [t["index"] for t in turns if t["index"] > 0]
    span = f"{indexes[0]}-{indexes[-1]}" if indexes else "none"
    out.append(f"\nEND CHAT EXPORT: turns {span}; count={len(indexes)}; SHA256={digest}\n")
    return "\n".join(out)


def html_messages(path, source=None):
    html = path.read_text(encoding="utf-8")
    if source is None:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")
        if soup.select("[data-conversation-role]"):
            source = "chatgpt"
        elif soup.select("[data-transcript-row]"):
            source = "claude-ai"
        elif soup.select(".notion-shared-chat-markdown"):
            source = "notion-shared"
        elif soup.select("[data-agent-service-find-row], [data-agent-chat-user-step-id]"):
            source = "notion"
        else:
            raise ValueError("Unrecognized saved chat HTML; pass --format explicitly.")
    modules = {"chatgpt": "chatgpt_chat_html_to_md", "claude-ai": "claude_chat_html_to_md",
               "notion": "notion_scraper", "notion-shared": "notion_shared_chat_scraper"}
    module = importlib.import_module(modules[source])
    if source in {"chatgpt", "claude-ai"}:
        return module.parse_chat(html)["messages"]
    messages = []
    method = module.parse_notion_chat if source == "notion" else module.parse_shared_chat
    method(html, records=messages)
    return messages


def resolve_export_path(path):
    path = Path(path).expanduser().resolve()
    old = Path(__file__).resolve().parents[4] / ".cache" / "chat-export"
    if not path.exists() and path.is_relative_to(old):
        return old.parent / "chat-exports" / path.relative_to(old)
    return path


def load_chat(path, source=None):
    path = resolve_export_path(path)
    if path.is_dir():
        path = path / ("events.jsonl" if (path / "events.jsonl").exists() else "conversation.md")
    archive = path if path.name.endswith(".turns.json") else Path(str(path) + ".turns.json")
    if archive.exists():
        data = json.loads(archive.read_text())
        markdown = Path(str(archive).removesuffix(".turns.json"))
        if hashlib.sha256(markdown.read_bytes()).hexdigest() != data["markdown_sha256"]:
            raise ValueError("The Markdown changed after its structured archive was written; re-export it.")
        return data["turns"], data.get("info", {})
    if path.suffix.lower() in {".html", ".htm"}:
        messages = html_messages(path, source)
    elif path.suffix == ".jsonl":
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        roles = {"user.message": "user", "agent.message": "assistant"}
        messages = [{"role": roles[r["type"]], "text": r["body"].replace("<br />", "\n")}
                    for r in records if r.get("type") in roles]
    elif (path.parent / "events.jsonl").exists():
        return load_chat(path.parent / "events.jsonl")
    else:
        raise ValueError("No structured turn archive. Re-export the chat or supply its original HTML/events.jsonl.")
    if not messages:
        raise ValueError("No messages recognized; this is not a complete chat export.")
    return group_messages(messages), {"source": str(path)}


def context_before(turns, selected):
    if not selected:
        return []
    previous = [m for t in turns if t["index"] < selected[0]["index"] for m in t["messages"]
                if m["role"] in {"compaction_summary", "replacement"}]
    if not previous:
        return []
    last = previous[-1]
    key = (last.get("source_file"), last.get("source_line"))
    texts = dict.fromkeys(m["text"] for m in previous
                         if (m.get("source_file"), m.get("source_line")) == key)
    return [fenced(text) for text in texts]


def read_chat(path, count=DEFAULT_TURNS, first=None, last=None, source=None, *, codex_home=None):
    turns, info = load_chat(path, source)
    selected = choose(turns, count, first, last)
    if not selected:
        raise ValueError("No turns in the requested range.")
    context = context_before(turns, selected) if first is None else []
    warnings = list(info.get("warnings", []))
    if info.get("session_id") and "sources" in info and not info.get("pasted_instructions_archived"):
        # Older Codex archives kept the file list in the message but never saved the paste.
        from codex_attachments import archived_files, include_pastes
        home = Path(codex_home or os.environ.get("CODEX_HOME", Path.home() / ".codex"))
        attachment_root = home.expanduser().absolute() / "attachments"
        cache = {}
        for turn in selected:
            for message in turn["messages"]:
                if message["role"] == "user":
                    text = message["text"]
                    message["text"], gaps = include_pastes(text, archived_files(text), attachment_root, cache)
                    warnings.extend(gaps)
    for warning in dict.fromkeys(warnings):
        print("WARNING: " + warning, file=sys.stderr)
    sys.stdout.write(render(selected, "Selected chat turns", context))
    return 2 if warnings else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--turns", "--most-recent", type=int, default=DEFAULT_TURNS)
    parser.add_argument("--from-turn", type=int)
    parser.add_argument("--to-turn", type=int)
    parser.add_argument("--format", choices=["chatgpt", "claude-ai", "notion", "notion-shared"])
    args = parser.parse_args(argv)
    try:
        return read_chat(args.input, args.turns, args.from_turn, args.to_turn, args.format)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


def native_turns(turns):
    return [{"index": number, "messages": [
        {"role": "user", "text": turn["user"], "timestamp": turn.get("timestamp")},
        {"role": "assistant", "text": turn["assistant"]},
    ]} for number, turn in enumerate(turns, 1)]


if __name__ == "__main__":
    raise SystemExit(main())
