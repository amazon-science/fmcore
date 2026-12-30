#!/usr/bin/env python3
"""Export and read the last N turns across Codex continuations; default N=30."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import sys
import tempfile
import uuid

from codex_attachments import FILE_BLOCKS, file_reference, listed_files


REPO_ROOT = Path(__file__).resolve().parents[4]
PAGE_BYTES = 6000
TEXT_TYPES = {"input_text", "output_text", "text", "Text", "summary_text"}


class ExportError(Exception):
    pass


@dataclass
class Entry:
    kind: str
    text: str
    timestamp: str = ""
    phase: str = ""
    identity: str = ""
    turn_id: str = ""
    source_line: int = 0
    attachment_refs: tuple[str, ...] = ()


@dataclass
class Turn:
    index: int
    entries: list[Entry] = field(default_factory=list)


def codex_home() -> Path:
    return Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))).expanduser()


def session_id(explicit: str | None) -> str:
    if explicit:
        chosen = explicit
    else:
        thread = os.environ.get("CODEX_THREAD_ID", "").strip()
        session = os.environ.get("CODEX_SESSION_ID", "").strip()
        if thread and session and thread != session:
            raise ExportError("CODEX_THREAD_ID and CODEX_SESSION_ID disagree; pass --session-id explicitly.")
        chosen = thread or session
    if not chosen:
        raise ExportError(
            "Cannot determine the current session ID. Run from Codex's shell tool, "
            "or use --list and pass --session-id for a deliberately selected session."
        )
    try:
        return str(uuid.UUID(chosen))
    except ValueError as exc:
        raise ExportError(f"Invalid session ID: {chosen!r}") from exc


def transcript_paths(home: Path):
    for name in ("sessions", "archived_sessions"):
        folder = home / name
        if folder.exists():
            yield from folder.rglob("*.jsonl")


def find_transcript(home: Path, sid: str) -> Path:
    # Continued sessions can append another UUID after the session ID.
    session_name = re.compile(rf"(?:^|[-_]){re.escape(sid)}(?=[_.])")
    paths = [
        path for path in transcript_paths(home)
        if session_name.search(path.name)
    ]
    paths = sorted({path.resolve() for path in paths})
    if not paths:
        raise ExportError(
            f"No transcript for session {sid} under {home}. "
            "Use --list or --transcript for an explicitly selected file."
        )
    if len(paths) > 1:
        candidates = "\n".join(f"  {path}" for path in paths)
        raise ExportError(
            "More than 1 transcript matches this session, including possible continuation files. "
            "Pass --transcript to choose the intended file and verify its session metadata. "
            "To recover the whole conversation, export and read each matching continuation "
            "with the same session ID. File size and modification time are not used to guess.\n"
            f"Matching files:\n{candidates}"
        )
    return paths[0]


def load_rows(path: Path, snapshot: bytes | None = None):
    snapshot = path.read_bytes() if snapshot is None else snapshot
    rows = []
    warnings = []
    for number, raw in enumerate(snapshot.splitlines(), 1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise ValueError("JSON row is not an object")
        except (ValueError, UnicodeDecodeError):
            warnings.append(f"Unparseable transcript line {number}; this export is partial.")
            continue
        rows.append((number, row))
    if not rows:
        raise ExportError(f"Transcript has no readable records: {path}")
    return rows, warnings, hashlib.sha256(snapshot).hexdigest(), len(snapshot.splitlines())


def metadata(rows) -> dict:
    for _, row in rows:
        if row.get("type") == "session_meta":
            return row.get("payload", {})
    raise ExportError("Transcript has no session_meta record; session identity cannot be verified.")


def blocks_text(content) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") in TEXT_TYPES and isinstance(block.get("text"), str):
            parts.append(block["text"])
        elif block.get("type") in {"input_image", "image", "Image", "local_image"}:
            image = block.get("path") or block.get("file_path") or block.get("image_url") or block.get("url")
            if isinstance(image, dict):
                image = image.get("url")
            if not isinstance(image, str) or image.lower().startswith("data:"):
                image = "image bytes omitted"
            parts.append(f"[Image reference: {image}]")
        elif block.get("type") in FILE_BLOCKS:
            parts.append(f"[File reference: {file_reference(block)}]")
    return "\n".join(parts)


def injected_user_message(payload: dict, text: str) -> bool:
    info = payload.get("internal_chat_message_metadata_passthrough") or {}
    kinds = info.get("content_item_kinds")
    if kinds:
        return not any(str(kind).startswith("user.") for kind in kinds)
    clean = text.strip()
    if clean.startswith("<environment_context>") and clean.endswith("</environment_context>"):
        return True
    return clean.startswith("# AGENTS.md instructions for ") and "<INSTRUCTIONS>" in clean


def public_message(payload: dict, timestamp: str, turn_id: str, line: int) -> Entry | None:
    role = payload.get("role")
    if role not in {"user", "assistant"}:
        return None
    text = blocks_text(payload.get("content"))
    if not text:
        return None
    kind = "meta" if role == "user" and injected_user_message(payload, text) else role
    refs = []
    if kind == "user":
        refs.extend(listed_files(text))
        if isinstance(payload.get("content"), list):
            refs.extend(file_reference(block) for block in payload["content"]
                        if isinstance(block, dict) and block.get("type") in FILE_BLOCKS)
    return Entry(kind, text, timestamp, payload.get("phase", ""),
                 payload.get("id", ""), turn_id, line, tuple(refs))


def parse_time(value: str) -> dt.datetime | None:
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def fingerprint(entry: Entry):
    return entry.kind, entry.turn_id, entry.text.strip()


def normalized_rows(rows):
    active_turn = ""
    result = []
    for line, row in rows:
        payload = row.get("payload", {})
        if not isinstance(payload, dict):
            continue
        if row.get("type") == "turn_context" or (
            row.get("type") == "event_msg" and payload.get("type") == "task_started"
        ):
            active_turn = payload.get("turn_id", active_turn)
        info = payload.get("internal_chat_message_metadata_passthrough") or {}
        turn = info.get("turn_id") or payload.get("turn_id") or active_turn
        result.append((line, row, payload, turn))
    return result


def entries_from_rows(rows) -> tuple[list[Entry], list[str]]:
    normalized = normalized_rows(rows)
    canonical = {}
    counts = Counter()
    ids = set()
    warnings = []
    originals = set()
    for line, row, payload, turn in normalized:
        if row.get("type") != "response_item" or payload.get("type") != "message":
            continue
        entry = public_message(payload, row.get("timestamp", ""), turn, line)
        if not entry:
            continue
        key = (entry.identity, fingerprint(entry))
        if entry.identity and key in ids:
            continue
        ids.add(key)
        canonical[line] = entry
        counts[fingerprint(entry)] += 1
        originals.add(entry.text)
    mirrored = defaultdict(Counter)
    compact_rows = [
        (line, parse_time(row.get("timestamp", "")))
        for line, row, _, _ in normalized if row.get("type") == "compacted"
    ]
    entries = []
    for line, row, payload, turn in normalized:
        timestamp = row.get("timestamp", "")
        kind = row.get("type")
        subtype = payload.get("type", "")
        if kind == "response_item":
            if subtype == "message":
                if line in canonical:
                    entries.append(canonical[line])
            elif subtype == "reasoning":
                # Only stored summaries are public. Do not export content or encrypted_content.
                summary = blocks_text(payload.get("summary"))
                if summary:
                    entries.append(Entry("thinking", summary, timestamp, source_line=line))
            elif subtype.endswith("_call") or subtype.endswith("_output"):
                safe_payload = {
                    key: value for key, value in payload.items()
                    if key != "internal_chat_message_metadata_passthrough"
                }
                name = payload.get("name") or subtype
                tool_kind = "tool_result" if subtype.endswith("_output") else "tool_call"
                entries.append(Entry(
                    tool_kind, json.dumps(safe_payload, ensure_ascii=False, indent=2),
                    timestamp, name, payload.get("call_id", ""), turn, line,
                ))
        elif kind == "compacted":
            entries.append(Entry("compaction", "Compaction was recorded at this point.", timestamp, source_line=line))
            message = payload.get("message")
            if isinstance(message, str) and message:
                entries.append(Entry("compaction_summary", message, timestamp, source_line=line))
            else:
                replacements = []
                for item in payload.get("replacement_history") or []:
                    if isinstance(item, dict) and item.get("role") in {"user", "assistant"}:
                        candidate = public_message(item, timestamp, turn, line)
                        if candidate and candidate.text not in originals:
                            replacements.append(Entry("replacement", candidate.text, timestamp,
                                                      source_line=line, attachment_refs=candidate.attachment_refs))
                if replacements:
                    entries.extend(replacements)
                else:
                    entries.append(Entry(
                        "compaction_summary", "[No summary text was stored in this compaction record.]",
                        timestamp, source_line=line,
                    ))
        elif kind == "event_msg":
            candidate = None
            stream = subtype
            if subtype == "item_completed":
                item = payload.get("item", {})
                if item.get("type") in {"UserMessage", "AgentMessage"}:
                    converted = {
                        "type": "message",
                        "role": "user" if item["type"] == "UserMessage" else "assistant",
                        "id": item.get("id", ""), "content": item.get("content", []),
                        "phase": item.get("phase", ""),
                    }
                    candidate = public_message(converted, timestamp, turn, line)
            elif subtype in {"user_message", "agent_message"}:
                candidate = public_message({
                    "role": "user" if subtype == "user_message" else "assistant",
                    "content": payload.get("message", ""),
                    "phase": payload.get("phase", ""),
                }, timestamp, turn, line)
            elif subtype == "context_compacted":
                stamp = parse_time(timestamp)
                same_boundary = any(
                    abs(line - other_line) <= 3 or (
                        stamp is not None and other_stamp is not None
                        and abs((stamp - other_stamp).total_seconds()) <= 2
                    ) for other_line, other_stamp in compact_rows
                )
                if not same_boundary:
                    entries.append(Entry("compaction", "Compaction event; no replacement text recorded.", timestamp, source_line=line))
            elif subtype == "turn_aborted":
                reason = payload.get("reason") or "reason unavailable"
                entries.append(Entry("interrupted", f"Turn interrupted: {reason}", timestamp, source_line=line))
            if candidate:
                key = fingerprint(candidate)
                if mirrored[stream][key] < counts[key]:
                    mirrored[stream][key] += 1
                else:
                    entries.append(candidate)
        # Other records track usage, settings, or private instructions, not conversation prose.
    return entries, warnings


def segment(entries: list[Entry]) -> list[Turn]:
    turns = []
    current = None
    number = 0
    for entry in entries:
        if entry.kind == "user":
            number += 1
            current = Turn(number)
            turns.append(current)
        elif current is None:
            current = Turn(0)
            turns.append(current)
        current.entries.append(entry)
    return turns


def select_turns(turns: list[Turn], recent: int | None, start: str | None) -> list[Turn]:
    if start:
        cutoff = parse_time(start)
        if cutoff is None:
            raise ExportError("--start-from must be YYYY-MM-DD or ISO 8601.")
        turns = [
            turn for turn in turns
            if any(parse_time(entry.timestamp) is not None
                   and parse_time(entry.timestamp) >= cutoff for entry in turn.entries)
        ]
    if recent is not None:
        actual = [turn for turn in turns if turn.index > 0]
        turns = actual[-recent:]
    return turns


def fence(text: str, language: str = "") -> str:
    width = max([2, *(len(match) for match in re.findall(r"`+", text))]) + 1
    marker = "`" * width
    return f"{marker}{language}\n{text}\n{marker}\n"


def clip(text: str, maximum: int) -> str:
    if maximum == 0 or len(text) <= maximum:
        return text
    return text[:maximum] + f"\n[Tool output truncated: {len(text) - maximum} characters omitted.]"


def render(turns: list[Turn], info: dict, args) -> str:
    out = [
        f"# Codex session export: {info['session_id']}\n",
        f"Exported at: {info['exported_at']}\n",
        f"Source transcript: {info['transcript']}\n",
        f"Source SHA256: {info['sha256']}\n",
        f"Workspace: {info.get('cwd') or 'unavailable'}\n",
        f"Status: {'partial' if info['warnings'] else 'complete for the stored snapshot'}\n",
        f"User turns exported: {sum(turn.index > 0 for turn in turns)}\n",
        f"Tools: {args.tools}; stored reasoning summaries: {args.thinking}; injected user context: {args.include_meta}\n",
        "Message text is preserved inside code fences. The active turn may still be incomplete on disk.\n",
    ]
    for warning in info["warnings"]:
        out.append(f"WARNING: {warning}\n")
    for turn in turns:
        if turn.index == 0:
            out.append("\n## Preamble\n")
        for entry in turn.entries:
            location = f"{entry.timestamp or 'time unavailable'}; source line {entry.source_line}"
            if entry.kind == "user":
                out.append(f"\n## Turn {turn.index}: User ({location})\n")
                out.append(fence(entry.text))
            elif entry.kind == "assistant":
                phase = f" ({entry.phase})" if entry.phase else ""
                out.append(f"\n### Assistant{phase} ({location})\n")
                out.append(fence(entry.text))
            elif entry.kind == "meta" and args.include_meta:
                out.append(f"\n### Injected user context ({location})\n")
                out.append(fence(entry.text))
            elif entry.kind == "thinking" and args.thinking:
                out.append(f"\n### Stored reasoning summary ({location})\n")
                out.append(fence(entry.text))
            elif entry.kind in {"tool_call", "tool_result"} and args.tools:
                title = "Tool call" if entry.kind == "tool_call" else "Tool result"
                out.append(f"\n### {title}: {entry.phase} ({location})\n")
                out.append(fence(clip(entry.text, args.max_tool_chars), "json"))
            elif entry.kind == "compaction":
                out.append(f"\n## Compaction boundary ({location})\n")
                out.append(entry.text + "\n")
            elif entry.kind in {"compaction_summary", "replacement"}:
                title = "Compaction summary" if entry.kind == "compaction_summary" else "Recorded replacement context"
                out.append(f"\n## {title} ({location})\n")
                out.append(fence(entry.text))
            elif entry.kind == "interrupted":
                out.append(f"\n### {entry.text} ({location})\n")
    out.append("\nEnd of export.\n")
    return "\n".join(out)


def page_ranges(text: str, maximum: int = PAGE_BYTES) -> list[tuple[int, int]]:
    """Use UTF-8 byte limits without splitting characters or omitting newlines."""
    result = []
    start = 0
    if maximum < 4:
        raise ExportError("Page byte limit must fit every UTF-8 character.")
    while start < len(text):
        size = 0
        end = start
        while end < len(text):
            width = len(text[end].encode("utf-8"))
            if size + width > maximum:
                break
            size += width
            end += 1
        if end < len(text):
            newline = text.rfind("\n", start, end)
            if newline >= start + (end - start) // 2:
                end = newline + 1
        result.append((start, end))
        start = end
    return result or [(0, 0)]


def read_export(path: Path, page: int) -> int:
    from chat_turns import resolve_export_path
    path = resolve_export_path(path)
    # Read bytes so CRLF and all other original whitespace survive.
    text = path.read_bytes().decode("utf-8")
    ranges = page_ranges(text)
    if not 1 <= page <= len(ranges):
        raise ExportError(f"Page must be between 1 and {len(ranges)}.")
    start, end = ranges[page - 1]
    print(
        f"PAGE {page}/{len(ranges)}; characters {start + 1}-{end}/{len(text)}; "
        f"SHA256={hashlib.sha256(text.encode('utf-8')).hexdigest()}",
        file=sys.stderr,
    )
    sys.stdout.write(text[start:end])
    return 0


def list_sessions(home: Path) -> int:
    print("Modified (UTC) | bytes | session ID | transcript")
    for path in sorted(transcript_paths(home), key=lambda path: path.stat().st_mtime, reverse=True):
        recorded = "metadata unavailable"
        try:
            with path.open("rb") as stream:
                first = json.loads(stream.readline())
            if first.get("type") == "session_meta":
                source_meta = first.get("payload", {})
                value = source_meta.get("id") or source_meta.get("session_id")
                if value:
                    recorded = str(uuid.UUID(value))
        except (OSError, ValueError, AttributeError, TypeError):
            pass
        stat = path.stat()
        stamp = dt.datetime.fromtimestamp(stat.st_mtime, dt.timezone.utc).isoformat(timespec="seconds")
        print(f"{stamp} | {stat.st_size} | {recorded} | {path}")
    return 0


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--session-id", help="Explicitly choose a different session ID.")
    result.add_argument("--transcript", type=Path, help="Explicitly choose a transcript file.")
    result.add_argument("--codex-home", type=Path, default=codex_home())
    result.add_argument("--turns", "--most-recent", dest="most_recent", type=int, default=30, metavar="N", help="User prompts plus all intervening assistant responses; default 30, 0 means all.")
    result.add_argument("--start-from", metavar="DATE", help="Naive ISO dates are interpreted as UTC.")
    result.add_argument("--tools", action="store_true")
    result.add_argument("--thinking", action="store_true", help="Include stored reasoning summaries only.")
    result.add_argument("--include-meta", action="store_true", help="Include injected user workspace context.")
    result.add_argument("--max-tool-chars", type=int, default=2000, help="Per tool record; 0 means unlimited.")
    result.add_argument("--out", type=Path)
    result.add_argument("--list", action="store_true")
    result.add_argument("--read-export", type=Path, help="Read selected turns from an existing export without re-exporting.")
    result.add_argument("--page", type=int, help=argparse.SUPPRESS)
    result.add_argument("--from-turn", type=int, help="First absolute turn to read, inclusive.")
    result.add_argument("--to-turn", type=int, help="Last absolute turn to read, inclusive.")
    result.add_argument("--no-read", action="store_true", help="Save the export and print metadata only.")
    return result


def main(argv=None) -> int:
    directory = str(Path(__file__).resolve().parent)
    if directory not in sys.path:
        sys.path.insert(0, directory)
    from codex_history import run
    return run(sys.modules[__name__], argv)


if __name__ == "__main__":
    raise SystemExit(main())
