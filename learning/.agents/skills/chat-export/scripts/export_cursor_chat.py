#!/usr/bin/env python3
"""Export Cursor agent chats as user/assistant turns (no tool calls).

Reads JSONL transcripts Cursor writes to:

    ~/.cursor/projects/<slug>/agent-transcripts/<chat-id>/<chat-id>.jsonl

A turn is one user message plus the assistant text that followed it.
tool_use blocks are omitted. Default export is the last 30 turns to
.cache/chat-exports/cursor/<chat-id>/conversation.md.

See the chat-export skill for storage and session selection.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat_turns import native_turns, read_chat, save_archive

DEFAULT_TURNS = 30
HOME = Path.home()
PROJECTS_ROOT = HOME / ".cursor" / "projects"
AGENT_STORES = (
    HOME / "Library" / "Application Support" / "Cursor" / "AgentStores" / "cursor_agent_stores"
)
COMPOSER_DB = (
    HOME / "Library" / "Application Support" / "Cursor" / "User" / "globalStorage" / "state.vscdb"
)
REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUT_ROOT = REPO_ROOT / ".cache" / "chat-exports" / "cursor"

USER_QUERY_RE = re.compile(r"<user_query>\s*(.*?)\s*</user_query>", re.DOTALL)
TIMESTAMP_RE = re.compile(r"<timestamp>\s*(.*?)\s*</timestamp>")
UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)

# Injected "user" bubbles that are not something the human typed.
SYNTHETIC_MARKERS = (
    "The beginning of the above subagent result is already visible",
    "Briefly inform the user about the task result",
)

TURN_BANNER = "=" * 72
ROLE_BANNER = "-" * 72


def eprint(*args: object) -> None:
    print(*args, file=sys.stderr)


def is_uuid(value: str) -> bool:
    return bool(UUID_RE.match(value.strip()))


def extract_text_parts(record: dict) -> list[str]:
    """Keep only assistant/user prose. Drop tool_use and other non-text blocks."""
    message = record.get("message") or {}
    content = message.get("content")
    parts: list[str] = []
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") != "text":
                continue
            text = item.get("text") or ""
            if text.strip():
                parts.append(text)
    elif isinstance(content, str) and content.strip():
        parts.append(content)
    return parts


def extract_user_query(raw: str) -> str:
    match = USER_QUERY_RE.search(raw)
    if match:
        return match.group(1).strip()
    # Strip the timestamp wrapper if present but user_query was missing.
    stripped = TIMESTAMP_RE.sub("", raw).strip()
    return stripped or raw.strip()


def extract_timestamp(raw: str) -> str | None:
    match = TIMESTAMP_RE.search(raw)
    return match.group(1).strip() if match else None


def is_synthetic_user_text(text: str) -> bool:
    head = text[:400]
    return any(marker in head for marker in SYNTHETIC_MARKERS)


def iter_transcript_paths(include_subagents: bool = False) -> list[Path]:
    if not PROJECTS_ROOT.is_dir():
        return []
    found: list[Path] = []
    for path in PROJECTS_ROOT.glob("*/agent-transcripts/*/*.jsonl"):
        if "subagents" in path.parts:
            if include_subagents:
                found.append(path)
            continue
        found.append(path)
    return found


def find_transcript(chat_id: str) -> Path | None:
    """Locate the JSONL file for a composer/chat UUID across all projects."""
    chat_id = chat_id.strip()
    if not chat_id:
        return None
    exact: list[Path] = []
    subagent: list[Path] = []
    for path in PROJECTS_ROOT.glob(f"*/agent-transcripts/{chat_id}/{chat_id}.jsonl"):
        exact.append(path)
    for path in PROJECTS_ROOT.glob(f"*/agent-transcripts/*/subagents/{chat_id}.jsonl"):
        subagent.append(path)
    candidates = exact or subagent
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def project_slug_from_transcript(path: Path) -> str:
    # ~/.cursor/projects/<slug>/agent-transcripts/<id>/<id>.jsonl
    try:
        return path.parents[2].name
    except IndexError:
        return ""


def open_composer_db() -> sqlite3.Connection | None:
    if not COMPOSER_DB.is_file():
        return None
    conn = sqlite3.connect(f"file:{COMPOSER_DB}?mode=ro", uri=True, timeout=5)
    conn.execute("PRAGMA query_only = ON")
    return conn


def load_composer_header(chat_id: str) -> dict:
    conn = open_composer_db()
    if conn is None:
        return {}
    try:
        row = conn.execute(
            "SELECT value, isSubagent, recency FROM composerHeaders WHERE composerId = ?",
            (chat_id,),
        ).fetchone()
    except sqlite3.Error:
        return {}
    finally:
        conn.close()
    if not row:
        return {}
    value, is_subagent, recency = row
    header: dict = {}
    if value:
        try:
            header = json.loads(value)
        except json.JSONDecodeError:
            header = {}
    header["_isSubagent"] = bool(is_subagent)
    header["_recency"] = recency
    return header


def newest_agent_store_ids() -> list[str]:
    if not AGENT_STORES.is_dir():
        return []
    stores = [p for p in AGENT_STORES.iterdir() if p.is_dir() and is_uuid(p.name)]
    stores.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.name for p in stores]


def detect_current_chat_id() -> str:
    """Prefer the AgentStores directory this running agent is writing to."""
    for chat_id in newest_agent_store_ids():
        header = load_composer_header(chat_id)
        if header.get("_isSubagent"):
            continue
        if find_transcript(chat_id) is None:
            continue
        return chat_id
    transcripts = iter_transcript_paths(include_subagents=False)
    if not transcripts:
        raise SystemExit("No Cursor agent transcripts found under ~/.cursor/projects/")
    newest = max(transcripts, key=lambda p: p.stat().st_mtime)
    return newest.parent.name


def find_chat_id_by_name(query: str) -> str:
    query_l = query.strip().lower()
    conn = open_composer_db()
    if conn is None:
        raise SystemExit("Cannot search by name: composerHeaders database not found.")
    try:
        rows = conn.execute(
            "SELECT composerId, value FROM composerHeaders "
            "WHERE IFNULL(isSubagent, 0) = 0 ORDER BY recency DESC"
        ).fetchall()
    finally:
        conn.close()
    matches: list[tuple[str, str]] = []
    for chat_id, value in rows:
        try:
            header = json.loads(value) if value else {}
        except json.JSONDecodeError:
            header = {}
        name = str(header.get("name") or "")
        if query_l in name.lower() and find_transcript(chat_id):
            matches.append((chat_id, name))
    if not matches:
        raise SystemExit(f"No chat named like {query!r} with a JSONL transcript.")
    return matches[0][0]


def parse_turns(transcript: Path, keep_synthetic: bool = False, warnings: list[str] | None = None) -> list[dict]:
    """Group JSONL records into user+assistant turns.

    Consecutive assistant JSONL lines (tool-call rounds) merge into one
    assistant reply. tool_use blocks are dropped. turn_ended records skipped.
    """
    turns: list[dict] = []
    current: dict | None = None
    skipped_synthetic = 0
    with transcript.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("Transcript record is not an object")
            except ValueError:
                eprint(f"Skipping malformed JSONL line {line_no} in {transcript}")
                if warnings is not None:
                    warnings.append(f"Unparseable source line {line_no}; export is partial.")
                continue
            role = record.get("role")
            if role == "user":
                raw = "\n".join(extract_text_parts(record))
                query = extract_user_query(raw)
                if not keep_synthetic and is_synthetic_user_text(query):
                    skipped_synthetic += 1
                    continue
                if current is not None:
                    turns.append(current)
                current = {
                    "timestamp": extract_timestamp(raw),
                    "user": query,
                    "assistant_parts": [],
                }
            elif role == "assistant" and current is not None:
                prose = "\n\n".join(extract_text_parts(record))
                if prose.strip():
                    current["assistant_parts"].append(prose)
            # ignore turn_ended, tool-only records, unknown types
    if current is not None:
        turns.append(current)
    skipped_count = skipped_synthetic
    for turn in turns:
        turn["assistant"] = "\n\n".join(turn.pop("assistant_parts")).strip()
    return turns, skipped_count


def select_turns(turns: list[dict], n: int) -> list[dict]:
    if n <= 0:
        return turns
    return turns[-n:]


def render_markdown(
    *,
    chat_id: str,
    header: dict,
    transcript: Path,
    all_turns: int,
    exported: list[dict],
    skipped_synthetic: int,
) -> str:
    name = header.get("name") or "(untitled)"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# Cursor chat export (user + assistant only)",
        "",
        f"- chat_id: `{chat_id}`",
        f"- name: {name}",
        f"- source: `{transcript}`",
        f"- project: {project_slug_from_transcript(transcript)}",
        f"- turns_in_transcript: {all_turns}",
        f"- turns_exported: {len(exported)}",
        f"- synthetic_user_turns_skipped: {skipped_synthetic}",
        f"- exported_at: {now}",
        f"- tool_calls: omitted (text-only)",
        "",
        "One turn = one user prompt plus all assistant responses until the next user prompt.",
        "Delimiters wrap every turn and sit between USER and ASSISTANT.",
        "",
    ]
    if not exported:
        lines.append("No turns found in this transcript.")
        lines.append("")
        return "\n".join(lines)
    total = len(exported)
    for index, turn in enumerate(exported, start=1):
        ts = turn.get("timestamp") or "(no timestamp)"
        lines.extend(
            [
                TURN_BANNER,
                f"TURN {index} / {total}",
                TURN_BANNER,
                "",
                f"timestamp: {ts}",
                "",
                ROLE_BANNER,
                "USER",
                ROLE_BANNER,
                "",
                turn["user"] or "(empty user text)",
                "",
                ROLE_BANNER,
                "ASSISTANT",
                ROLE_BANNER,
                "",
                turn["assistant"] or "(no assistant text in this turn yet)",
                "",
                TURN_BANNER,
                f"END TURN {index} / {total}",
                TURN_BANNER,
                "",
            ]
        )
    return "\n".join(lines)


def list_chats(limit: int = 30) -> int:
    transcripts = iter_transcript_paths(include_subagents=False)
    transcripts.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    print(f"{'chat_id':<38}  {'mtime':<20}  {'turns~':>6}  name")
    shown = 0
    for path in transcripts:
        if shown >= limit:
            break
        chat_id = path.parent.name
        header = load_composer_header(chat_id)
        name = header.get("name") or "(untitled)"
        mtime = datetime.fromtimestamp(path.stat().st_mtime).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        user_lines = 0
        try:
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if '"role":"user"' in line or '"role": "user"' in line:
                        user_lines += 1
        except OSError:
            user_lines = -1
        print(f"{chat_id}  {mtime}  {user_lines:6d}  {name}")
        shown += 1
    print(f"\nShowing {shown} of {len(transcripts)} chats with JSONL transcripts.")
    return 0


def write_export(
    *,
    chat_id: str,
    turns_n: int,
    out_dir: Path | None,
    keep_synthetic: bool,
) -> Path:
    transcript = find_transcript(chat_id)
    if transcript is None:
        raise SystemExit(
            f"No JSONL transcript found for chat {chat_id}. "
            "Looked under ~/.cursor/projects/*/agent-transcripts/"
        )
    header = load_composer_header(chat_id)
    warnings = []
    turns, skipped = parse_turns(transcript, keep_synthetic=keep_synthetic, warnings=warnings)
    exported = select_turns(turns, turns_n)
    markdown = render_markdown(
        chat_id=chat_id,
        header=header,
        transcript=transcript,
        all_turns=len(turns),
        exported=exported,
        skipped_synthetic=skipped,
    )
    dest_dir = out_dir or (DEFAULT_OUT_ROOT / chat_id)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "conversation.md"
    dest.write_text(markdown, encoding="utf-8")
    meta = {
        "chat_id": chat_id,
        "warnings": warnings,
        "name": header.get("name"),
        "source": str(transcript),
        "export_path": str(dest),
        "turns_in_transcript": len(turns),
        "turns_exported": len(exported),
        "line_count": len(markdown.splitlines()),
        "synthetic_user_turns_skipped": skipped,
    }
    (dest_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    save_archive(dest, native_turns(turns), meta)
    return dest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export a Cursor chat to the project cache as user+assistant turns only. "
            "A turn includes one user prompt and all following assistant responses until the next user prompt. Tool calls are omitted."
        )
    )
    parser.add_argument(
        "--turns",
        type=int,
        default=DEFAULT_TURNS,
        help=f"How many most-recent turns to export (default: {DEFAULT_TURNS}). "
        "0 means all turns.",
    )
    parser.add_argument(
        "--chat-id",
        default=None,
        help="Composer/chat UUID. Default: current running chat via AgentStores.",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Pick a chat by substring of its sidebar title instead of --chat-id.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output directory. Default: .cache/chat-exports/cursor/<chat-id>/",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List recent chats that have JSONL transcripts, then exit.",
    )
    parser.add_argument(
        "--list-limit",
        type=int,
        default=30,
        help="How many chats --list should print (default: 30).",
    )
    parser.add_argument(
        "--keep-synthetic",
        action="store_true",
        help="Keep Cursor-injected user bubbles (subagent follow-up prompts).",
    )
    parser.add_argument("--no-read", action="store_true", help="Save the export and print metadata only.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.turns < 0:
        raise SystemExit("--turns must be nonnegative; 0 means all turns.")
    if args.list:
        return list_chats(limit=args.list_limit)
    if args.chat_id and args.name:
        raise SystemExit("Pass only one of --chat-id or --name.")
    if args.name:
        chat_id = find_chat_id_by_name(args.name)
    elif args.chat_id:
        chat_id = args.chat_id.strip()
        if not is_uuid(chat_id):
            raise SystemExit(f"Not a UUID: {chat_id}")
    else:
        chat_id = detect_current_chat_id()
    dest = write_export(
        chat_id=chat_id,
        turns_n=args.turns,
        out_dir=Path(args.out) if args.out else None,
        keep_synthetic=args.keep_synthetic,
    )
    meta_path = dest.parent / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    print("STATUS=" + ("partial" if meta.get("warnings") else "complete for the stored snapshot"))
    print(f"EXPORT_PATH={dest}")
    print(f"META_PATH={meta_path}")
    print(f"LINE_COUNT={meta['line_count']}")
    print(f"TURN_COUNT={meta['turns_exported']}")
    print(f"CHAT_ID={chat_id}")
    print(f"CHAT_NAME={meta.get('name') or ''}")
    print(f"SOURCE={meta.get('source')}")
    if not args.no_read:
        read_chat(dest, args.turns)
    return 2 if meta.get("warnings") else 0


if __name__ == "__main__":
    sys.exit(main())






