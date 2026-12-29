#!/usr/bin/env python3
"""Export Antigravity agent chats as user/assistant turns (no tool calls).

Reads JSONL transcripts Antigravity writes to:

    ~/.gemini/antigravity-cli/brain/<chat-id>/.system_generated/logs/transcript_full.jsonl
    (falls back to transcript.jsonl, and also checks ~/.gemini/antigravity/brain/)

A turn is one USER_INPUT message plus the PLANNER_RESPONSE text that followed
it. Tool calls, tool outputs, thinking blocks, system messages, and checkpoints
are omitted. Default export is the last 30 turns to
.cache/chat-exports/antigravity/<chat-id>/conversation.md.

Stdlib only. See the chat-export skill for storage and session selection.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat_turns import native_turns, read_chat, save_archive

DEFAULT_TURNS = 30
HOME = Path.home()
BRAIN_ROOTS = (
    HOME / ".gemini" / "antigravity-cli" / "brain",
    HOME / ".gemini" / "antigravity" / "brain",
)
REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUT_ROOT = REPO_ROOT / ".cache" / "chat-exports" / "antigravity"

USER_REQUEST_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)
ADDITIONAL_METADATA_RE = re.compile(
    r"<ADDITIONAL_METADATA>.*?</ADDITIONAL_METADATA>", re.DOTALL
)
CONTEXT_SUMMARY_RE = re.compile(
    r"<CONTEXT_SUMMARY>.*?</CONTEXT_SUMMARY>", re.DOTALL
)
UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)

TURN_BANNER = "=" * 72
ROLE_BANNER = "-" * 72


def eprint(*args: object) -> None:
    print(*args, file=sys.stderr)


def is_uuid(value: str) -> bool:
    return bool(UUID_RE.match(value.strip()))


def _conversation_service_call(method: str, payload: dict) -> dict | None:
    """Call local Antigravity ConversationService if env vars are available."""
    address = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
    token = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
    if not address or not token:
        return None
    url = f"http://{address}/product.v1.ConversationService/{method}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Connect-Protocol-Version": "1",
            "x-antigravity-csrf-token": token,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=3) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


def get_conversation_meta(chat_id: str) -> dict:
    resp = _conversation_service_call("GetConversation", {"conversationId": chat_id})
    return resp if isinstance(resp, dict) else {}


def list_conversations_api(
    page_size: int = 100, include_archived: bool = True
) -> list[dict]:
    resp = _conversation_service_call(
        "ListConversations",
        {"pageSize": page_size, "includeArchived": include_archived},
    )
    if not isinstance(resp, dict):
        return []
    convs = resp.get("conversations")
    return convs if isinstance(convs, list) else []


def conversation_title(meta: dict) -> str:
    annotations = meta.get("annotations") or {}
    state = meta.get("state") or {}
    return str(annotations.get("title") or state.get("summary") or "").strip()


def find_transcript(chat_id: str, prefer_compact: bool = False) -> Path | None:
    chat_id = chat_id.strip()
    if not chat_id:
        return None
    filenames = (
        ("transcript.jsonl", "transcript_full.jsonl")
        if prefer_compact
        else ("transcript_full.jsonl", "transcript.jsonl")
    )
    candidates: list[Path] = []
    for root in BRAIN_ROOTS:
        if not root.is_dir():
            continue
        logs_dir = root / chat_id / ".system_generated" / "logs"
        for name in filenames:
            path = logs_dir / name
            if path.is_file():
                candidates.append(path)
                break
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def iter_transcript_paths(prefer_compact: bool = False) -> list[tuple[str, Path]]:
    seen: dict[str, Path] = {}
    filenames = (
        ("transcript.jsonl", "transcript_full.jsonl")
        if prefer_compact
        else ("transcript_full.jsonl", "transcript.jsonl")
    )
    for root in BRAIN_ROOTS:
        if not root.is_dir():
            continue
        for entry in root.iterdir():
            if not entry.is_dir() or not is_uuid(entry.name):
                continue
            logs_dir = entry / ".system_generated" / "logs"
            for name in filenames:
                path = logs_dir / name
                if path.is_file():
                    prev = seen.get(entry.name)
                    if prev is None or path.stat().st_mtime > prev.stat().st_mtime:
                        seen[entry.name] = path
                    break
    return list(seen.items())


def detect_current_chat_id(prefer_compact: bool = False) -> str:
    """Prefer ANTIGRAVITY_CONVERSATION_ID, then API, then newest brain log."""
    env_id = os.environ.get("ANTIGRAVITY_CONVERSATION_ID", "").strip()
    if env_id and is_uuid(env_id) and find_transcript(env_id, prefer_compact):
        return env_id
    for conv in list_conversations_api(page_size=20, include_archived=False):
        cid = str(conv.get("id") or "").strip()
        if cid and is_uuid(cid) and find_transcript(cid, prefer_compact):
            return cid
    transcripts = iter_transcript_paths(prefer_compact=prefer_compact)
    if not transcripts:
        roots = ", ".join(str(r) for r in BRAIN_ROOTS)
        raise SystemExit(f"No Antigravity transcripts found under: {roots}")
    transcripts.sort(key=lambda item: item[1].stat().st_mtime, reverse=True)
    for cid, _ in transcripts:
        meta = get_conversation_meta(cid)
        parent_id = (meta.get("metadata") or {}).get("parentConversationId")
        if parent_id:
            continue
        return cid
    return transcripts[0][0]


def find_chat_id_by_name(query: str, prefer_compact: bool = False) -> str:
    query_l = query.strip().lower()
    convs = list_conversations_api(page_size=100, include_archived=True)
    if not convs:
        raise SystemExit(
            "Cannot search by name: Antigravity ConversationService is unavailable."
        )
    matches: list[tuple[str, str]] = []
    for conv in convs:
        cid = str(conv.get("id") or "").strip()
        if not cid or not find_transcript(cid, prefer_compact):
            continue
        title = conversation_title(conv)
        if query_l in title.lower():
            matches.append((cid, title))
    if not matches:
        raise SystemExit(f"No Antigravity chat named like {query!r} with a transcript.")
    return matches[0][0]


def extract_user_text(raw: str) -> str:
    match = USER_REQUEST_RE.search(raw)
    if match:
        return match.group(1).strip()
    cleaned = CONTEXT_SUMMARY_RE.sub("", raw)
    cleaned = ADDITIONAL_METADATA_RE.sub("", cleaned).strip()
    return cleaned or raw.strip()


def parse_turns(transcript: Path, keep_synthetic: bool = False, warnings: list[str] | None = None) -> tuple[list[dict], int]:
    """Group Antigravity JSONL records into user+assistant turns.

    Consecutive PLANNER_RESPONSE records with non-empty content between two
    USER_INPUT records merge into one assistant reply. tool_calls, thinking,
    GENERIC tool results, SYSTEM_MESSAGE, and CHECKPOINT records are omitted.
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
            rec_type = record.get("type")
            if rec_type == "USER_INPUT":
                source = str(record.get("source") or "")
                if not keep_synthetic and source and source != "USER_EXPLICIT":
                    skipped_synthetic += 1
                    continue
                raw = str(record.get("content") or "")
                query = extract_user_text(raw)
                if current is not None:
                    turns.append(current)
                current = {
                    "timestamp": record.get("created_at"),
                    "step_index": record.get("step_index"),
                    "user": query,
                    "assistant_parts": [],
                }
            elif rec_type == "PLANNER_RESPONSE" and current is not None:
                prose = str(record.get("content") or "").strip()
                if prose:
                    current["assistant_parts"].append(prose)
    if current is not None:
        turns.append(current)
    for turn in turns:
        turn["assistant"] = "\n\n".join(turn.pop("assistant_parts")).strip()
    return turns, skipped_synthetic


def select_turns(turns: list[dict], n: int) -> list[dict]:
    if n <= 0:
        return turns
    return turns[-n:]


def render_markdown(
    *,
    chat_id: str,
    title: str,
    transcript: Path,
    all_turns: int,
    exported: list[dict],
    skipped_synthetic: int,
) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# Antigravity chat export (user + assistant only)",
        "",
        f"- chat_id: `{chat_id}`",
        f"- name: {title or '(untitled)'}",
        f"- source: `{transcript}`",
        f"- turns_in_transcript: {all_turns}",
        f"- turns_exported: {len(exported)}",
        f"- synthetic_user_turns_skipped: {skipped_synthetic}",
        f"- exported_at: {now}",
        "- tool_calls: omitted (text-only; thinking/tool outputs/system messages omitted)",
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


def list_chats(
    limit: int = 30, include_subagents: bool = False, prefer_compact: bool = False
) -> int:
    transcripts = iter_transcript_paths(prefer_compact=prefer_compact)
    transcripts.sort(key=lambda item: item[1].stat().st_mtime, reverse=True)
    api_by_id = {
        str(c.get("id") or ""): c
        for c in list_conversations_api(page_size=100, include_archived=True)
    }
    print(f"{'chat_id':<38}  {'mtime':<20}  {'turns~':>6}  name")
    shown = 0
    for chat_id, path in transcripts:
        if shown >= limit:
            break
        meta = api_by_id.get(chat_id) or get_conversation_meta(chat_id)
        parent_id = (meta.get("metadata") or {}).get("parentConversationId")
        if parent_id and not include_subagents:
            continue
        title = conversation_title(meta) or "(untitled)"
        mtime = datetime.fromtimestamp(path.stat().st_mtime).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        user_lines = 0
        try:
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if '"type": "USER_INPUT"' in line or '"type":"USER_INPUT"' in line:
                        user_lines += 1
        except OSError:
            user_lines = -1
        print(f"{chat_id}  {mtime}  {user_lines:6d}  {title}")
        shown += 1
    print(f"\nShowing {shown} of {len(transcripts)} chats with transcript files.")
    return 0


def write_export(
    *,
    chat_id: str,
    turns_n: int,
    out_dir: Path | None,
    keep_synthetic: bool,
    prefer_compact: bool,
) -> Path:
    transcript = find_transcript(chat_id, prefer_compact=prefer_compact)
    if transcript is None:
        roots = ", ".join(str(r) for r in BRAIN_ROOTS)
        raise SystemExit(
            f"No JSONL transcript found for chat {chat_id}. Looked under: {roots}"
        )
    meta_api = get_conversation_meta(chat_id)
    title = conversation_title(meta_api)
    warnings = []
    turns, skipped = parse_turns(transcript, keep_synthetic=keep_synthetic, warnings=warnings)
    exported = select_turns(turns, turns_n)
    markdown = render_markdown(
        chat_id=chat_id,
        title=title,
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
        "name": title or None,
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
            "Export an Antigravity chat to the project cache as user+assistant turns only. "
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
        help="Conversation UUID. Default: $ANTIGRAVITY_CONVERSATION_ID.",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Pick a chat by substring of its title/summary instead of --chat-id.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output directory. Default: .cache/chat-exports/antigravity/<chat-id>/",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List recent chats that have transcript files, then exit.",
    )
    parser.add_argument(
        "--list-limit",
        type=int,
        default=30,
        help="How many chats --list should print (default: 30).",
    )
    parser.add_argument(
        "--include-subagents",
        action="store_true",
        help="Include subagent/child conversations in --list.",
    )
    parser.add_argument(
        "--keep-synthetic",
        action="store_true",
        help="Keep USER_INPUT records whose source is not USER_EXPLICIT.",
    )
    parser.add_argument(
        "--prefer-compact",
        action="store_true",
        help="Prefer transcript.jsonl instead of transcript_full.jsonl.",
    )
    parser.add_argument("--no-read", action="store_true", help="Save the export and print metadata only.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.turns < 0:
        raise SystemExit("--turns must be nonnegative; 0 means all turns.")
    if args.list:
        return list_chats(
            limit=args.list_limit,
            include_subagents=args.include_subagents,
            prefer_compact=args.prefer_compact,
        )
    if args.chat_id and args.name:
        raise SystemExit("Pass only one of --chat-id or --name.")
    if args.name:
        chat_id = find_chat_id_by_name(args.name, prefer_compact=args.prefer_compact)
    elif args.chat_id:
        chat_id = args.chat_id.strip()
        if not is_uuid(chat_id):
            raise SystemExit(f"Not a UUID: {chat_id}")
    else:
        chat_id = detect_current_chat_id(prefer_compact=args.prefer_compact)
    dest = write_export(
        chat_id=chat_id,
        turns_n=args.turns,
        out_dir=Path(args.out) if args.out else None,
        keep_synthetic=args.keep_synthetic,
        prefer_compact=args.prefer_compact,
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
