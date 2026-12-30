"""Recover a Codex conversation through its recorded continuation chain."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile

from codex_attachments import include_pastes
from chat_turns import choose, context_before, read_chat, render, save_archive


class History:
    def __init__(self, core, home, sid):
        self.core, self.sid = core, sid
        self.paths = sorted(core.transcript_paths(home))
        self.cache, self.sources, self.warnings = {}, [], []

    def load(self, path):
        path = path.resolve()
        if path not in self.cache:
            data = path.read_bytes()
            header = json.loads(data.lstrip().split(b"\n", 1)[0])
            if not isinstance(header, dict) or header.get("type") != "session_meta" or not isinstance(header.get("payload"), dict):
                raise self.core.ExportError(f"No leading session metadata: {path}")
            self.cache[path] = (data, header["payload"], header.get("timestamp", ""))
        return self.cache[path]

    def candidates(self):
        pattern = re.compile(rf"(?:^|[-_]){re.escape(self.sid)}(?=[_.])")
        result = []
        for path in self.paths:
            if pattern.search(path.name):
                _, meta, _ = self.load(path)
                if str(meta.get("id") or meta.get("session_id")) != self.sid:
                    raise self.core.ExportError(f"Transcript identity mismatch: {path}")
                result.append(path.resolve())
        if not result:
            raise self.core.ExportError(f"No transcripts found for {self.sid}.")
        return result

    def created(self, path):
        _, meta, timestamp = self.load(path)
        value = meta.get("timestamp") or timestamp
        stamp = self.core.parse_time(value if isinstance(value, str) else "")
        return stamp.isoformat() if stamp else ""

    def predecessor(self, token, end_byte):
        if not isinstance(token, str) or not token:
            raise self.core.ExportError("Recorded predecessor has no valid thread ID.")
        token = self.core.session_id(token)
        matches = [p for p in self.paths if p.stem.endswith(token)]
        if end_byte is not None:
            matches = [p for p in matches if len(self.load(p)[0]) >= end_byte]
        if not matches:
            raise self.core.ExportError(f"Missing recorded predecessor {token}.")
        prefixes = {self.load(p)[0][:end_byte] for p in matches}
        if len(prefixes) != 1:
            raise self.core.ExportError(f"Conflicting copies of predecessor {token}; select a transcript explicitly.")
        return matches[0].resolve()

    def visit(self, path, cutoff=None, end_byte=None, active=()):
        path = path.resolve()
        if path in active:
            raise self.core.ExportError("Continuation metadata contains a cycle.")
        data, meta, _ = self.load(path)
        base = meta.get("history_base")
        result = []
        if base:
            limit = base.get("end_ordinal_exclusive")
            boundary = base.get("end_byte_offset")
            if type(limit) is not int or limit < 0 or (boundary is not None and (type(boundary) is not int or boundary < 0)):
                raise self.core.ExportError("Invalid continuation cutoff metadata.")
            limit = min(cutoff, limit) if cutoff is not None else limit
            try:
                parent = self.predecessor(base["thread_id"], boundary)
                _, parent_meta, _ = self.load(parent)
                allowed = {meta.get("id") or meta.get("session_id"), base["thread_id"]}
                if (parent_meta.get("id") or parent_meta.get("session_id")) not in allowed:
                    raise self.core.ExportError("Recorded predecessor has an unrelated session identity.")
                result.extend(self.visit(parent, limit, boundary, (*active, path)))
            except self.core.ExportError as exc:
                self.warnings.append(str(exc))
        elif meta.get("forked_from_id"):
            self.warnings.append("An older fork has no exact history-base link; its missing ancestor was not guessed.")
        if end_byte is not None and (end_byte > len(data) or (end_byte and not data[:end_byte].endswith(b"\n"))):
            raise self.core.ExportError("A predecessor byte cutoff is incomplete or outside its snapshot.")
        snapshot = data[:end_byte]
        if not snapshot.strip():
            return result
        rows, warnings, digest, line_count = self.core.load_rows(path, snapshot)
        self.warnings.extend(f"{path.name}: {warning}" for warning in warnings)
        selected = []
        for line, row in rows:
            ordinal = row.get("ordinal")
            if cutoff is not None and isinstance(ordinal, int) and ordinal >= cutoff:
                continue
            if cutoff is not None and ordinal is None and end_byte is None:
                self.warnings.append(f"Cannot verify an ancestor record without its ordinal: {path.name}:{line}")
                continue
            selected.append((line, row))
        self.sources.append({"path": str(path), "sha256": digest, "lines": line_count, "used_bytes": len(snapshot),
                             "end_byte_offset": end_byte, "end_ordinal_exclusive": cutoff})
        return result + [(str(path), line, row) for line, row in selected]

    def parse_records(self, records):
        rows, locations, copied_events = [], {}, set()
        for path, line, record in records:
            payload = record.get("payload")
            item = payload.get("item") if isinstance(payload, dict) else None
            if record.get("type") == "event_msg" and isinstance(item, dict) and item.get("id"):
                key = (payload.get("type"), item["id"], json.dumps(item, sort_keys=True))
                if key in copied_events:
                    continue
                copied_events.add(key)
            number = len(rows) + 1
            rows.append((number, record))
            locations[number] = (path, line, record.get("ordinal"))
        entries, warnings = self.core.entries_from_rows(rows)
        self.warnings.extend(warnings)
        for entry in entries:
            entry.source_file, entry.source_line, entry.source_ordinal = locations[entry.source_line]
        return entries

    def recover(self, explicit=None):
        paths = [explicit.resolve()] if explicit else self.candidates()
        if not explicit and len(paths) > 1:
            referenced = {self.load(p)[1]["history_base"].get("thread_id") for p in paths
                          if isinstance(self.load(p)[1].get("history_base"), dict)}
            heads = [p for p in paths if p.stem[-36:] not in referenced]
            paths = heads or paths
        paths.sort(key=lambda p: (self.created(p), str(p)))
        if len(paths) > 1 and self.created(paths[-1]) == self.created(paths[-2]):
            if self.load(paths[-1])[0] != self.load(paths[-2])[0]:
                raise self.core.ExportError("Continuation creation times are ambiguous; select --transcript explicitly.")
        head = paths[-1]
        data, meta, _ = self.load(head)
        if not explicit and len(paths) > 1 and not meta.get("history_base"):
            entries = [entry for path in paths for entry in self.visit(path)]
        else:
            entries = self.visit(head)
        entries = self.parse_records(entries)
        originals = {entry.text.strip() for entry in entries if entry.kind in {"user", "assistant", "meta"}}
        seen, auxiliary, identities, result = set(), set(), {}, []
        for entry in entries:
            if entry.kind == "replacement" and entry.text.strip() in originals:
                continue
            if entry.kind not in {"user", "assistant", "meta", "thinking", "tool_call", "tool_result"}:
                ordinal = getattr(entry, "source_ordinal", None)
                auxiliary_key = (entry.kind, ordinal, entry.timestamp, entry.text)
                if ordinal is not None and auxiliary_key in auxiliary:
                    continue
                auxiliary.add(auxiliary_key)
            key = (entry.kind, entry.identity, entry.text, entry.phase)
            if entry.identity and key in seen:
                continue
            if entry.identity:
                identity = (entry.kind, entry.identity)
                if identity in identities and identities[identity] != entry.text:
                    self.warnings.append("A message ID has different recorded versions; both were retained.")
                identities[identity] = entry.text
                seen.add(key)
            result.append(entry)
        return result, meta


def visible(core, entry, args):
    if entry.kind == "meta" or (entry.kind == "replacement" and core.injected_user_message({}, entry.text)):
        return args.include_meta
    if entry.kind == "thinking":
        return args.thinking
    if entry.kind in {"tool_call", "tool_result"}:
        return args.tools
    return True


def serialize(core, turns, args):
    result = []
    for turn in turns:
        messages = []
        for entry in turn.entries:
            if visible(core, entry, args):
                text = core.clip(entry.text, args.max_tool_chars) if entry.kind in {"tool_call", "tool_result"} else entry.text
                messages.append({"role": entry.kind, "text": text, "phase": entry.phase,
                                 "timestamp": entry.timestamp, "source_file": getattr(entry, "source_file", ""),
                                 "source_line": entry.source_line, "source_ordinal": getattr(entry, "source_ordinal", None), "id": entry.identity})
        if messages or turn.index > 0:
            result.append({"index": turn.index, "messages": messages})
    return result


def run(core, argv=None):
    command = core.parser()
    args = command.parse_args(argv)
    if args.most_recent < 0 or args.max_tool_chars < 0:
        command.error("Turn count and tool-character limit must be nonnegative.")
    try:
        if args.page:
            if not args.read_export:
                command.error("--page requires --read-export.")
            return core.read_export(args.read_export.expanduser(), args.page)
        if args.read_export:
            return read_chat(args.read_export, args.most_recent, args.from_turn, args.to_turn,
                             codex_home=args.codex_home)
        if args.list:
            return core.list_sessions(args.codex_home.expanduser())
        explicit = args.transcript.expanduser().resolve() if args.transcript else None
        wanted = core.session_id(args.session_id) if not explicit or args.session_id else None
        history = History(core, args.codex_home.expanduser(), wanted)
        if explicit:
            _, source_meta, _ = history.load(explicit)
            value = source_meta.get("id") or source_meta.get("session_id")
            if not value:
                raise core.ExportError("The selected transcript has no session ID.")
            recorded = core.session_id(value)
            if wanted and wanted != recorded:
                raise core.ExportError(f"Transcript belongs to {recorded}, not {wanted}.")
            history.sid = recorded
        entries, source_meta = history.recover(explicit)
        attachment_root = args.codex_home.expanduser().absolute() / "attachments"
        paste_cache = {}
        for entry in entries:
            if entry.attachment_refs:
                entry.text, gaps = include_pastes(entry.text, entry.attachment_refs, attachment_root, paste_cache)
                history.warnings.extend(gaps)
        turns = core.segment(entries)
        count = None if args.from_turn is not None or args.to_turn is not None else args.most_recent or None
        selected = core.select_turns(turns, count, args.start_from)
        archive_turns = serialize(core, turns, args)
        selected = choose(serialize(core, selected, args), 0, args.from_turn, args.to_turn)
        if not selected:
            raise core.ExportError("No turns matched the requested range.")
        context = context_before(archive_turns, selected)
        warnings = list(dict.fromkeys(history.warnings))
        info = {"session_id": history.sid, "sources": history.sources, "warnings": warnings,
                "pasted_instructions_archived": True,
                "context": context, "cwd": source_meta.get("cwd")}
        text = render(selected, f"Codex session {history.sid}", context)
        if warnings:
            text = "STATUS: partial\n" + "\n".join("WARNING: " + w for w in warnings) + "\n\n" + text
        if args.out:
            destination = args.out.expanduser().resolve()
            if destination in history.cache or destination.exists() or Path(str(destination) + ".turns.json").exists():
                raise core.ExportError("--out must name a new file and cannot overwrite a source transcript.")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("x", encoding="utf-8", newline="") as stream:
                stream.write(text)
        else:
            folder = core.REPO_ROOT / ".cache" / "chat-exports" / "codex" / history.sid
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", delete=False,
                                             dir=folder, prefix="codex-", suffix=".md") as stream:
                stream.write(text)
                destination = Path(stream.name)
        archive = save_archive(destination, archive_turns, info, exclusive=True)
        print(f"STATUS: {'partial' if warnings else 'complete for the stored snapshot'}")
        print("The currently running turn may still be unfinished in this snapshot.")
        print(f"OUTPUT FILE: {destination}\nARCHIVE: {archive}\nSOURCE FILES: {len(history.sources)}")
        print(f"USER TURNS IN CHAT: {sum(t.index > 0 for t in turns)}\nUSER TURNS EXPORTED: {sum(t['index'] > 0 for t in selected)}")
        if not args.no_read:
            sys.stdout.write(text)
        return 2 if warnings else 0
    except (core.ExportError, OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
