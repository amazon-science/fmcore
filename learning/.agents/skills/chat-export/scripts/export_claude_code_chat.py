#!/usr/bin/env python3
"""Read user-visible Claude Code turns from one identified parent transcript."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from uuid import UUID

from chat_turns import DEFAULT_TURNS, choose, context_before, group_messages, render, save_archive


CACHE = Path(__file__).resolve().parents[4] / '.cache' / 'chat-exports' / 'claude-code'
COMMAND = re.compile(r'^\s*<(?:command-name|command-message|command-args|local-command-stdout|local-command-caveat)>')


def locate(explicit_id, transcript):
    value = explicit_id or (Path(transcript).stem if transcript else os.environ.get('CLAUDE_CODE_SESSION_ID'))
    if not value:
        raise ValueError('No current Claude Code session ID. Supply --session-id UUID or --transcript FILE.')
    sid = str(UUID(value))
    if transcript:
        path = Path(transcript).expanduser().resolve()
        if 'subagents' in path.parts or path.suffix != '.jsonl' or path.stem != sid:
            raise ValueError('Select the parent <session-id>.jsonl for the requested session.')
        return sid, path
    config = Path(os.environ.get('CLAUDE_CONFIG_DIR') or Path.home() / '.claude').expanduser()
    matches = list((config / 'projects').glob(f'*/{sid}.jsonl'))
    if len(matches) != 1:
        raise ValueError(f'Found {len(matches)} parent transcripts for {sid}. Supply its exact --transcript FILE.')
    return sid, matches[0]


def blocks_of(message: dict) -> list[dict]:
    """Normalize message.content into a list of block dicts."""
    content = message.get("content")
    if isinstance(content, list):
        return [b for b in content if isinstance(b, dict)]
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return []


def attachment_pointer(block):
    source = block.get('source')
    if not isinstance(source, dict):
        source = {}
    for value in (block.get('path'), block.get('filename'), block.get('title'), source.get('path'), source.get('url')):
        if isinstance(value, str) and value and not value.lower().startswith('data:'):
            return f'[Attachment: {value}]'
    return f"[Attachment: {block['type']}; no local path recorded]"


def public_record(row):
    role = row.get('type')
    if role == 'system' and row.get('subtype') == 'compact_boundary':
        return 'compaction', 'Compaction recorded.'
    if role not in ('user', 'assistant') or (row.get('isMeta') and not row.get('isCompactSummary')):
        return None
    message = row.get('message')
    if not isinstance(message, dict):
        raise ValueError('Invalid Claude Code message object.')
    blocks = blocks_of(message)
    if row.get('toolUseResult') is not None and not any(b.get('type') == 'tool_result' for b in blocks):
        return None
    pieces = []
    for block in blocks:
        if block.get('type') == 'text' and isinstance(block.get('text'), str):
            pieces.append(block['text'])
        elif block.get('type') in ('image', 'document', 'file', 'image_url', 'input_file'):
            pieces.append(attachment_pointer(block))
    if not pieces or not any(pieces):
        return None
    text = '\n'.join(pieces)
    if role == 'user' and row.get('isCompactSummary'):
        role = 'compaction_summary'
    elif role == 'user' and COMMAND.match(text):
        role = 'command'
    return role, text


def parse_transcript(path, sid):
    messages, warnings, seen = [], [], {}
    verified = False
    with path.open('rb') as stream:
        remaining = os.fstat(stream.fileno()).st_size
        line = 0
        while remaining:
            raw = stream.readline(remaining)
            if not raw:
                warnings.append('Transcript shortened during the read.')
                break
            line += 1
            remaining -= len(raw)
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except (UnicodeError, ValueError):
                warnings.append(f'Unreadable JSON at transcript line {line}.')
                continue
            if not isinstance(row, dict):
                warnings.append(f'Invalid record at transcript line {line}.')
                continue
            if row.get('isSidechain'):
                continue
            identity = row.get('sessionId')
            if identity and identity != sid:
                raise ValueError(f'Session identity mismatch at line {line}; no export written.')
            if identity == sid:
                verified = True
            try:
                public = public_record(row)
            except ValueError as exc:
                warnings.append(f'Invalid message at transcript line {line}: {exc}')
                continue
            if public is None:
                continue
            uid = row.get('uuid')
            if uid:
                if seen.get(uid) == public:
                    continue
                if uid in seen:
                    warnings.append(f'Conflicting records for the same UUID at line {line}; both retained.')
                seen[uid] = public
            role, text = public
            messages.append({'role': role, 'text': text, 'timestamp': row.get('timestamp'),
                             'source_file': str(path), 'source_line': line})
    if not verified:
        raise ValueError('No matching sessionId in the parent transcript; no export written.')
    return group_messages(messages), warnings


def save_export(destination, sid, text, turns, info):
    if destination:
        path = destination.expanduser().resolve()
        if path == Path(info['transcript']) or Path(str(path) + '.turns.json').exists():
            raise ValueError('Choose a new output path; the source and existing archives cannot be overwritten.')
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = path.open('x', encoding='utf-8', newline='')
    else:
        folder = CACHE / sid
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        stream = tempfile.NamedTemporaryFile(mode='w', prefix='claude-code-', suffix='.md', dir=folder,
                                             encoding='utf-8', newline='', delete=False)
        path = Path(stream.name)
    try:
        with stream:
            stream.write(text)
        archive = save_archive(path, turns, info, exclusive=True)
    except (OSError, ValueError):
        path.unlink(missing_ok=True)
        raise
    return path, archive


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session-id', help='Verified Claude Code session UUID (default: CLAUDE_CODE_SESSION_ID).')
    parser.add_argument('--transcript', type=Path, help='Exact parent <session-id>.jsonl, for an explicit selection.')
    parser.add_argument('--turns', '--most-recent', type=int, default=DEFAULT_TURNS, help='Last N user turns; 0 = all.')
    parser.add_argument('--out', type=Path, help='New Markdown export path. A full .turns.json archive is saved beside it.')
    parser.add_argument('--no-read', action='store_true', help='Save the export and print metadata only.')
    args = parser.parse_args(argv)
    try:
        sid, path = locate(args.session_id, args.transcript)
        turns, warnings = parse_transcript(path, sid)
        selected = choose(turns, args.turns)
        if not selected or not any(t['index'] for t in selected):
            raise ValueError('No real user turns available in the requested transcript.')
        text = render(selected, f'Claude Code session {sid}', context_before(turns, selected))
        if warnings:
            text = 'STATUS: partial\n' + '\n'.join(f'WARNING: {w}' for w in warnings) + '\n\n' + text
        info = {'provider': 'claude-code', 'session_id': sid, 'transcript': str(path), 'warnings': warnings}
        destination, archive = save_export(args.out, sid, text, turns, info)
        print(f"STATUS: {'partial' if warnings else 'complete for the stored snapshot'}\nSESSION ID: {sid}")
        print(f'OUTPUT FILE: {destination}\nARCHIVE: {archive}')
        if not args.no_read:
            sys.stdout.write(text)
        elif warnings:
            print('\n'.join(warnings), file=sys.stderr)
        return 2 if warnings else 0
    except (OSError, ValueError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
