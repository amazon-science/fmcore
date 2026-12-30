"""Test recovery without losing messages, confusing sessions, or skipping text."""

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_codex_chat.py"
TEST_CACHE = Path(__file__).resolve().parents[4] / ".cache" / "tests" / "chat-export"
TEST_CACHE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SCRIPT.parent))
SPEC = importlib.util.spec_from_file_location("codex_revisit", SCRIPT)
export = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = export
SPEC.loader.exec_module(export)
SID = "12345678-1234-1234-1234-123456789abc"
OTHER = "87654321-4321-4321-4321-cba987654321"


def row(kind, payload, timestamp="2026-10-18T10:00:00Z"):
    return {"type": kind, "timestamp": timestamp, "payload": payload}


def message(role, text, identity, turn="t1", kinds=None, phase=""):
    info = {"turn_id": turn}
    if kinds:
        info["content_item_kinds"] = kinds
    return row("response_item", {
        "type": "message", "role": role, "id": identity, "phase": phase,
        "content": [{"type": "input_text" if role == "user" else "output_text", "text": text}],
        "internal_chat_message_metadata_passthrough": info,
    })


def completed(role, text, identity, turn="t1"):
    return row("event_msg", {
        "type": "item_completed", "turn_id": turn,
        "item": {"type": "UserMessage" if role == "user" else "AgentMessage",
                 "id": identity, "content": [{"type": "text", "text": text}]},
    })


def numbered(rows):
    return list(enumerate(rows, 1))


def args(**values):
    result = {"tools": False, "thinking": False, "include_meta": False, "max_tool_chars": 2000}
    result.update(values)
    return type("Args", (), result)()


def rendered(rows, **options):
    entries, warnings = export.entries_from_rows(numbered(rows))
    info = {
        "session_id": SID, "exported_at": "2026-10-18",
        "transcript": "fixture.jsonl", "sha256": "fixture",
        "warnings": warnings, "cwd": "/fixture",
    }
    return export.render(export.segment(entries), info, args(**options))


class RevisitTests(unittest.TestCase):
    def test_repeated_requests_survive_but_completed_event_copies_do_not(self):
        rows = [
            message("user", "Do this again.\n", "u1", kinds=["user.text"]),
            completed("user", "Do this again.\n", "item-1"),
            message("assistant", "Okay.\n", "a1"),
            completed("assistant", "Okay.\n", "item-2"),
            message("user", "Do this again.\n", "u2", kinds=["user.text"]),
            completed("user", "Do this again.\n", "item-3"),
        ]
        entries, _ = export.entries_from_rows(numbered(rows))
        self.assertEqual([entry.text for entry in entries], ["Do this again.\n", "Okay.\n", "Do this again.\n"])
        self.assertEqual([turn.index for turn in export.segment(entries)], [1, 2])

    def test_injected_context_is_optional_and_does_not_start_a_turn(self):
        rows = [
            message("user", "INJECTED_ONLY", "context", kinds=["environments.environment_context"]),
            message("developer", "PRIVATE_DEVELOPER", "d1"),
            message("user", "Real request", "u1", kinds=["user.text"]),
        ]
        plain = rendered(rows)
        self.assertNotIn("INJECTED_ONLY", plain)
        self.assertNotIn("PRIVATE_DEVELOPER", plain)
        self.assertIn("Turn 1: User", plain)
        with_meta = rendered(rows, include_meta=True)
        self.assertIn("INJECTED_ONLY", with_meta)
        self.assertNotIn("PRIVATE_DEVELOPER", with_meta)
        self.assertNotIn("Turn 2: User", with_meta)

    def test_legacy_event_messages_are_not_duplicated(self):
        rows = [
            row("event_msg", {"type": "user_message", "message": "Question"}),
            message("user", "Question", "u1", turn=""),
            row("event_msg", {"type": "agent_message", "message": "Answer"}),
            message("assistant", "Answer", "a1", turn=""),
        ]
        entries, _ = export.entries_from_rows(numbered(rows))
        self.assertEqual([entry.text for entry in entries], ["Question", "Answer"])

    def test_compaction_preserves_originals_summary_and_order(self):
        rows = [
            message("user", "Use the exact file name.", "u1"),
            message("assistant", "I will.", "a1"),
            row("event_msg", {"type": "context_compacted"}),
            row("compacted", {"message": "Summary incorrectly permits another name."}),
            message("user", "What did I actually say?", "u2"),
        ]
        text = rendered(rows)
        self.assertEqual(text.count("## Compaction boundary"), 1)
        self.assertLess(text.index("Use the exact file name."), text.index("I will."))
        self.assertLess(text.index("I will."), text.index("## Compaction boundary"))
        self.assertLess(text.index("## Compaction boundary"), text.index("Summary incorrectly permits"))
        self.assertLess(text.index("Summary incorrectly permits"), text.index("What did I actually say?"))

    def test_replacement_history_does_not_duplicate_retained_messages(self):
        original = "Original instruction"
        rows = [
            message("user", original, "u1"),
            row("compacted", {"message": "", "replacement_history": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": original}]},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Recorded replacement"}]},
            ]}),
        ]
        text = rendered(rows)
        self.assertEqual(text.count(original), 1)
        self.assertIn("Recorded replacement context", text)
        self.assertIn("Recorded replacement", text)

    def test_date_filters_keep_the_whole_turn_and_absolute_turn_number(self):
        entries = [
            export.Entry("user", "First", "2026-10-17T09:00:00Z"),
            export.Entry("assistant", "First answer", "2026-10-17T09:01:00Z"),
            export.Entry("user", "Second", "2026-10-17T23:59:00Z"),
            export.Entry("assistant", "Second answer", "2026-10-18T00:01:00Z"),
            export.Entry("user", "Third", "2026-10-18T00:02:00Z"),
        ]
        turns = export.select_turns(export.segment(entries), None, "2026-10-18")
        self.assertEqual([turn.index for turn in turns], [2, 3])
        self.assertEqual(turns[0].entries[0].text, "Second")
        last = export.select_turns(export.segment(entries), 1, None)
        self.assertEqual(last[0].index, 3)

    def test_tools_are_optional_and_clipping_never_changes_message_text(self):
        prose = "  Preserve spaces.\r\n" + "`" * 8 + "\n" + "X" * 4000
        rows = [
            message("user", prose, "u1"),
            row("response_item", {"type": "function_call", "name": "exec_command", "arguments": "TOOL_PAYLOAD" * 100}),
            row("response_item", {"type": "function_call_output", "output": "RESULT_PAYLOAD" * 100}),
            message("assistant", prose, "a1"),
        ]
        plain = rendered(rows, max_tool_chars=5)
        self.assertEqual(plain.count(prose), 2)
        self.assertNotIn("TOOL_PAYLOAD", plain)
        full = rendered(rows, tools=True, max_tool_chars=40)
        self.assertEqual(full.count(prose), 2)
        self.assertIn("Tool output truncated", full)
        self.assertLess(full.index("Tool call"), full.index("Tool result"))

    def test_thinking_exports_only_stored_summaries(self):
        rows = [row("response_item", {
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": "PUBLIC_SUMMARY"}],
            "content": [{"type": "reasoning_text", "text": "PRIVATE_REASONING"}],
            "encrypted_content": "ENCRYPTED_BYTES",
        })]
        text = rendered(rows, thinking=True)
        self.assertIn("PUBLIC_SUMMARY", text)
        self.assertNotIn("PRIVATE_REASONING", text)
        self.assertNotIn("ENCRYPTED_BYTES", text)

    def test_pages_cover_long_lines_unicode_and_crlf_exactly(self):
        samples = [
            "A" * 25000, "α🙂漢字\r\n" * 7000,
            "\n" + "X" * 5998 + "🙂" * 7000,
            "First\nSecond\n" * 3000,
        ]
        for text in samples:
            ranges = export.page_ranges(text)
            chunks = [text[start:end] for start, end in ranges]
            self.assertEqual("".join(chunks), text)
            self.assertTrue(all(len(chunk.encode("utf-8")) <= export.PAGE_BYTES for chunk in chunks))
            self.assertEqual(ranges[0][0], 0)
            self.assertEqual(ranges[-1][1], len(text))
            self.assertTrue(all(left[1] == right[0] for left, right in zip(ranges, ranges[1:])))

    def test_session_selection_uses_identity_and_rejects_ambiguity(self):
        with patch.dict(export.os.environ, {"CODEX_THREAD_ID": SID, "CODEX_SESSION_ID": SID}, clear=True):
            self.assertEqual(export.session_id(None), SID)
        with patch.dict(export.os.environ, {}, clear=True):
            with self.assertRaises(export.ExportError):
                export.session_id(None)
        with tempfile.TemporaryDirectory(dir=TEST_CACHE) as directory:
            root = Path(directory)
            active = root / "sessions"
            active.mkdir()
            intended = active / f"rollout-older-{SID}.jsonl"
            intended.write_text("")
            (active / f"rollout-newer-{OTHER}.jsonl").write_text("")
            self.assertEqual(export.find_transcript(root, SID), intended.resolve())
            archived = root / "archived_sessions"
            archived.mkdir()
            (archived / f"rollout-copy-{SID}.jsonl").write_text("")
            with self.assertRaises(export.ExportError):
                export.find_transcript(root, SID)

    def test_partial_input_is_saved_and_source_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory(dir=TEST_CACHE) as directory:
            transcript = Path(directory) / "fixture.jsonl"
            rows = [
                row("session_meta", {"id": SID, "cwd": "/fixture"}),
                message("user", "Original request", "u1"),
            ]
            transcript.write_text("\n".join(json.dumps(item) for item in rows) + '\n{"unfinished":')
            output = Path(directory) / "export.md"
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                status = export.main(["--transcript", str(transcript), "--out", str(output)])
            self.assertEqual(status, 2)
            self.assertIn("Original request", output.read_text())
            self.assertIn("partial", output.read_text())
            original = transcript.read_bytes()
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                status = export.main(["--transcript", str(transcript), "--out", str(transcript)])
            self.assertEqual(status, 1)
            self.assertEqual(transcript.read_bytes(), original)

    def test_continuation_filename_is_found_and_cannot_be_silently_omitted(self):
        with tempfile.TemporaryDirectory(dir=TEST_CACHE) as directory:
            root = Path(directory)
            active = root / "sessions"
            active.mkdir()
            continuation = active / f"rollout-continued-{SID}_{OTHER}.jsonl"
            continuation.write_text("")
            self.assertEqual(export.find_transcript(root, SID), continuation.resolve())
            original = active / f"rollout-original-{SID}.jsonl"
            original.write_text("")
            with self.assertRaises(export.ExportError) as caught:
                export.find_transcript(root, SID)
            self.assertIn(str(continuation.resolve()), str(caught.exception))
            self.assertIn(str(original.resolve()), str(caught.exception))

    def test_session_listing_uses_metadata_instead_of_the_continuation_suffix(self):
        with tempfile.TemporaryDirectory(dir=TEST_CACHE) as directory:
            root = Path(directory)
            active = root / "sessions"
            active.mkdir()
            continuation = active / f"rollout-continued-{SID}_{OTHER}.jsonl"
            continuation.write_text(json.dumps(row("session_meta", {"id": SID})) + "\n")
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(export.list_sessions(root), 0)
            self.assertIn(f" | {SID} | ", output.getvalue())
            self.assertNotIn(f" | {OTHER} | ", output.getvalue())

    def test_read_commands_return_only_page_text_and_preserve_crlf(self):
        with tempfile.TemporaryDirectory(dir=TEST_CACHE) as directory:
            path = Path(directory) / "export with spaces.md"
            text = "Line\r\n" * 2000 + "🙂\n"
            path.write_bytes(text.encode("utf-8"))
            recovered = b""
            for page in range(1, len(export.page_ranges(text)) + 1):
                result = subprocess.run(
                    [sys.executable, str(SCRIPT), "--read-export", str(path), "--page", str(page)],
                    capture_output=True, check=True,
                )
                recovered += result.stdout
                self.assertIn(b"SHA256=", result.stderr)
            self.assertEqual(recovered, path.read_bytes())


if __name__ == "__main__":
    unittest.main()
