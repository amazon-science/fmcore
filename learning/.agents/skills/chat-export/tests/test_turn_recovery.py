"""Check exact continuation cutoffs and complete, nonduplicated turn reads."""

import unittest

from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import chat_turns
import export_codex_chat as codex
from test_codex_export import SID, OTHER, message, row

CACHE = Path(__file__).resolve().parents[4] / ".cache/tests/chat-export"
CONT = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"


def write_log(root, physical, meta, events, start=0):
    folder = root / "sessions"
    folder.mkdir(exist_ok=True)
    suffix = "" if physical == meta["id"] else "_" + physical
    path = folder / f"rollout-{meta['id']}{suffix}.jsonl"
    rows = [row("session_meta", meta), *events]
    rows = json.loads(json.dumps(rows))
    for ordinal, item in enumerate(rows, start):
        item["ordinal"] = ordinal
    path.write_text("".join(json.dumps(item) + "\n" for item in rows))
    return path


def base(path, thread, cutoff, lines):
    prefix = b"".join(path.read_bytes().splitlines(keepends=True)[:lines])
    return {"thread_id": thread, "end_ordinal_exclusive": cutoff, "end_byte_offset": len(prefix)}


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(dir=CACHE)
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def export(self, *options):
        out = self.root / ("result-" + str(len(list(self.root.glob("*.md")))) + ".md")
        capture = io.StringIO()
        with redirect_stdout(capture), redirect_stderr(capture):
            code = codex.main(["--session-id", SID, "--codex-home", str(self.root), "--out", str(out), *options])
        self.assertIn(code, [0, 2], capture.getvalue())
        data = json.loads(Path(str(out) + ".turns.json").read_text())
        return code, out, data, capture.getvalue()

    def test_recorded_chain_excludes_abandoned_tails_and_keeps_real_repeats(self):
        parent = write_log(self.root, OTHER, {"id": OTHER, "timestamp": "2026-10-18T09:00:00Z"}, [
            message("user", "Seed", "u0"), message("assistant", "Seed reply", "a0"),
            message("user", "ABANDONED_PARENT", "old0")])
        first = write_log(self.root, SID, {"id": SID, "timestamp": "2026-10-18T10:00:00Z",
            "history_base": base(parent, OTHER, 3, 3)}, [
            message("user", "Repeat", "u1"), message("assistant", "First commentary", "a1", phase="commentary"),
            message("assistant", "First final", "a2", phase="final_answer"),
            message("user", "ABANDONED_CHILD", "old1")], start=3)
        write_log(self.root, CONT, {"id": SID, "timestamp": "2026-10-18T11:00:00Z",
            "history_base": base(first, SID, 7, 4)}, [
            message("user", "Repeat", "u2"), message("assistant", "Second answer", "a3"),
            row("compacted", {"replacement_history": [{"role": "user", "content": "Seed\n"},
                {"role": "assistant", "content": "Preserved earlier context"}]}),
            message("user", "Latest", "u3")], start=7)
        code, out, data, output = self.export("--turns", "0")
        users = [m["text"] for t in data["turns"] for m in t["messages"] if m["role"] == "user"]
        self.assertEqual(code, 0)
        self.assertEqual(users, ["Seed", "Repeat", "Repeat", "Latest"])
        self.assertNotIn("ABANDONED", out.read_text())
        self.assertEqual(out.read_text().count("Seed\n"), 1)
        self.assertLess(out.read_text().index("First commentary"), out.read_text().index("First final"))
        self.assertIn("END CHAT EXPORT", output)
        self.assertEqual(len(data["info"]["sources"]), 3)

    def test_default_is_last_30_turns_but_full_archive_is_retained(self):
        events = []
        for n in range(35):
            events += [message("user", f"Q{n}", f"u{n}"), message("assistant", f"A{n}a", f"a{n}"),
                       message("assistant", f"A{n}b", f"b{n}")]
        write_log(self.root, SID, {"id": SID}, events)
        code, out, data, output = self.export()
        self.assertEqual(code, 0)
        self.assertEqual(len(data["turns"]), 35)
        self.assertIn("## Turn 6\n", output)
        self.assertNotIn("## Turn 5\n", output)
        self.assertIn("Q34", output)
        self.assertNotIn("READ PLAN", output)
        capture = io.StringIO()
        with redirect_stdout(capture):
            self.assertEqual(chat_turns.read_chat(out, first=1, last=2), 0)
        self.assertIn("Q0", capture.getvalue())
        self.assertNotIn("Q2\n", capture.getvalue())
        self.assertIn("count=2", capture.getvalue())

    def test_copy_ids_are_removed_without_collapsing_repeated_text(self):
        original = [message("user", "Again", "u1"), message("assistant", "Reply", "a1"),
                    row("compacted", {"message": "Unique recorded summary"})]
        write_log(self.root, SID, {"id": SID, "timestamp": "2026-10-18T10:00:00Z"}, original)
        write_log(self.root, CONT, {"id": SID, "timestamp": "2026-10-18T11:00:00Z"},
                  original + [message("user", "Again", "u2")])
        _, _, data, _ = self.export()
        users = [m["text"] for t in data["turns"] for m in t["messages"] if m["role"] == "user"]
        self.assertEqual(users, ["Again", "Again"])
        self.assertEqual(sum(m["text"] == "Unique recorded summary" for t in data["turns"] for m in t["messages"]), 1)

    def test_missing_recorded_predecessor_is_reported_as_partial(self):
        write_log(self.root, SID, {"id": SID, "history_base": {"thread_id": OTHER,
            "end_ordinal_exclusive": 5, "end_byte_offset": 99}}, [message("user", "Retain this", "u1")])
        code, _, data, output = self.export()
        self.assertEqual(code, 2)
        self.assertTrue(data["info"]["warnings"])
        self.assertIn("partial", output)
        self.assertIn("Retain this", output)

    def test_explicit_range_can_recover_turns_outside_the_default_window(self):
        write_log(self.root, SID, {"id": SID}, [message("user", f"Q{n}", f"u{n}") for n in range(40)])
        _, _, data, output = self.export("--from-turn", "1", "--to-turn", "2")
        self.assertEqual(len(data["turns"]), 40)
        self.assertIn("## Turn 1\n", output)
        self.assertIn("count=2", output)

    def test_attachment_only_prompt_starts_a_turn_and_keeps_its_reference(self):
        record = row("response_item", {"type": "message", "role": "user", "id": "file-user",
                     "content": [{"type": "input_file", "filename": "notes.pdf"}]})
        entries, _ = codex.entries_from_rows([(1, record)])
        self.assertEqual(len(codex.segment(entries)), 1)
        self.assertIn("notes.pdf", entries[0].text)

    def test_modified_markdown_is_not_read_against_a_stale_turn_index(self):
        out = self.root / "chat.md"
        out.write_text("original")
        chat_turns.save_archive(out, [{"index": 1, "messages": [{"role": "user", "text": "original"}]}])
        out.write_text("changed")
        with self.assertRaises(ValueError):
            chat_turns.load_chat(out)

    def test_notion_events_count_all_assistant_responses_in_each_turn(self):
        path = self.root / "events.jsonl"
        records = [{"type": "user.message", "body": "Q1"},
                   {"type": "agent.message", "body": "Commentary"},
                   {"type": "agent.message", "body": "Final"},
                   {"type": "tool_result", "body": "Hidden tool"},
                   {"type": "user.message", "body": "Q2"}]
        path.write_text("".join(json.dumps(record) + "\n" for record in records))
        turns, _ = chat_turns.load_chat(path)
        self.assertEqual(len(turns), 2)
        self.assertEqual([m["text"] for m in turns[0]["messages"]], ["Q1", "Commentary", "Final"])
        self.assertNotIn("Hidden tool", chat_turns.render(turns))

    def test_assistant_responses_continue_the_same_turn_across_files(self):
        first = write_log(self.root, SID, {"id": SID, "timestamp": "2026-10-18T10:00:00Z"},
                          [message("user", "Question", "u1"), message("assistant", "Before resume", "a1")])
        write_log(self.root, CONT, {"id": SID, "timestamp": "2026-10-18T11:00:00Z",
            "history_base": base(first, SID, 3, 3)},
            [message("assistant", "After resume", "a2"), message("user", "Next", "u2")], start=3)
        _, _, data, _ = self.export()
        self.assertEqual(len(data["turns"]), 2)
        self.assertEqual([m["text"] for m in data["turns"][0]["messages"]],
                         ["Question", "Before resume", "After resume"])

    def test_whitespace_unicode_and_embedded_role_headings_are_preserved(self):
        text = "  α🙂漢字\r\n## Turn 99\n# User\n" + "`" * 9 + "\n" + "X" * 20000
        turns = chat_turns.group_messages([{"role": "user", "text": text},
                    {"role": "assistant", "text": "Commentary"}, {"role": "assistant", "text": "Final"}])
        output = chat_turns.render(chat_turns.choose(turns))
        self.assertIn(text, output)
        self.assertIn("count=1", output)

    def test_full_saved_html_exports_keep_their_complete_turn_index(self):
        checkout = self.root / "checkout"
        scripts = checkout / ".agents" / "skills" / "chat-export" / "scripts"
        shutil.copytree(SCRIPTS, scripts, ignore=shutil.ignore_patterns("__pycache__"))
        templates = {
            ("chatgpt_chat_html_to_md", "chatgpt"): ('<div><h4 data-conversation-role="user">User</h4><div class="whitespace-pre-wrap">{text}</div></div>',
                                      '<div><h4 data-conversation-role="assistant">ChatGPT</h4><div class="markdown"><p>{text}</p></div></div>'),
            ("claude_chat_html_to_md", "claude-ai"): ('<div data-transcript-row><div data-testid="user-message"><div class="contents"><p>{text}</p></div></div></div>',
                '<div data-transcript-row><div data-cds="AssistantMessage"><div><section><div data-cds="Prose"><div class="standard-markdown"><p>{text}</p></div></div></section></div></div></div>'),
            ("notion_scraper", "notion-html"): ('<div data-agent-chat-user-step-id="{n}"><span data-content-editable-leaf="true">{text}</span></div>',
                              '<div data-content-editable-root="true"><div class="notion-selectable notion-text-block"><span data-content-editable-leaf="true">{text}</span></div></div>'),
            ("notion_shared_chat_scraper", "notion-shared-html"): ('<div><div style="background-color: var(--ca-bacTerTra)"><p>{text}</p></div></div>',
                                          '<div><div class="notion-shared-chat-markdown"><p>{text}</p></div></div>'),
        }
        for (name, provider), (user, assistant) in templates.items():
            with self.subTest(provider=name):
                html = self.root / (name + ".html")
                html.write_text('<html><body>' + ''.join(user.format(n=n, text="Same question") +
                    assistant.format(text="Same answer") for n in range(2)) + '</body></html>')
                out = self.root / (name + "-chosen.md")
                result = subprocess.run([sys.executable, str(SCRIPTS / (name + ".py")), str(html), "-o", str(out)],
                                        text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                turns, _ = chat_turns.load_chat(out)
                self.assertEqual(len(turns), 2)
                self.assertEqual([[m["role"] for m in t["messages"]] for t in turns],
                                 [["user", "assistant"], ["user", "assistant"]])
                capture = io.StringIO()
                with redirect_stdout(capture):
                    self.assertEqual(chat_turns.read_chat(out, 1), 0)
                self.assertIn("## Turn 2\n", capture.getvalue())
                self.assertNotIn("## Turn 1\n", capture.getvalue())
                self.assertEqual(out.read_text().count("Same question"), 2)

                cache = checkout / ".cache" / "chat-exports" / provider
                command = [sys.executable, str(scripts / (name + ".py")), str(html)]
                first_text = html.read_text()
                for question in ("Same question", "New question"):
                    html.write_text(first_text.replace("Same question", question))
                    default = subprocess.run(command, cwd=self.root, text=True, capture_output=True)
                    self.assertEqual(default.returncode, 0, default.stderr)
                exports = list(cache.glob("*/conversation.md"))
                self.assertEqual(len(exports), 2)
                questions = []
                for export in exports:
                    recovered, _ = chat_turns.load_chat(export.parent)
                    self.assertEqual(len(recovered), 2)
                    questions.append(recovered[0]["messages"][0]["text"])
                self.assertCountEqual(questions, ["Same question", "New question"])
                self.assertFalse(html.with_suffix(".md").exists())
                self.assertFalse(Path(str(html.with_suffix(".md")) + ".turns.json").exists())

    def test_moved_html_export_keeps_local_links_and_images(self):
        source_dir = self.root / "Saved pages"
        source_dir.mkdir()
        html = source_dir / "chat.html"
        html.write_text('<h4 data-conversation-role="assistant">ChatGPT</h4><div class="markdown"><p>'
                        '<a href="notes.pdf#page=2">Notes</a> <img src="chat_files/plot.png" alt="plot"> '
                        '<a href="https://example.com">External</a> <a href="#top">Top</a></p></div>')
        out = self.root / "chosen.md"
        subprocess.run([sys.executable, str(SCRIPTS / "chatgpt_chat_html_to_md.py"), str(html),
                        "-o", str(out)], check=True, capture_output=True)
        text = out.read_text()
        self.assertIn("[Notes](Saved%20pages/notes.pdf#page=2)", text)
        self.assertIn("![plot](Saved%20pages/chat_files/plot.png)", text)
        self.assertIn("[External](https://example.com)", text)
        self.assertIn("[Top](#top)", text)
        turns, _ = chat_turns.load_chat(out)
        self.assertIn("Saved%20pages/notes.pdf#page=2", turns[0]["messages"][0]["text"])

    def test_continuation_links_win_when_the_recorded_clocks_go_backwards(self):
        first = write_log(self.root, SID, {"id": SID, "timestamp": "2026-10-18T12:00:00Z"},
            [message("user", "Original", "u1"), message("assistant", "Reply", "a1"),
             message("user", "ABANDONED", "old")])
        write_log(self.root, CONT, {"id": SID, "timestamp": "2026-10-18T11:00:00Z",
            "history_base": base(first, SID, 3, 3)}, [message("user", "Active continuation", "u2")], start=3)
        code, out, data, _ = self.export()
        self.assertEqual(code, 0)
        self.assertEqual(len(data["turns"]), 2)
        self.assertIn("Active continuation", out.read_text())
        self.assertNotIn("ABANDONED", out.read_text())

    def test_mirrored_message_split_across_files_does_not_create_an_extra_turn(self):
        mirror = row("event_msg", {"type": "item_completed", "turn_id": "t1", "item": {
            "type": "UserMessage", "id": "event-user", "content": [{"type": "text", "text": "Boundary user"}]}})
        first = write_log(self.root, SID, {"id": SID, "timestamp": "2026-10-18T10:00:00Z"}, [mirror])
        write_log(self.root, CONT, {"id": SID, "timestamp": "2026-10-18T11:00:00Z",
            "history_base": base(first, SID, 2, 2)}, [message("user", "Boundary user", "canonical-user"),
            message("assistant", "Boundary answer", "answer")], start=2)
        code, _, data, _ = self.export()
        self.assertEqual(code, 0)
        self.assertEqual(len(data["turns"]), 1)
        self.assertEqual([m["text"] for m in data["turns"][0]["messages"]],
                         ["Boundary user", "Boundary answer"])

    def test_old_cache_paths_resolve_after_export_store_rename(self):
        root = Path(__file__).resolve().parents[4]
        new = root / '.cache/chat-exports'
        new.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=new) as directory:
            path = Path(directory) / 'conversation.md'
            path.write_text('Preserved Markdown')
            turns = [{"index": 1, "messages": [{"role": "user", "text": "Preserved message"}]}]
            chat_turns.save_archive(path, turns)
            old = root / '.cache/chat-export' / path.relative_to(new)
            recovered, _ = chat_turns.load_chat(old)
            self.assertEqual(recovered, turns)
            self.assertFalse(old.exists())


if __name__ == "__main__":
    unittest.main()
