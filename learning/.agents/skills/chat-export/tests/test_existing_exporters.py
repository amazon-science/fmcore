"""Preserve existing Cursor and Antigravity exports after relocation."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
TEST_CACHE = ROOT / '.cache' / 'tests' / 'chat-export'
TEST_CACHE.mkdir(parents=True, exist_ok=True)
SID = '12345678-1234-1234-1234-123456789abc'


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cursor = load('export_cursor_chat')
antigravity = load('export_antigravity_chat')


class ExporterTests(unittest.TestCase):
    def test_defaults_use_the_repository_cache(self):
        self.assertEqual(cursor.DEFAULT_OUT_ROOT, ROOT / '.cache/chat-exports/cursor')
        self.assertEqual(antigravity.DEFAULT_OUT_ROOT, ROOT / '.cache/chat-exports/antigravity')

    def test_cursor_keeps_messages_and_drops_tool_blocks(self):
        with tempfile.TemporaryDirectory(dir=TEST_CACHE) as directory:
            transcript = Path(directory) / 'fixture.jsonl'
            records = [
                {'role': 'user', 'message': {'content': [{'type': 'text', 'text': '<user_query>Question</user_query>'}]}},
                {'role': 'assistant', 'message': {'content': [{'type': 'tool_use', 'name': 'hidden'}, {'type': 'text', 'text': 'Answer'}]}},
            ]
            transcript.write_text('\n'.join(json.dumps(record) for record in records))
            output = Path(directory) / 'out'
            with patch.object(cursor, 'find_transcript', return_value=transcript), \
                 patch.object(cursor, 'load_composer_header', return_value={'name': 'Fixture'}):
                path = cursor.write_export(chat_id=SID, turns_n=25, out_dir=output, keep_synthetic=False)
            text = path.read_text()
            self.assertIn('Question', text)
            self.assertIn('Answer', text)
            self.assertNotIn('hidden', text)
            meta = json.loads((output / 'meta.json').read_text())
            self.assertEqual(meta['turns_exported'], 1)

    def test_antigravity_keeps_explicit_turns(self):
        with tempfile.TemporaryDirectory(dir=TEST_CACHE) as directory:
            transcript = Path(directory) / 'fixture.jsonl'
            records = [
                {'type': 'USER_INPUT', 'source': 'USER_EXPLICIT', 'content': '<USER_REQUEST>Question</USER_REQUEST>'},
                {'type': 'PLANNER_RESPONSE', 'content': 'Answer'},
                {'type': 'GENERIC', 'content': 'HIDDEN_TOOL_RESULT'},
                {'type': 'USER_INPUT', 'source': 'INJECTED', 'content': 'HIDDEN_CONTEXT'},
            ]
            transcript.write_text('\n'.join(json.dumps(record) for record in records))
            with patch.object(antigravity, 'find_transcript', return_value=transcript), \
                 patch.object(antigravity, 'get_conversation_meta', return_value={}):
                path = antigravity.write_export(chat_id=SID, turns_n=25, out_dir=Path(directory) / 'out',
                                               keep_synthetic=False, prefer_compact=False)
            text = path.read_text()
            self.assertIn('Question', text)
            self.assertIn('Answer', text)
            self.assertNotIn('HIDDEN_TOOL_RESULT', text)
            self.assertNotIn('HIDDEN_CONTEXT', text)


    def test_native_readers_use_the_same_30_turn_default(self):
        self.assertEqual(cursor.build_parser().parse_args([]).turns, 30)
        self.assertEqual(antigravity.build_parser().parse_args([]).turns, 30)

    def test_native_exports_keep_earlier_turns_in_the_structured_archive(self):
        from chat_turns import load_chat
        with tempfile.TemporaryDirectory(dir=TEST_CACHE) as directory:
            transcript = Path(directory) / 'fixture.jsonl'
            rows = [{'role': role, 'message': {'content': text}} for role, text in
                    [('user', 'Q1'), ('assistant', 'Commentary'), ('assistant', 'Final'), ('user', 'Q2')]]
            transcript.write_text(''.join(json.dumps(row) + '\n' for row in rows) + '{unfinished')
            with patch.object(cursor, 'find_transcript', return_value=transcript), \
                 patch.object(cursor, 'load_composer_header', return_value={}):
                out = cursor.write_export(chat_id=SID, turns_n=1, out_dir=Path(directory) / 'out', keep_synthetic=False)
            turns, info = load_chat(out)
            self.assertEqual(len(turns), 2)
            self.assertEqual(turns[0]['messages'][1]['text'], 'Commentary\n\nFinal')
            self.assertTrue(info['warnings'])


if __name__ == '__main__':
    unittest.main()
