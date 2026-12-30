"""Codex paste snapshots and pointer-only document attachments."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_turn_recovery as logs


def wrapper(*paths, request='Please follow these instructions.'):
    listings = '\n\n'.join(f'## "{p.name}": {p}' for p in paths)
    return f'\n# Files pasted by the user:\n\n{listings}\n\n## My request:\n{request}'


class AttachmentTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=logs.CACHE)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.store = self.root / 'attachments' / logs.OTHER
        self.store.mkdir(parents=True)
        self.out = self.root / 'result.md'

    def run_cli(self, *args):
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            code = logs.codex.main(['--codex-home', str(self.root), *map(str, args)])
        return code, output.getvalue()

    def export(self, events):
        logs.write_log(self.root, logs.SID, {'id': logs.SID}, events)
        return self.run_cli('--session-id', logs.SID, '--out', self.out)

    def test_pastes_survive_continuation_and_saved_reads_without_opening_documents(self):
        paste, second, pdf, md = [self.store / n for n in ('Pasted text.txt', 'another.TXT', 'paper.pdf', 'guide.md')]
        content = '  Full question\r\n## Turn 99\n`````\n尾\n'
        paste.write_bytes(content.encode()); second.write_text('Another instruction')
        pdf.write_bytes(b'%PDF-1.4 should never be read'); md.write_text('Do not load this document')
        prompt = wrapper(paste, second, pdf, md, paste)
        first = logs.write_log(self.root, logs.SID, {'id': logs.SID}, [logs.message('user', prompt, 'u1')])
        logs.write_log(self.root, logs.CONT, {'id': logs.SID, 'timestamp':'2026-10-19T11:00:00Z',
                       'history_base': logs.base(first, logs.SID, 2, 2)}, [logs.message('assistant', 'Done', 'a1')], start=2)
        with patch('io.open', wraps=io.open) as opened:
            status, output = self.run_cli('--session-id', logs.SID, '--out', self.out)
        paths = [call.args[0] for call in opened.call_args_list]
        self.assertNotIn(pdf, paths); self.assertNotIn(md, paths); self.assertEqual(paths.count(paste), 1)
        self.assertEqual(status, 0, output); self.assertEqual(output.count(content), 1)
        data = json.loads(Path(str(self.out) + '.turns.json').read_text())
        self.assertEqual([m['role'] for m in data['turns'][0]['messages']], ['user','assistant'])
        self.assertIn('Another instruction', data['turns'][0]['messages'][0]['text'])
        paste.unlink(); second.unlink()
        status, replay = self.run_cli('--read-export', self.out)
        self.assertEqual(status, 0, replay); self.assertIn(content, replay)
        self.assertIn(str(pdf), replay); self.assertIn(str(md), replay)
        self.assertNotIn('should never be read', replay); self.assertNotIn('Do not load this document', replay)

    def test_native_file_references_and_inline_bytes(self):
        paste = self.store / 'Instruction with spaces.txt'; paste.write_text('Native file instructions')
        record = logs.row('response_item', {'type':'message','role':'user','content':[
            {'type':'input_file','file_url':paste.as_uri()},
            {'type':'input_file','file_url':'data:application/pdf;base64,SENSITIVE_BYTES','filename':'paper.pdf'},
            {'type':'input_file','file_data':'SENSITIVE_BYTES','path':str(self.store/'guide.md')}]})
        status, output = self.export([record]); self.assertEqual(status, 0, output)
        self.assertIn('Native file instructions', output); self.assertIn('paper.pdf', output)
        self.assertIn(str(self.store/'guide.md'), output); self.assertNotIn('SENSITIVE_BYTES', output)

    def test_missing_paste_is_partial_and_plain_or_quoted_paths_are_not_opened(self):
        real = self.store / 'kept.txt'; real.write_text('CONTENTS_NOT_REQUESTED')
        missing = self.store / 'missing.txt'
        status, output = self.export([logs.message('user', wrapper(missing, request=wrapper(real)), 'u1'),
            logs.message('assistant', wrapper(real), 'a1'), logs.message('user', f'Mention: {real}', 'u2')])
        self.assertEqual(status, 2, output); self.assertIn('Pasted instruction unavailable', output)
        self.assertNotIn('CONTENTS_NOT_REQUESTED', output); self.assertIn(str(real), output)

    def test_link_or_external_path_never_supplies_a_paste(self):
        other = self.root / 'original.txt'; other.write_text('OUTSIDE_BODY')
        link = self.store / 'looks-pasted.txt'; link.symlink_to(other)
        status, output = self.export([logs.message('user', wrapper(link, other), 'u1')])
        self.assertEqual(status, 2, output); self.assertNotIn('OUTSIDE_BODY', output)

    def test_old_archive_recovers_a_selected_paste_without_changing_files(self):
        paste = self.store/'Pasted text.txt'; paste.write_text('Previously omitted instructions')
        self.out.write_text('historical markdown'); turns=logs.chat_turns.group_messages([
            {'role':'user','text':wrapper(self.store/'missing.txt')}, {'role':'user','text':wrapper(paste)}])
        archive = logs.chat_turns.save_archive(self.out,turns,{'session_id':logs.SID,'sources':[]})
        before=archive.read_bytes(); status, output=self.run_cli('--read-export', self.out,'--turns','1')
        self.assertEqual(status, 0, output); self.assertIn('Previously omitted instructions', output)
        self.assertEqual(before, archive.read_bytes()); self.assertEqual(self.out.read_text(),'historical markdown')

    def test_only_surviving_user_replacement_includes_paste(self):
        paste = self.store / 'Pasted text.txt'
        paste.write_text('Recovered instruction')
        fallback = logs.row('compacted', {'replacement_history': [
            {'role': 'user', 'content': wrapper(paste)},
            {'role': 'assistant', 'content': 'An earlier response'}]})
        status, output = self.export([fallback, logs.message('user', 'Continue', 'u2')])
        self.assertEqual(status, 0, output)
        self.assertEqual(output.count('Recovered instruction'), 1)

    def test_legacy_native_attachment_pointer_and_local_image(self):
        paste = self.store / 'Pasted text.txt'
        paste.write_text('Archived native instruction')
        self.out.write_text('Historical text')
        turns = logs.chat_turns.group_messages([{'role': 'user', 'text': f'Instruction\n[File reference: {paste}]'}])
        logs.chat_turns.save_archive(self.out, turns, {'session_id': logs.SID, 'sources': []})
        status, output = self.run_cli('--read-export', self.out)
        self.assertEqual(status, 0, output)
        self.assertIn('Archived native instruction', output)
        image = {'type':'input_image', 'path':str(self.store/'pic.png'), 'image_url':'data:image/png;base64,INLINE_BYTES'}
        self.assertEqual(logs.codex.blocks_text([image]), f'[Image reference: {self.store / "pic.png"}]')
