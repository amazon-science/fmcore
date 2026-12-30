"""End-to-end checks for native Claude Code session recovery."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from uuid import uuid4

BASE = Path(__file__).resolve().parents[1]
SCRIPT = BASE / 'scripts/export_claude_code_chat.py'
READER = BASE / 'scripts/chat_turns.py'
CACHE = BASE.parents[2] / '.cache/tests/chat-export'


class ClaudeCodeTests(unittest.TestCase):
    def setUp(self):
        CACHE.mkdir(parents=True, exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=CACHE)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.sid = str(uuid4())
        self.env = dict(os.environ, CLAUDE_CONFIG_DIR=str(self.root), CLAUDE_CODE_SESSION_ID=self.sid)
        self.path = self.root / 'projects/test' / f'{self.sid}.jsonl'
        self.path.parent.mkdir(parents=True)
        self.out = self.root / 'recovery.md'

    def row(self, role, content, **fields):
        return {'type':role, 'sessionId':self.sid, 'uuid':str(uuid4()),
                'message':{'role':role, 'content':content}, **fields}

    def write(self, rows):
        self.path.write_text(''.join(json.dumps(r)+'\n' for r in rows))

    def export(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), '--out', str(self.out), *map(str,args)],
                              env=self.env, capture_output=True, text=True)

    def archive(self):
        return json.loads(Path(str(self.out)+'.turns.json').read_text())

    def test_chronology_whitespace_and_attachment_only_turn(self):
        exact = '  Original\r\n question 尾  \n'
        before = self.row('assistant', [{'type':'thinking','thinking':'PRIVATE_FIXTURE'},
                                        {'type':'text','text':'  First reply  '}])
        self.write([self.row('user',exact),before,before,
                    self.row('user','<local-command-stdout>settings</local-command-stdout>'),
                    self.row('user',[{'type':'tool_result','content':'TOOL_FIXTURE'}]),
                    self.row('system','',subtype='compact_boundary'),
                    self.row('user','summary',isCompactSummary=True,isMeta=True),
                    self.row('assistant','After boundary'),self.row('user','SIDE_FIXTURE',isSidechain=True),
                    self.row('user','META_FIXTURE',isMeta=True),
                    self.row('user',[{'type':'document','title':'paper.pdf','source':{'type':'base64','data':'FILE_FIXTURE'}}]),
                    self.row('assistant','After attachment')])
        process = self.export()
        self.assertEqual(process.returncode,0,process.stderr)
        turns = self.archive()['turns']
        self.assertEqual([m['role'] for m in turns[0]['messages']],
                         ['user','assistant','command','compaction','compaction_summary','assistant'])
        self.assertEqual(turns[0]['messages'][0]['text'],exact)
        self.assertEqual(turns[0]['messages'][1]['text'],'  First reply  ')
        self.assertIn('paper.pdf', turns[1]['messages'][0]['text'])
        self.assertEqual(len(turns),2)
        for omitted in ('PRIVATE_FIXTURE','SIDE_FIXTURE','TOOL_FIXTURE','META_FIXTURE','FILE_FIXTURE'):
            self.assertNotIn(omitted, json.dumps(turns))

    def test_last_30_with_real_repeats_and_saved_range_replay(self):
        self.write([self.row('system','',subtype='compact_boundary')]+
                   [self.row('user','same prompt') for _ in range(35)])
        process = self.export()
        self.assertEqual(process.returncode,0,process.stderr)
        self.assertIn('END CHAT EXPORT: turns 6-35; count=30;',process.stdout)
        self.assertEqual(len(self.archive()['turns']),36)  # full archive, including the preamble
        self.path.unlink()
        replay=subprocess.run([sys.executable,str(READER),str(self.out),'--from-turn','1','--to-turn','2'],
                              capture_output=True,text=True,env=self.env)
        self.assertEqual(replay.returncode,0,replay.stderr)
        self.assertEqual(replay.stdout.count('same prompt'),2)

    def test_never_guesses_session_or_overwrites_an_existing_export(self):
        self.write([self.row('user','original')])
        self.env.pop('CLAUDE_CODE_SESSION_ID')
        self.assertEqual(self.export().returncode,1)
        duplicate=self.root/'projects/another-project'/self.path.name
        duplicate.parent.mkdir()
        duplicate.write_bytes(self.path.read_bytes())
        self.assertEqual(self.export('--session-id',self.sid).returncode,1)
        self.assertFalse(self.out.exists())
        self.assertEqual(self.export('--transcript',self.path).returncode,0)
        original=self.out.read_bytes()
        self.assertEqual(self.export('--transcript',self.path).returncode,1)
        self.assertEqual(original,self.out.read_bytes())

    def test_foreign_identity_fails_and_unreadable_row_is_partial(self):
        self.write([self.row('user','safe'),self.row('assistant','FOREIGN',sessionId=str(uuid4()))])
        self.assertEqual(self.export().returncode,1)
        self.assertFalse(self.out.exists())
        self.write([self.row('user','recoverable')])
        with self.path.open('ab') as f:
            f.write(b'{"unfinished":')
        process=self.export()
        self.assertEqual(process.returncode,2,process.stderr)
        self.assertIn('recoverable',process.stdout)
        self.assertIn('Unreadable JSON at transcript line 2',process.stdout)
        replay=subprocess.run([sys.executable,str(READER),str(self.out)],capture_output=True,text=True)
        self.assertEqual(replay.returncode,2)
        self.assertIn('Unreadable JSON',replay.stderr)
