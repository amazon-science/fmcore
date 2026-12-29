"""Check backend selection, source-image retention, and private diagnostics."""

import base64
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pymupdf


ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location('transcription_backend', SCRIPTS / 'transcribe_notes.py')
backend = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = backend
SPEC.loader.exec_module(backend)
import mistral_ocr as ocr

TEST_CACHE = ROOT / '.cache' / 'tests' / 'transcribe'
TEST_CACHE.mkdir(parents=True, exist_ok=True)


class BackendTests(unittest.TestCase):
    def test_native_ocr_requires_its_own_key(self):
        values = {key: '' for key in backend.ENV_ALL_KEYS}
        values.update(TRANSCRIBE_MODEL='mistral-ocr', MISTRAL_API_KEY='ocr-secret',
                      TRANSCRIBE_VERIFICATION_MODEL='reviewer', TRANSCRIBE_FIXING_MODEL='fixer')
        with patch.object(backend, '_read_env_keys', return_value=values):
            cfg = backend.load_model_config(ROOT / '.env.example', require_subagents=True)
        self.assertEqual(cfg.mistral_api_key, 'ocr-secret')
        self.assertEqual(cfg.base_url, '')
        self.assertEqual(cfg.api_key, '')

    def test_vision_backend_does_not_fall_back_to_mistral(self):
        values = {key: '' for key in backend.ENV_ALL_KEYS}
        values.update(TRANSCRIBE_MODEL='vision-model', MISTRAL_API_KEY='ocr-secret')
        with patch.object(backend, '_read_env_keys', return_value=values), redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                backend.load_model_config(ROOT / '.env.example')

    def test_status_masks_both_provider_keys(self):
        values = {key: '' for key in backend.ENV_ALL_KEYS}
        values.update(TRANSCRIBE_API_KEY='vision-secret', MISTRAL_API_KEY='ocr-secret')
        output = io.StringIO()
        with redirect_stdout(output):
            backend._print_env_status(values)
        self.assertNotIn('vision-secret', output.getvalue())
        self.assertNotIn('ocr-secret', output.getvalue())
        self.assertIn('MISTRAL_API_KEY=<set,', output.getvalue())

    def test_main_dispatch_uses_only_the_exact_selector(self):
        with tempfile.TemporaryDirectory(dir=TEST_CACHE) as directory:
            source = Path(directory) / 'source.pdf'
            source.touch()
            for model, expected in [('mistral-ocr', 'ocr-secret'), ('vision-model', None), ('openai/mistral-ocr', None)]:
                cfg = backend.ModelConfig(model, 'https://example.invalid/v1', 'vision-secret',
                                          mistral_api_key='ocr-secret')
                llm = Mock()
                with patch.object(backend, 'load_model_config', return_value=cfg), \
                     patch.object(backend, 'make_llm', return_value=llm) as make, \
                     patch.object(backend, 'transcribe_pdf') as convert, \
                     redirect_stdout(io.StringIO()):
                    self.assertEqual(backend.main([str(source)]), 0)
                self.assertEqual(convert.call_args.kwargs['mistral_api_key'], expected)
                self.assertEqual(make.called, expected is None)

    def test_ocr_batch_retains_images_and_reuses_a_successful_request(self):
        with tempfile.TemporaryDirectory(dir=TEST_CACHE) as directory:
            folder = Path(directory)
            source = folder / 'Source with spaces.pdf'
            with pymupdf.open() as document:
                for number in range(2):
                    page = document.new_page()
                    page.insert_text((72, 72), f'Synthetic page {number + 1}')
                document.save(source)
            image = base64.b64encode(b'fixture image bytes').decode()
            pages = [SimpleNamespace(markdown=f'## Page {number + 1}\n\n![figure](img-0.png)',
                                     images=[SimpleNamespace(id='img-0.png', image_base64=image)])
                     for number in range(2)]
            process = Mock(return_value=SimpleNamespace(pages=pages))
            client = SimpleNamespace(ocr=SimpleNamespace(process=process))
            output = folder / 'output'
            with patch.object(ocr, 'Mistral', return_value=client), \
                 patch.object(backend, 'check_qmd', return_value=[]), \
                 redirect_stdout(io.StringIO()):
                result = backend.transcribe_pdf(None, source, output, False, False,
                                                page_range=(1, 2), mistral_api_key='ocr-secret')
                backend.transcribe_pdf(None, source, output, False, False,
                                       page_range=(1, 2), mistral_api_key='ocr-secret')
            self.assertEqual(process.call_count, 1)
            figures = sorted((output / 'figures').iterdir())
            self.assertEqual(len(figures), 2)
            text = result.read_text()
            self.assertNotIn('](images/', text)
            for figure in figures:
                self.assertIn('](figures/' + figure.name + ')', text)
                self.assertNotIn(' ', figure.name)
            chunks = json.loads((output / '.work' / (source.stem + '-p1-2') / 'chunks.json').read_text())
            self.assertEqual([chunk['page'] for chunk in chunks], [0, 1])

    def test_lint_messages_identify_blocks_without_document_text(self):
        warnings = backend.lint_markdown('PRIVATE_DOCUMENT_TEXT $x')
        self.assertTrue(warnings)
        self.assertNotIn('PRIVATE_DOCUMENT_TEXT', '\n'.join(warnings))


    def test_image_failures_keep_document_text_private(self):
        from contextlib import redirect_stderr
        from PIL import Image
        with tempfile.TemporaryDirectory(dir=TEST_CACHE) as directory:
            source = Path(directory) / 'page.png'
            Image.new('RGB', (10, 10), 'white').save(source)
            marker = 'PRIVATE_DOCUMENT_TEXT'
            for model in ['vision-model', 'mistral-ocr']:
                out = Path(directory) / model
                cfg = backend.ModelConfig(model, 'https://example.invalid/v1', 'vision-key', mistral_api_key='ocr-key')
                captured = io.StringIO()
                with patch.object(backend, 'load_model_config', return_value=cfg), \
                     patch.object(backend, 'make_llm', return_value=Mock()), \
                     patch.object(backend, 'transcribe_pdf', side_effect=ValueError(marker)), \
                     patch.object(backend, 'transcribe_images', side_effect=ValueError(marker)), \
                     redirect_stdout(captured), redirect_stderr(captured):
                    result = backend.main([str(source), '--images', '--title', 'fixture', '-o', str(out)])
                self.assertEqual(result, 1)
                self.assertNotIn(marker, captured.getvalue())
                self.assertTrue(any(marker in log.read_text() for log in out.rglob('failure.txt')))


if __name__ == '__main__':
    unittest.main()
