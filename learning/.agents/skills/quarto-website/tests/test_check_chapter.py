"""Regression tests for chapter-source and rendered-content checks."""
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from bs4 import BeautifulSoup


script = Path(__file__).resolve().parents[1] / 'scripts' / 'check-chapter.py'
spec = spec_from_file_location('check_chapter', script)
checker = module_from_spec(spec)
spec.loader.exec_module(checker)


class ChapterChecks(unittest.TestCase):
    def test_same_html_and_path_different_figure(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            html = root / 'page.html'
            html.write_text('<main><figure><img src="shape%201.svg?v=2#top"></figure></main>')
            figure = root / 'shape 1.svg'
            html_before = sha256(html.read_bytes()).digest()
            results = []
            for label in ('2 units', '5 units'):
                figure.write_text(f'<svg xmlns="http://www.w3.org/2000/svg"><text>{label}</text></svg>')
                bundle = checker.RenderedBundle(html, root, html.read_bytes())
                route = Mock()
                route.request.url = checker.RENDER_ORIGIN + '/shape%201.svg?v=2#top'
                bundle.serve(route)
                route.fulfill.assert_called_once_with(body=figure.read_bytes(), content_type='image/svg+xml')
                self.assertEqual(bundle.digests, {'shape 1.svg': sha256(figure.read_bytes()).digest()})
                output = StringIO()
                with redirect_stdout(output):
                    checker.report_assets(bundle.digests)
                results.append(output.getvalue().splitlines()[-1])
            self.assertEqual(sha256(html.read_bytes()).digest(), html_before)
            self.assertNotEqual(*results)

    def test_bundle_rejects_missing_or_escaped_files_and_excludes_remote_origins(self):
        with TemporaryDirectory() as name:
            parent = Path(name).resolve()
            root = parent / 'site'
            root.mkdir()
            html = root / 'page.html'
            html.write_text('<main>Chapter</main>')
            other = parent / 'outside.txt'
            other.write_text('Outside site output')
            (root / 'link').symlink_to(other)
            bundle = checker.RenderedBundle(html, root, html.read_bytes())
            for path in ('missing.png', '%2e%2e%2foutside.txt', 'link'):
                route = Mock()
                route.request.url = checker.RENDER_ORIGIN + '/' + path
                bundle.serve(route)
                route.abort.assert_called_once()
                route.fulfill.assert_not_called()
            self.assertEqual(len(bundle.failures), 3)
            route = Mock()
            route.request.url = 'https://cdn.example/resource.js?version=1'
            bundle.serve(route)
            route.abort.assert_called_once()
            self.assertEqual(bundle.external_origins, {'cdn.example'})
            self.assertEqual(bundle.digests, {})

    def test_prose_excludes_source_callout_and_hidden_grading(self):
        section = BeautifulSoup('''<section><h2>Heading</h2><div class="callout"><div class="callout-header">
          Note Sources for this section</div>Publisher name</div><p>Three visible words.</p>
          <div class="exercise">Feedback and choices</div><figure>Caption</figure><math>x</math>
          <table><tr><td>Table</td></tr></table><code>identifier</code></section>''', 'html.parser').section
        self.assertEqual(checker.prose_count(section), 3)

    def test_top_level_and_nested_paths_are_different(self):
        with TemporaryDirectory() as name:
            root = Path(name).resolve()
            index = root / 'Test.qmd'
            chapter = root / 'Test'
            chapter.mkdir()
            part = chapter / '_01-start.qmd'
            part.write_text('## Introduction {#intro}\n\n{{< include "/Test/extra.md" >}}\n')
            (chapter / 'extra.md').write_text('::: {.exercise-predict correct="A"}\n:::\n')
            index.write_text('~~~qmd\n{{< include "absent.qmd" >}}\n~~~\n\n{{< include "Test/_01-start.qmd" >}}\n')
            issues = []
            self.assertEqual(checker.source_sections(index, root, issues), [(part, 'intro', {'predict': 1})])
            self.assertEqual(issues, [])
            index.write_text('{{< include "/Test/_01-start.qmd" >}}\n')
            checker.source_sections(index, root, issues)
            self.assertTrue(any('index-relative' in item for item in issues))

    def test_overview_image_cannot_satisfy_scene_and_late_item_is_visible(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            html = root / 'page.html'
            html.write_text('''<main><section class="level2" id="intro"><h2>Introduction</h2>
              <section class="level3"><h3>Motivating example</h3><p>One sentence.</p></section>
              <section class="level3"><h3>Chapter overview</h3><figure><img alt="Graph"><figcaption>Data</figcaption></figure>
              <a href="#absent">Missing anchor</a></section></section></main>''')
            issues = []
            args = SimpleNamespace(stage='exercises', budgets={'intro': (0, None)}, exercise_budgets={}, omit_scene=False)
            checker.check_render(html, [(root / '_01-start.qmd', 'intro', {'mcq': 1})], args, issues)
            for expected in ('Missing internal target', 'differ from rendered', 'missing scene image', 'expected 1–2 exercises'):
                with self.subTest(expected=expected):
                    self.assertTrue(any(expected in message for message in issues), issues)


if __name__ == '__main__':
    unittest.main()
