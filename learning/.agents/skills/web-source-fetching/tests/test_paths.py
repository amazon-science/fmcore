"""Check the cache and profile paths that moved with the extraction helpers."""

import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[4]
SOURCE = Path(__file__).resolve().parents[1] / 'scripts/source_paths.py'
SPEC = importlib.util.spec_from_file_location('source_paths_test', SOURCE)
paths = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(paths)


class SourcePathTests(unittest.TestCase):
    def test_cache_root_follows_the_skill(self):
        self.assertEqual(paths.SOURCES_DIR, ROOT / '.cache/sources')
        self.assertEqual(paths.PROFILES_DIR, ROOT / '.cache/web-source-fetching/browser-profiles')

    def test_url_path_matches_existing_source_conventions(self):
        self.assertEqual(paths.url_to_source_path('https://www.example.com/a/post.html?x=1'),
                         ROOT / '.cache/sources/example.com/a/post')

    def test_url_cannot_escape_the_cache(self):
        for url in ['https://example.com/%2e%2e/private', 'https://example.com/a/%5c..', 'relative/page']:
            with self.assertRaises(ValueError):
                paths.url_to_source_path(url)


if __name__ == '__main__':
    unittest.main()
