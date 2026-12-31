#!/usr/bin/env python3
"""Serve the Quarto site and rebuild chapters when their included sections change."""

import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import ProxyHandler, build_opener


REPO = Path(__file__).resolve().parents[4]
HOST = '127.0.0.1'
PORT = 4200


def section_versions():
    """Group Quarto partials and included HTML controls by their chapter index."""
    versions = {}
    for chapter in REPO.glob('modules/*/*.qmd'):
        directory = chapter.with_suffix('')
        if chapter.name.startswith('_') or not directory.is_dir():
            continue
        parts = {}
        for part in directory.glob('_*'):
            if part.suffix in {'.qmd', '.html'} and part.is_file():
                parts[part] = part.stat().st_mtime_ns
        versions[chapter] = parts
    return versions


def main():
    env = os.environ.copy()
    env.setdefault('QUARTO_PYTHON', sys.executable)
    args = ['quarto', 'preview', '.', '--host', HOST, '--port', str(PORT),
            '--no-browser', '--no-navigate', '--timeout', '0']
    local = build_opener(ProxyHandler({}))
    previous = section_versions()
    server = subprocess.Popen(args, cwd=REPO, env=env)
    try:
        while server.poll() is None:
            time.sleep(1)
            current = section_versions()
            for chapter, parts in current.items():
                if previous.get(chapter) == parts:
                    continue
                print(f'Rebuilding {chapter.name} after a section change', flush=True)
                # Mark the index so the preview server sees the included-file change.
                # A page request uses its render queue even when no browser is open.
                try:
                    os.utime(chapter, None)
                    page = quote(chapter.relative_to(REPO).with_suffix('.html').as_posix())
                    with local.open(f'http://{HOST}:{PORT}/{page}', timeout=90) as response:
                        response.read(1)
                except (FileNotFoundError, URLError, TimeoutError) as error:
                    print(f'Preview rebuild for {chapter.name}: {error}', file=sys.stderr, flush=True)
            previous = current
    except KeyboardInterrupt:
        pass
    finally:
        if server.poll() is None:
            server.terminate()
        server.wait()
    return server.returncode


if __name__ == '__main__':
    raise SystemExit(main())
