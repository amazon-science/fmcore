#!/usr/bin/env python3
"""Serve the Quarto site and rebuild chapters when their included sections change."""

import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4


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
    token = str(uuid4())
    env = dict(os.environ, QUARTO_RENDER_TOKEN=token)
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
                # Use Quarto's preview render queue so it can refresh an open browser.
                url = f'http://{HOST}:{PORT}/{token}?' + urlencode({'path': str(chapter), 'format': 'html'})
                try:
                    with local.open(url, timeout=10) as response:
                        if response.read(32) == b'rendered':
                            continue
                except (HTTPError, URLError, TimeoutError):
                    pass
                # The preview control channel needs an active client. Build even if
                # the reader has closed the tab or the server is still starting.
                subprocess.run(['quarto', 'render', str(chapter.relative_to(REPO))], cwd=REPO, env=env, check=False)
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
