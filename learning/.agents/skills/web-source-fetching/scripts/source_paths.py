"""Resolve shared source and browser-profile paths from this skill."""

from pathlib import Path, PurePosixPath
import re
from urllib.parse import unquote, urlparse


REPO_ROOT = Path(__file__).resolve().parents[4]
SOURCES_DIR = REPO_ROOT / '.cache' / 'sources'
PROFILES_DIR = REPO_ROOT / '.cache' / 'web-source-fetching' / 'browser-profiles'


def url_to_source_path(url: str) -> Path:
    parsed = urlparse(url)
    hostname = (parsed.hostname or '').removeprefix('www.')
    if parsed.scheme not in {'http', 'https'} or not hostname:
        raise ValueError('A source URL must be an absolute HTTP or HTTPS URL.')
    path = unquote(parsed.path).strip('/')
    parts = PurePosixPath(path).parts
    if '..' in parts or '\\' in path:
        raise ValueError('A source URL cannot traverse outside its cache folder.')
    path = re.sub(r'\.html?$', '', path)
    return SOURCES_DIR / hostname / path
