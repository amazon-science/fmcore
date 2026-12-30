"""Snapshot instruction pastes from Codex user attachment records."""

from pathlib import Path
import re
from urllib.parse import unquote, urlsplit


FILE_BLOCKS = {'input_file', 'file', 'File', 'file_reference'}
FILE_SECTIONS = {'# Files pasted by the user:', '# Files mentioned by the user:',
                 '# Files attached by the user:'}
FILE_LINE = re.compile(r'^## (?:".*"|.+?): (/.+|~/.+|file://.+)$')


def file_reference(block):
    for key in ('path', 'file_path', 'file_url', 'filename', 'file_id'):
        value = block.get(key)
        if isinstance(value, str) and value and not value.lower().startswith('data:'):
            return value
    return 'attached file; embedded bytes omitted'


def listed_files(text):
    lines = iter(text.lstrip().splitlines())
    if next(lines, '') not in FILE_SECTIONS:
        return
    for line in lines:
        if not line.strip() or line in FILE_SECTIONS:
            continue
        match = FILE_LINE.fullmatch(line)
        if not match:
            break  # End of Codex's file list; the user's request is ordinary prose.
        yield match[1]


def archived_files(text):
    yield from listed_files(text)
    # Older archives flattened terminal native file blocks into these pointer lines.
    suffix = []
    for line in reversed(text.rstrip().splitlines()):
        if not line.startswith('[File reference: ') or not line.endswith(']'):
            break
        suffix.append(line[len('[File reference: '):-1])
    yield from reversed(suffix)


def local_reference(reference):
    if reference.startswith('file://'):
        uri = urlsplit(reference)
        if uri.netloc not in ('', 'localhost'):
            return None
        reference = unquote(uri.path)
    elif '://' in reference:
        return None
    return Path(reference).expanduser() if reference.startswith('~/') else Path(reference)


def read_paste(path, attachment_root):
    try:
        if not path.is_absolute() or '..' in path.parts:
            raise ValueError('no absolute Codex attachment path')
        relative = path.relative_to(attachment_root)
        current = attachment_root
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                raise ValueError('linked attachment path')
        if not current.is_file():
            raise ValueError('missing or not a regular file')
        return current.read_bytes().decode('utf-8'), None
    except (OSError, ValueError) as exc:
        return None, f'Pasted instruction unavailable: {path} ({exc}).'


def include_pastes(text, references, attachment_root, cache):
    parts, warnings, seen = [text], [], set()
    for reference in references:
        path = local_reference(reference)
        if path is None or path.suffix.lower() != '.txt' or path in seen:
            continue
        seen.add(path)
        if path not in cache:
            cache[path] = read_paste(path, attachment_root)
        body, warning = cache[path]
        if warning:
            warnings.append(warning)
            parts.append(f'[{warning}]')
        else:
            parts.append(f'[Pasted instruction: {path}]\n{body}')
    return '\n\n'.join(parts), warnings
