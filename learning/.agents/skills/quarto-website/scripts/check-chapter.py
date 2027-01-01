"""Check a chapter index and its rendered learner-facing page."""
import argparse
import hashlib
import json
import mimetypes
from collections import Counter
from pathlib import Path
import re
import sys
from urllib.parse import quote, unquote, urlsplit

from bs4 import BeautifulSoup


INCLUDE = re.compile(r'''\s*\{\{<\s*include\s+(["'])(.+?)\1\s*>\}\}\s*''')
SECTION = re.compile(r'^##[ \t]+(.+)$')
IDENTIFIER = re.compile(r'\{[^{}]*#([\w:.-]+)[^{}]*\}\s*$')
CARD_CLASSES = {"exercise-mcq", "exercise-predict", "exercise-fillin", "exercise-order"}
EXERCISE = re.compile(r'^\s*:{3,}\s*\{[^}]*?\.exercise-(mcq|predict|fillin|order)\b')
WORDS = re.compile(r"[\w]+(?:['’-][\w]+)*")
EXCLUSIONS = '.exercise,table,figure,.quarto-figure,figcaption,math,.math,mjx-container,code,pre,script,style,h1,h2,h3,h4,h5,h6'


def markdown_lines(path):
    """Skip YAML, HTML comments and fenced code containing quoted examples."""
    lines = path.read_text(encoding='utf-8').splitlines()
    frontmatter = bool(lines and lines[0].strip() == '---')
    fence = None
    comment = False
    for n, line in enumerate(lines, 1):
        if frontmatter:
            if n > 1 and line.strip() in ('---', '...'):
                frontmatter = False
            continue
        if fence:
            if re.fullmatch(r' {0,3}' + fence[0] + '{' + str(len(fence)) + r',}\s*', line):
                fence = None
            continue
        marker = re.match(r'^ {0,3}(`{3,}|~{3,})', line)
        if marker and not comment:
            fence = marker[1]
            continue
        if comment:
            if '-->' not in line:
                continue
            line = line.split('-->', 1)[1]
            comment = False
        line = re.sub(r'<!--.*?-->', '', line)
        if '<!--' in line:
            line = line.split('<!--', 1)[0]
            comment = True
        yield n, line


def source_sections(index, root, issues, inputs=None):
    sections = []

    def inspect(path, parents, owner=None):
        is_index = not parents
        if path in parents or not path.is_relative_to(root) or not path.is_file():
            issues.append(f'Unavailable, external or cyclic include: {path}')
            return
        if inputs is not None:
            inputs.add(path)
        if path.suffix.lower() not in {'.qmd', '.md', '.markdown'}:
            return
        lines = list(markdown_lines(path))
        if not is_index and owner is None:
            headings = [m[1] for _, line in lines if (m := SECTION.match(line))]
            label = IDENTIFIER.search(headings[0]) if len(headings) == 1 else None
            if not label:
                issues.append(f'{path.name}: expected one labeled level-2 heading')
                return
            owner = Counter()
            sections.append((path, label[1], owner))
        for n, line in lines:
            if owner is not None and (match := EXERCISE.match(line)):
                owner[match[1]] += 1
            active_line = re.sub(r'(`+).*?\1', '', line)
            if not re.search(r'\{\{<\s*include\b', active_line):
                continue
            match = INCLUDE.fullmatch(line)
            if not match:
                issues.append(f'{path.name}:{n}: quote the include path on a line of its own')
                continue
            name = match[2]
            absolute = name.startswith('/')
            if is_index and absolute:
                issues.append(f'{path.name}:{n}: use an index-relative top-level include')
            if not is_index and not absolute:
                issues.append(f'{path.name}:{n}: use a project-relative nested include')
            target = root / name.lstrip('/') if absolute else path.parent / name
            inspect(target.resolve(), (*parents, path), owner)

    inspect(index, ())
    if not sections:
        issues.append(f'{index.name}: no included chapter sections found')
    return sections


def prose_count(section):
    for element in section.select(EXCLUSIONS):
        element.decompose()
    for callout in section.select('.callout'):
        title = callout.select_one('.callout-title, .callout-header')
        if title and re.match(r'^(?:(?:note|tip|important|warning|caution)\s+)?(?:sources?|readings?)\b', title.get_text(' ', strip=True), re.I):
            callout.decompose()
    return len(WORDS.findall(section.get_text(' ', strip=True)))


def check_render(html, sections, args, issues, html_bytes=None):
    doc = BeautifulSoup(html.read_bytes() if html_bytes is None else html_bytes, 'html.parser')
    main = doc.select_one('main')
    if main is None:
        issues.append('Missing rendered main element')
        return
    rendered = main.select('section.level2')
    labels = [label for _, label, _ in sections]
    if [s.get('id') for s in rendered] != labels:
        issues.append('Rendered section labels or order differ from the chapter index')
    for label, count in Counter(e['id'] for e in main.select('[id]')).items():
        if count > 1:
            issues.append(f'Duplicate rendered label: {label}')
    for href in sorted({a['href'] for a in main.select('a[href^="#"]')} - {'#'}):
        if doc.find(id=unquote(href[1:])) is None:
            issues.append(f'Missing internal target: {href}')
    if main.select_one('merror, mjx-merror, .cell-output-error'):
        issues.append('Rendered page contains a math or code-cell error')
    for label in sorted((args.budgets.keys() | args.exercise_budgets.keys()) - set(labels)):
        issues.append(f'Budget override names an unknown section: {label}')
    ids = [e.get('data-exercise-id') for e in main.select('.exercise')]
    if None in ids or '' in ids or len(ids) != len(set(ids)):
        issues.append('A rendered exercise has a missing or repeated ID')
    total = Counter()
    for path, label, source_counts in sections:
        section = main.find('section', id=label)
        if section is None:
            continue
        counts = Counter()
        for card in section.select('.exercise'):
            kinds = [c[9:] for c in card.get('class', []) if c in CARD_CLASSES]
            if len(kinds) == 1:
                counts[kinds[0]] += 1
            else:
                issues.append(f'{label}: unrecognized rendered exercise type')
        total.update(counts)
        if source_counts != counts:
            issues.append(f'{label}: source exercises {dict(source_counts)} differ from rendered {dict(counts)}')
        intro = path.name.startswith('_01-')
        closing = path.name.startswith('_99-')
        appendix = path.name.startswith('_98-')
        if intro and not args.omit_scene:
            first = section.select_one('section.level3')
            header = first.find('h3') if first else None
            title = header.get_text(' ', strip=True) if header else ''
            if not re.fullmatch(r'(?:[\d.]+\s+)?Motivating example', title, re.I):
                issues.append(f'{label}: expected Motivating example as the first subsection')
            elif not any(fig.select_one('img[alt]') and fig.img.get('alt', '').strip()
                         and fig.find('figcaption') and fig.figcaption.get_text(strip=True)
                         for fig in first.select('figure')):
                issues.append(f'{label}: missing scene image with a caption and descriptive alt text in Motivating example')
        words = prose_count(section)
        minimum, maximum = args.budgets.get(label, (800, 1200) if intro else (0 if appendix else 1500, None))
        print(f'{label}: {words} prose words, {counts.total()} exercises {dict(counts)}')
        if words < minimum or (maximum is not None and words > maximum):
            issues.append(f'{label}: {words} prose words outside {minimum}–{maximum if maximum is not None else "unbounded"}')
        if args.stage == 'exercises' and (not appendix or label in args.exercise_budgets):
            low, high = (1, 2) if intro else (0, 0) if closing else (3, 4)
            low, high = args.exercise_budgets.get(label, (low, high))
            if counts.total() < low or (high is not None and counts.total() > high):
                issues.append(f'{label}: expected {low}–{high} exercises, found {counts.total()}')
    print(f'Chapter exercise inventory: {dict(total)} (total {total.total()})')


# A wide table may scroll inside its wrapper. Flag content that escapes the page.
LAYOUT = """() => {
  const root = document.documentElement;
  const width = root.clientWidth;
  const article = document.querySelector('main');
  const overflowing = [...article.querySelectorAll('table, figure, img, .exercise, select, pre, math')].filter(el => {
    const r = el.getBoundingClientRect();
    if (r.width === 0 || (r.left >= -1 && r.right <= width + 1)) return false;
    for (let p = el.parentElement; p && p !== root; p = p.parentElement) {
      const box = p.getBoundingClientRect();
      if (['auto', 'scroll'].includes(getComputedStyle(p).overflowX) && box.left >= -1 && box.right <= width + 1) return false;
    }
    return true;
  });
  return {width, page: root.scrollWidth, items: overflowing.map(el => {
    const section = el.closest('section[id]')?.id || 'chapter';
    return `${section} ${el.tagName.toLowerCase()} ${el.id || el.textContent.trim().slice(0, 65)}`;
  }), broken: [...article.querySelectorAll('figure img')].filter(el => !el.complete || !el.naturalWidth).map(el => el.getAttribute('src'))};
}"""


RENDER_ORIGIN = 'https://chapter.invalid'


class RenderedBundle:
    """Serve only local output files through a Playwright route and hash the bytes served."""

    def __init__(self, html, root, html_bytes):
        self.root = root.resolve()
        self.html = html.resolve()
        self.html_bytes = html.read_bytes() if html_bytes is None else html_bytes
        self.url = RENDER_ORIGIN + '/' + quote(self.html.relative_to(self.root).as_posix())
        self.digests = {}
        self.external_origins = set()
        self.failures = set()

    def serve(self, route):
        url = urlsplit(route.request.url)
        if url.scheme != 'https' or url.netloc != 'chapter.invalid':
            if url.scheme == 'file':
                self.failures.add(f'Nonportable file URL in rendered page: {url.path!r}')
            else:
                self.external_origins.add(url.hostname or url.scheme)
            route.abort()
            return
        name = unquote(url.path).lstrip('/')
        try:
            target = (self.root / name).resolve(strict=True)
            if not target.is_relative_to(self.root) or not target.is_file():
                raise ValueError('outside render root or not a file')
            data = self.html_bytes if target == self.html else target.read_bytes()
        except (OSError, ValueError, RuntimeError) as error:
            self.failures.add(f'Unavailable local render resource {name!r}: {error}')
            route.abort()
            return
        if target != self.html:
            digest = hashlib.sha256(data).digest()
            if self.digests.setdefault(name, digest) != digest:
                self.failures.add(f'Asset changed during browser inspection: {name!r}')
        mime = mimetypes.guess_type(name)[0] or 'application/octet-stream'
        route.fulfill(body=data, content_type=mime)

    def check_console(self, message):
        # Chromium can reject file URLs before they reach the request route.
        if message.type == 'error' and message.text.startswith('Not allowed to load local resource:'):
            self.failures.add(message.text)


def report_assets(digests):
    """Hash path/content pairs in stable order, independent of where the bundle lives."""
    combined = hashlib.sha256()
    for name, digest in sorted(digests.items()):
        combined.update(name.encode('utf-8') + b'\0' + digest)
        print(f'Asset SHA-256: {digest.hex()}  {json.dumps(name, ensure_ascii=False)}')
    print('Rendered local assets SHA-256:', combined.hexdigest(), f'({len(digests)} files)')


def check_layout(html, channel, issues, render_root=None, html_bytes=None):
    from playwright.sync_api import sync_playwright

    bundle = RenderedBundle(html, render_root or html.parent, html_bytes)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=channel)
        try:
            page = browser.new_page(service_workers='block', offline=True)
            page.route('**/*', bundle.serve)
            page.on('console', bundle.check_console)
            for width in (1280, 390):
                page.set_viewport_size({'width': width, 'height': 900})
                page.goto(bundle.url, wait_until='load')
                page.evaluate('''async () => {
                    for (const image of document.querySelectorAll('main figure img')) image.loading = 'eager';
                    await document.fonts.ready;
                    await Promise.all([...document.querySelectorAll('main figure img')].map(i => i.decode().catch(() => {})));
                }''')
                if not page.locator('main').count():
                    issues.append('Missing main element in browser')
                    break
                result = page.evaluate(LAYOUT)
                print(f'Layout at {width}px: document {result["page"]}px, viewport {result["width"]}px')
                if result['page'] > result['width'] + 1:
                    issues.append(f'{width}px: page scrolls horizontally by {result["page"] - result["width"]}px')
                issues.extend(f'{width}px: extends outside viewport: {item}' for item in result['items'])
                issues.extend(f'{width}px: unavailable figure: {src}' for src in result['broken'])
        finally:
            browser.close()
    issues.extend(sorted(bundle.failures))
    report_assets(bundle.digests)
    if bundle.external_origins:
        print('External resources excluded from offline inspection:', ', '.join(sorted(bundle.external_origins)))


def budget(value):
    match = re.fullmatch(r'([\w:.-]+)=(\d+):(\d*)', value)
    if not match:
        raise argparse.ArgumentTypeError('use SECTION-ID=MIN:MAX (omit MAX for no upper bound)')
    minimum = int(match[2])
    maximum = int(match[3]) if match[3] else None
    if maximum is not None and minimum > maximum:
        raise argparse.ArgumentTypeError('minimum exceeds maximum')
    return match[1], (minimum, maximum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index', type=Path, help='chapter index in a Quarto project')
    parser.add_argument('--stage', choices=('write', 'edit', 'exercises'), required=True)
    parser.add_argument('--html', type=Path, help='actual rendered chapter if outside the default _book location')
    parser.add_argument('--render-root', type=Path, help='site output root for the saved HTML and its assets (default: enclosing _book, otherwise the HTML directory)')
    parser.add_argument('--structure-only', action='store_true', help='inspect source includes and section labels before rendering')
    parser.add_argument('--budget', type=budget, action='append', default=[], metavar='ID=MIN:MAX', help='explicit prose budget override')
    parser.add_argument('--exercise-budget', type=budget, action='append', default=[], metavar='ID=MIN:MAX', help='explicit exercise count override')
    parser.add_argument('--omit-scene', action='store_true', help='user explicitly waived the opening scene illustration')
    parser.add_argument('--channel', help='installed Chromium channel, e.g. chrome (default: Playwright Chromium)')
    args = parser.parse_args()
    index = args.index.resolve()
    root = next((p for p in index.parents if (p / '_quarto.yml').is_file()), None)
    if not root or not index.is_file():
        parser.error('provide an existing chapter index in a project with _quarto.yml')
    args.budgets = dict(args.budget)
    args.exercise_budgets = dict(args.exercise_budget)
    issues = []
    inputs = set()
    sections = source_sections(index, root, issues, inputs)
    source_digest = hashlib.sha256()
    for path in sorted(inputs):
        source_digest.update(path.relative_to(root).as_posix().encode() + b'\0')
        with path.open('rb') as stream:
            source_digest.update(hashlib.file_digest(stream, 'sha256').digest())
    print('Chapter sources SHA-256:', source_digest.hexdigest())
    labels = [label for _, label, _ in sections]
    if len(set(labels)) != len(labels):
        issues.append('Section labels must be unique in include order')
    if not args.structure_only:
        html = args.html.resolve() if args.html else root / '_book' / index.relative_to(root).with_suffix('.html')
        if html.is_file():
            render_root = args.render_root.resolve() if args.render_root else next(
                (parent for parent in html.parents if parent.name == '_book'), html.parent)
            if not html.resolve().is_relative_to(render_root) or not render_root.is_dir():
                parser.error('--render-root must be a directory containing the rendered chapter')
            html_bytes = html.read_bytes()
            print('Rendered HTML SHA-256:', hashlib.sha256(html_bytes).hexdigest())
            check_render(html, sections, args, issues, html_bytes)
            try:
                from playwright.sync_api import Error as BrowserError
            except ImportError as error:
                issues.append(f'Layout and rendered local assets unverified: {error}')
            else:
                try:
                    check_layout(html, args.channel, issues, render_root, html_bytes)
                except BrowserError as error:
                    issues.append(f'Layout and rendered local assets unverified: {error}')
        else:
            issues.append(f'Missing render: {html}')
    for issue in issues:
        print(issue, file=sys.stderr)
    return int(bool(issues))


if __name__ == '__main__':
    sys.exit(main())
