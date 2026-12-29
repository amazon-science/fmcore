#!/usr/bin/env python3
"""
Fast download of ALL pages from probabilitycourse.com.

Handles MathJax properly by removing rendered math elements via JS injection,
keeping only the LaTeX source within <script type="math/tex"> tags.

Phase 1: Follow 'next' links to build complete sitemap
Phase 2: Download each page as markdown + images  

Usage:
    conda activate ai-learning-gems && python .agents/skills/web-source-fetching/scripts/download_probabilitycourse.py [--download-only] [--skip-discovery]
"""
import re
import os
import sys
import json
import asyncio
import hashlib
import mimetypes
import html as html_module
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin, urlparse, unquote

import requests
from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig

from source_paths import SOURCES_DIR

BASE_URL = "https://www.probabilitycourse.com"
START_URL = f"{BASE_URL}/preface.php"
OUTPUT_DIR = SOURCES_DIR / "probabilitycourse.com"
SITEMAP_PATH = OUTPUT_DIR / "sitemap.json"

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".bmp", ".tiff"}

# JavaScript to inject before extraction: removes MathJax rendered output
# and converts <script type="math/tex"> to visible $...$ delimiters.
# Also removes navigation chrome.
MATHJAX_CLEANUP_JS = """
(async () => {
    // Remove all MathJax rendered spans (the visual duplicates)
    document.querySelectorAll('.MathJax, .MathJax_Preview, .MathJax_Display, .MathJax_SVG, .MathJax_CHTML, .mjx-chtml, .MJXc-display').forEach(el => el.remove());
    
    // Convert <script type="math/tex"> to $...$ 
    document.querySelectorAll('script[type="math/tex"]').forEach(el => {
        const span = document.createElement('span');
        span.textContent = '$' + el.textContent.trim() + '$';
        el.parentNode.replaceChild(span, el);
    });
    
    // Convert <script type="math/tex; mode=display"> to $$...$$
    document.querySelectorAll('script[type="math/tex; mode=display"]').forEach(el => {
        const div = document.createElement('div');
        div.textContent = '$$' + el.textContent.trim() + '$$';
        el.parentNode.replaceChild(div, el);
    });
    
    // Also handle \\begin{align} blocks inside script tags
    document.querySelectorAll('script[type*="math"]').forEach(el => {
        const content = el.textContent.trim();
        const div = document.createElement('div');
        if (content.includes('\\\\begin{align}') || content.includes('\\\\begin{equation}')) {
            div.textContent = '$$' + content + '$$';
        } else {
            div.textContent = '$' + content + '$';
        }
        el.parentNode.replaceChild(div, el);
    });

    // Remove site navigation chrome
    document.querySelectorAll('nav, .navbar, .nav-sidebar, footer, .footer, .search-box, #search-box, .login-form').forEach(el => el.remove());
    
    // Remove the left sidebar table of contents
    document.querySelectorAll('.col-sm-3, .col-md-3').forEach(el => el.remove());
    
    return 'cleanup done';
})();
"""


def normalize_next_url(raw_href: str, current_page_url: str) -> Optional[str]:
    raw_href = html_module.unescape(raw_href)
    resolved = urljoin(current_page_url, raw_href)
    parsed = urlparse(resolved)
    if "probabilitycourse.com" not in (parsed.hostname or ""):
        return None
    path = parsed.path
    path = re.sub(r'/(chapter\d+)/\1/', r'/\1/', path)
    path = re.sub(r'/chapter\d+/(chapter\d+/)', r'/\1', path)
    if not path.endswith(".php"):
        return None
    return f"{BASE_URL}{path}"


def url_to_filepath(url: str) -> Path:
    parsed = urlparse(url)
    path = unquote(parsed.path).strip("/")
    if path.endswith(".php"):
        path = path[:-4]
    path = re.sub(r"['\"\s]", "_", path)
    return OUTPUT_DIR / path / "content.md"


def guess_extension(url: str, content_type: Optional[str] = None) -> str:
    clean_url = url.split("?")[0].split("#")[0]
    _, ext = os.path.splitext(unquote(urlparse(clean_url).path))
    if ext.lower() in IMAGE_EXTENSIONS:
        return ext.lower()
    if content_type:
        guessed = mimetypes.guess_extension(content_type.split(";")[0].strip())
        if guessed:
            return guessed
    return ".png"


def download_images(markdown: str, images_dir: Path) -> str:
    images_dir.mkdir(parents=True, exist_ok=True)
    img_pattern = re.compile(r'(!\[[^\]]*\])\(([^)]+)\)')
    all_matches = img_pattern.findall(markdown)
    if not all_matches:
        return markdown

    url_to_local: dict[str, str] = {}
    seen: set[str] = set()

    for i, (_alt, img_url) in enumerate(all_matches):
        img_url = img_url.strip()
        if img_url in url_to_local or img_url.startswith("data:") or not img_url.startswith("http"):
            continue
        try:
            resp = requests.get(img_url, headers={"User-Agent": USER_AGENT}, timeout=10)
            resp.raise_for_status()
            ext = guess_extension(img_url, resp.headers.get("Content-Type", ""))
            url_path = unquote(urlparse(img_url).path)
            basename = os.path.basename(url_path)
            name, _ = os.path.splitext(basename)
            name = re.sub(r'[^\w\-.]', '_', name)
            if not name or name == '_' or len(name) > 80:
                name = f"img_{i+1:03d}"
            filename = f"{name}{ext}"
            if filename in seen:
                h = hashlib.sha1(img_url.encode()).hexdigest()[:6]
                filename = f"{name}_{h}{ext}"
            seen.add(filename)
            (images_dir / filename).write_bytes(resp.content)
            url_to_local[img_url] = f"images/{filename}"
        except Exception:
            pass

    def replace_img(m):
        alt = m.group(1)
        u = m.group(2).strip()
        local = url_to_local.get(u)
        return f"{alt}({local})" if local else m.group(0)

    return img_pattern.sub(replace_img, markdown)


def clean_markdown(md: str) -> str:
    """Post-process markdown to clean up navigation artifacts and fix formatting."""
    lines = md.split('\n')
    clean_lines = []
    skip_until_content = True
    
    for line in lines:
        # Skip header/nav junk until we hit actual content
        if skip_until_content:
            # Match section headings like ## 1.2.3, ## Preface, ## Introduction, etc.
            if re.match(r'^##\s+', line):
                skip_until_content = False
                clean_lines.append(line)
            continue
        
        # Skip footer/nav content
        if 'amazon.com' in line.lower() and 'pishro-nik' in line.lower():
            break
        if line.strip().startswith('← [previous]'):
            continue
        if line.strip().startswith('[next]'):
            continue
        if 'Practical uncertainty' in line:
            break
            
        clean_lines.append(line)
    
    result = '\n'.join(clean_lines)
    result = re.sub(r'\n{4,}', '\n\n\n', result)
    return result.strip()


# ── Phase 1: Discovery ──────────────────────────────────────────────

async def discover_all_pages() -> list[str]:
    """Follow 'next' links from preface to build complete sitemap."""
    browser_config = BrowserConfig(headless=True)
    fast_config = CrawlerRunConfig(
        wait_until="domcontentloaded",
        delay_before_return_html=0.5,
    )
    discovered: list[str] = []
    visited: set[str] = set()
    current = START_URL

    async with AsyncWebCrawler(config=browser_config) as crawler:
        while current and current not in visited:
            visited.add(current)
            discovered.append(current)

            result = await crawler.arun(url=current, config=fast_config)
            if not result.success:
                print(f"  FAIL: {current}")
                break

            raw_html = result.html or ""
            next_url = None
            for pat in [
                r'href=["\']([^"\']+)["\'][^>]*>\s*next\b',
                r'href=["\']([^"\']+)["\'][^>]*>[^<]*next[^<]*(?:→|&#8594;)',
            ]:
                m = re.search(pat, raw_html, re.IGNORECASE)
                if m:
                    cand = normalize_next_url(m.group(1), current)
                    if cand and cand not in visited:
                        next_url = cand
                        break

            ch = re.search(r'/chapter(\d+)/', current)
            ci = f"Ch{ch.group(1):>2}" if ch else "    "
            short = current.split("probabilitycourse.com")[-1]
            print(f"  [{len(discovered):3d}] [{ci}] {short}")
            current = next_url

    return discovered


# ── Phase 2: Downloading ────────────────────────────────────────────

async def download_page(crawler: AsyncWebCrawler, url: str, idx: int, total: int) -> bool:
    filepath = url_to_filepath(url)
    if filepath.exists() and filepath.stat().st_size > 200:
        short = str(filepath.relative_to(OUTPUT_DIR))
        print(f"  [{idx:3d}/{total}] SKIP  {short}")
        return True

    config = CrawlerRunConfig(
        wait_until="domcontentloaded",
        delay_before_return_html=2.0,
        scan_full_page=True,
        js_code=MATHJAX_CLEANUP_JS,
    )
    result = await crawler.arun(url=url, config=config)
    if not result.success:
        print(f"  [{idx:3d}/{total}] FAIL  {url}")
        return False

    markdown = str(result.markdown) if result.markdown else ""

    title = "Untitled"
    if result.metadata:
        for key in ("og:title", "title", "twitter:title"):
            if result.metadata.get(key):
                title = result.metadata[key]
                break
    if title == "Untitled":
        hm = re.search(r'^##?\s+(.+)$', markdown, re.MULTILINE)
        if hm:
            title = hm.group(1).strip()

    # Clean up the markdown
    markdown = clean_markdown(markdown)

    filepath.parent.mkdir(parents=True, exist_ok=True)
    images_dir = filepath.parent / "images"
    markdown = download_images(markdown, images_dir)

    final = f"# {title}\n\n"
    final += f"> Source: [{url}]({url})\n\n"
    final += "---\n\n"
    final += markdown
    final = re.sub(r'\n{4,}', '\n\n\n', final).strip() + "\n"

    filepath.write_text(final, encoding="utf-8")
    size = len(final)
    img_count = len(list(images_dir.iterdir())) if images_dir.exists() else 0
    short = str(filepath.relative_to(OUTPUT_DIR))
    print(f"  [{idx:3d}/{total}] OK {size:>6,}c {img_count:>2}i  {short}")
    return True


async def download_all(urls: list[str]):
    browser_config = BrowserConfig(headless=True)
    total = len(urls)
    failed: list[str] = []

    async with AsyncWebCrawler(config=browser_config) as crawler:
        for i, url in enumerate(urls, 1):
            ok = await download_page(crawler, url, i, total)
            if not ok:
                failed.append(url)

    if failed:
        print(f"\n  Retrying {len(failed)} failed pages...")
        async with AsyncWebCrawler(config=browser_config) as crawler:
            for i, url in enumerate(failed, 1):
                await download_page(crawler, url, i, len(failed))


async def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    skip_discovery = "--skip-discovery" in sys.argv
    download_only = "--download-only" in sys.argv

    if (download_only or skip_discovery) and SITEMAP_PATH.exists():
        with open(SITEMAP_PATH) as f:
            urls = json.load(f)
        print(f"Loaded {len(urls)} URLs from sitemap")
    else:
        print("=" * 60)
        print("Phase 1: Discovering all pages (following 'next' links)")
        print("=" * 60)
        urls = await discover_all_pages()
        with open(SITEMAP_PATH, "w") as f:
            json.dump(urls, f, indent=2)
        print(f"\nDiscovered {len(urls)} total pages → {SITEMAP_PATH}")

    print()
    print("=" * 60)
    print(f"Phase 2: Downloading {len(urls)} pages as markdown + images")
    print("=" * 60)
    await download_all(urls)

    total_files = list(OUTPUT_DIR.rglob("content.md"))
    total_images = list(OUTPUT_DIR.rglob("images/*"))
    print(f"\n{'=' * 60}")
    print(f"COMPLETE: {len(total_files)} pages, {len(total_images)} images")
    print(f"Output: {OUTPUT_DIR}/")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    asyncio.run(main())
