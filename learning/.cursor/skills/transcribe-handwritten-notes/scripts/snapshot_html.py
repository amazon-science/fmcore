#!/usr/bin/env python
"""Screenshot a rendered Quarto HTML page (full page, plus one crop per visual) for visual QA.

Usage: <ai-learning-gems python> snapshot_html.py page.html -o shots/
Serves the page's folder on a free localhost port (so bokeh JS and relative figures load),
waits for bokeh plots and MathJax to finish, then writes full.png and visual-NN.png crops of
every .nv-table, .nv-diagram image and bokeh plot.
"""
import argparse
import functools
import http.server
import socket
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright


def serve(folder: Path) -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a, **k):
            pass

    handler = functools.partial(Quiet, directory=str(folder))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return port


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("html", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("shots"))
    ap.add_argument("--width", type=int, default=1100)
    args = ap.parse_args()
    page_path = args.html.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    port = serve(page_path.parent)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": args.width, "height": 900}, device_scale_factor=2)
        page.goto(f"http://127.0.0.1:{port}/{page_path.name}", wait_until="networkidle")
        # bokeh draws into a shadow DOM (.bk-Figure host elements); wait until every figure has a size
        page.wait_for_function("""() => [...document.querySelectorAll('.bk-Figure')]
            .every(e => e.getBoundingClientRect().height > 50)""", timeout=20000)
        page.wait_for_timeout(1500)  # MathJax typesetting
        page.screenshot(path=str(args.out / "full.png"), full_page=True)
        # crop each visual WITH its caption / legend / notes: the nearest small-table wrapper or
        # Quarto float around it (falls back to the element itself)
        sel = "table.nv-table, img.nv-diagram, .nv-diagram img, .bk-Figure"
        # tag each visual's container once (in document order), then screenshot the tagged boxes
        count = page.evaluate("""(sel) => {
            let n = 0;
            for (const e of document.querySelectorAll(sel)) {
                const box = e.closest('.nv-small') || e.closest('.quarto-float') || e;
                if (!box.dataset.nvShot) box.dataset.nvShot = String(++n);
            }
            return n;
        }""", sel)
        for n in range(1, count + 1):
            box = page.query_selector(f'[data-nv-shot="{n}"]')
            box.scroll_into_view_if_needed()
            page.wait_for_timeout(150)
            box.screenshot(path=str(args.out / f"visual-{n:02d}.png"))
        browser.close()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
