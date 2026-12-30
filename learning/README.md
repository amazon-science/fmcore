# AI Learning Gems

Textbook-style chapters on technical/mathematical topics, generated using LLM agents and rendered with Quarto.

Agents maintain repository structure and migration details in
[ARCHITECTURE.md](ARCHITECTURE.md).

## How It Works

Reusable procedures live under `.agents/skills/`. The required harnesses are Codex, Claude Code, Cursor/Grok Build, and Antigravity. Chapter procedures, reusable guidance, and helper scripts are maintained as shared skills.

Use Fletcher for new textbook diagrams.

## Writing a textbook chapter

Choose a stage by its skill name in the [project skills directory](.agents/skills/). In Codex, enter `$` followed by the installed name. In Claude Code, use `/` followed by the name. The chapter refactor renames the stages as shown below. Use the shorter names once those directories appear in your checkout.

| Stage | Skill in `c474c33` | Refactored name | What you provide and receive |
|---|---|---|---|
| Research | `research-textbook-chapter` | `chapter-research` | Give the learning question, what the reader already knows, and the desired depth. Research produces `<Topic>/<Chapter>/TEXTBOOK-PLAN.md` with the teaching order, readings, and figures. |
| Write | `write-textbook-chapter` | `chapter-write` | Give the plan path. The writer checks the original sources and creates `<Topic>/<Chapter>.qmd`, the index that includes the numbered section files. |
| Edit | `edit-textbook-chapter` | `chapter-edit` | Give the chapter index path. The editor checks the included sections for clarity, terminology, notation, and semantic coloring. |
| Exercises | `exercises-for-textbook-chapter` | `chapter-exercises` | Give the edited index path. This stage adds interactive questions and feedback to the sections. |
| Update | `update-textbook-chapter` | `chapter-update` | Use this later with an existing index and new sources. It revises the plan and the sections affected by the new evidence. |

In the refactored workflow, explicitly select each stage you want to run. `chapter-research` uses `deep-factual-search` to gather and verify evidence. `chapter-write` can return to the same research workers when a passage leaves a question open. You can also use `deep-factual-search` directly for a factual answer in chat.

## Project Structure

```
AI-Learning-Gems/
├── AGENTS.md
├── ARCHITECTURE.md
├── .agents/skills/              # Skill-owned procedures, scripts, prompts, and assets
├── .claude/skills/              # Relative links to the shared skills
├── .cache/sources/              # Downloaded sources, ignored by Git
├── .cache/chat-exports/          # Local exports, ignored by Git
├── .deep-factual-search/        # Research runs, ignored by Git
├── _quarto.yml
├── _extensions/
└── <Topic>/                     # Quarto textbook sources
```

---

## Setup

### Prerequisites (System Tools — one-time global install)

These tools cannot be installed via `pip` and must be installed system-wide (macOS via Homebrew, or Linux via `conda-forge` / official releases):

```bash
# macOS (Homebrew)
brew install --cask quarto    # Document rendering (.qmd → HTML/PDF)
brew install d2               # Diagram generation
brew install pandoc           # Document conversion
brew install imagemagick      # PDF figure → PNG conversion
brew install ghostscript      # Required by ImageMagick for PDF rasterization
brew install typst            # Required by fletcher-diagram, openai-architecture-diagram, transcribe
brew install poppler          # pdfinfo + pdftotext (diagram QA & overlap detection)

# Pin versions to prevent brew auto-upgrading them
brew pin d2 pandoc imagemagick ghostscript typst poppler
```

> **Linux (no Homebrew):** Install `imagemagick`, `ghostscript`, `typst`, and `poppler` via `conda install -n ai-learning-gems -c conda-forge imagemagick ghostscript typst=0.15.1 poppler`, and install `quarto`, `d2`, and `pandoc` from their official release archives into `~/.local/bin/`.

Verify versions (must match at least the same minor version):
```bash
quarto --version    # 1.7.x+ (tested with 1.7.31 / 1.11.10)
d2 --version        # 0.7.x+ (tested with 0.7.1 / 0.12.1)
pandoc --version    # 3.8.x+ (tested with 3.8.3 / 3.15)
magick --version    # 7.1.x+ (tested with 7.1.2)
gs --version        # 10.x   (tested with 10.06 / 10.08)
typst --version     # 0.15.x (Fletcher 0.6.0 requires Typst >= 0.15.0)
pdfinfo -v          # poppler (provides pdfinfo + pdftotext)
```

For Typst/Fletcher skills (`fletcher-diagram`, `openai-architecture-diagram`, `transcribe`), pin the package cache inside the conda env so compiles work offline after the first download:

```bash
conda env config vars set -n ai-learning-gems \
  "TYPST_PACKAGE_CACHE_PATH=$HOME/.conda/envs/ai-learning-gems/share/typst/packages"
# (or $(conda info --base)/envs/ai-learning-gems/share/typst/packages if writable)
```

> **Note**: Homebrew does not support installing specific versions (`brew install d2@0.7.1` won't work).
> If `brew install` gives you a newer version than listed above, it will likely work.
> The `brew pin` commands prevent `brew upgrade` from bumping these during routine updates.

### Python Environment (conda + uv)

Create the project's conda environment and install all dependencies.
These commands are idempotent — safe to re-run.

```bash
# Create conda env (skips if already exists)
conda create -n ai-learning-gems python=3.13 --yes 2>/dev/null || true
conda activate ai-learning-gems

# Install uv for fast pip installs (skips if already installed)
pip install uv 2>/dev/null || true

# Install all Python dependencies
cd /path/to/AI-Learning-Gems
uv pip install -r requirements.txt

# Register as Jupyter kernel (used by Quarto for .qmd code execution)
python -m ipykernel install --user --name=ai-learning-gems --display-name="Python (ai-learning-gems)"
```

Verify:
```bash
conda activate ai-learning-gems
python --version                                    # 3.13.x
python -c "import numpy, pandas, matplotlib, scipy, crawl4ai, slowburn, litellm, pymupdf, playwright; print('OK')"
jupyter kernelspec list | grep ai-learning-gems     # Should show the kernel
quarto check jupyter                                # Should show ai-learning-gems in kernel list
```

### Environment Variables (`.env`)

Copy `.env.example` to `.env` (gitignored) and fill in only the keys for the features you use:

```bash
cp .env.example .env
```

- `MISTRAL_API_KEY`: `.agents/skills/transcribe/scripts/mistral_ocr.py`, `.agents/skills/transcribe/scripts/onenote_pdf_to_markdown.py`
- `OPENROUTER_API_KEY`: `.agents/skills/quarto-website/scripts/chat_server.py`
- `TRANSCRIBE_MODEL=mistral-ocr` selects native OCR with `MISTRAL_API_KEY`. Other model values use `TRANSCRIBE_BASE_URL` and `TRANSCRIBE_API_KEY`. Both modes use `TRANSCRIBE_VERIFICATION_MODEL` and `TRANSCRIBE_FIXING_MODEL` for worker selection. Verify with `transcribe_notes.py --check-config`; never read `.env` directly.

### Workspace Skills (`.agents/skills/`)

All skills use the single **`ai-learning-gems`** conda environment (no separate envs required):

| Skill | Extra Dependencies (beyond base setup above) |
|---|---|
| `transcribe` | `slowburn` (in `requirements.txt`), `playwright` (via `crawl4ai-setup`), `typst`, `poppler`, `imagemagick`, `TRANSCRIBE_*` in `.env` |
| `fletcher-diagram` | `typst` (`>= 0.15.0`) + `TYPST_PACKAGE_CACHE_PATH` |
| `openai-architecture-diagram` | `typst` (`>= 0.15.0`), `imagemagick` (`magick`), `poppler` (`pdfinfo`) |
| `revisit` | stdlib only; existing transcript readers belong to `chat-export` |
| `trace-citing-papers` | stdlib only; `OPENALEX_API_KEY` for paged OpenAlex retrieval |
| `handoff` | prompt-only (no scripts/deps) |
| `chat-export` | Optional Notion MCP mode: `uv pip install "mcp>=2.3" keyring`; HTML converters use the existing dependencies. Native Claude Code JSONL export uses the standard library. |
| `web-source-fetching` | `crawl4ai`, Playwright, `beautifulsoup4`, and `markdownify` from the base setup |
| `quarto-website` | Quarto and the project environment; optional chat backend uses FastAPI and Uvicorn |

### Crawl4AI Browser Setup (for authenticated web extraction)

After installing requirements, set up Playwright browsers for the web extraction tool:

```bash
conda activate ai-learning-gems
crawl4ai-setup    # Downloads Chromium (~90MB, one-time)
```

Then create browser profiles for login-gated sites (one-time per site):

```bash
cd /path/to/AI-Learning-Gems

# Substack
python .agents/skills/web-source-fetching/scripts/setup_browser_profile.py "https://substack.com/sign-in" substack
# → A Chromium window opens → log in → press Enter in terminal to save

# Medium
python .agents/skills/web-source-fetching/scripts/setup_browser_profile.py "https://medium.com/m/signin" medium
# → Same flow: log in → press Enter
```

Profiles are saved to `.cache/web-source-fetching/browser-profiles/` (gitignored — they contain session cookies).
Re-run if sessions expire or you get empty output.

### Quarto Extension (D2 Diagrams)

The `pandoc-ext/diagram` extension is already committed in `_extensions/`. To reinstall:

```bash
cd /path/to/AI-Learning-Gems
quarto add pandoc-ext/diagram
```

### VS Code / Cursor Extensions

Install:
- **Quarto** (`quarto.quarto`)
- **Python** (`ms-python.python`)

---

## Source Extraction Tools

The `web-source-fetching` skill owns the tools for downloading web sources as clean Markdown with local images. See `.agents/skills/web-source-fetching/SKILL.md` for the full decision tree.

### Authenticated / JS-Heavy Pages → Markdown + Images

Uses [Crawl4AI](https://crawl4ai.com/) with persistent browser profiles.

```bash
# Substack article (auto-derives output path from URL)
python .agents/skills/web-source-fetching/scripts/authenticated_extract.py "https://substack.com/home/post/p-189051354" --profile substack
# → .cache/sources/substack.com/home/post/p-189051354/content.md + images/

# Public blog that needs JS rendering (no profile needed)
python .agents/skills/web-source-fetching/scripts/authenticated_extract.py "https://lilianweng.github.io/posts/2024-11-28-reward-hacking/"
# → .cache/sources/lilianweng.github.io/posts/2024-11-28-reward-hacking/content.md + images/

# Custom CSS selector for unknown sites
python .agents/skills/web-source-fetching/scripts/authenticated_extract.py "https://example.com/page" -s "article"

# Skip images
python .agents/skills/web-source-fetching/scripts/authenticated_extract.py "https://example.com/page" --no-images
```

### Static Web Pages (public, no JS needed)

```bash
python .agents/skills/web-source-fetching/scripts/webpage_to_md.py "https://d2l.ai/chapter_.../section.html" -o .cache/sources/d2l.ai/chapter_.../
```

### PDF → Markdown (via Mistral OCR)

Set `TRANSCRIBE_MODEL=mistral-ocr` with `MISTRAL_API_KEY` for native OCR. Other models use the configured vision endpoint. See the `transcribe` skill for document-isolation and verification steps.

```bash
python .agents/skills/transcribe/scripts/transcribe_notes.py document.pdf -o .cache/sources/output/
```

### ArXiv Papers (LaTeX source preferred)

```bash
mkdir -p .cache/sources/arxiv-2010.11929 && cd .cache/sources/arxiv-2010.11929
curl -sL "https://arxiv.org/src/2010.11929" -o source.tar.gz && tar -xzf source.tar.gz
```

### PDF Figure → PNG Conversion

```bash
# Single figure (400 DPI, auto-trimmed)
magick -density 400 figure.pdf -trim +repage figure.png

# Batch convert all PDF figures in an arXiv source
find ".cache/sources/arxiv-{ID}/" \( -name '*.pdf' \) \( -path '*/images/*' -o -path '*/figs/*' -o -path '*/figures/*' \) | while read f; do
  outfile="${f%.pdf}.png"
  [ ! -f "$outfile" ] && magick -density 400 "$f" -trim +repage "$outfile" && echo "Converted: $f"
done
```

---

## Rendering

### From Cursor/VS Code

1. Open a `.qmd` index file
2. Click **Preview** (Quarto extension) or use Command Palette: `Quarto: Preview`

### From Terminal

```bash
conda activate ai-learning-gems
cd /path/to/AI-Learning-Gems

# Preview with live reload
quarto preview Statistics/Your-Chapter.qmd

# One-time render
quarto render Statistics/Your-Chapter.qmd --to html
```

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| D2 diagrams show as plain text | Check the `.qmd` has `filters:` in YAML header |
| Wrong Jupyter kernel | Run `python -m ipykernel install --user --name=ai-learning-gems --display-name="Python (ai-learning-gems)"` |
| Extension not found | Run `quarto render` from the project root, not a subdirectory |
| Authenticated extraction returns login page | Re-run `setup_browser_profile.py` — session may have expired |
| `crawl4ai-setup` hangs | It downloads ~90MB Chromium; wait or check network |
| Quarto can't find kernel | Run `conda activate ai-learning-gems && jupyter kernelspec list` to verify |
| D2 command not found | `brew install d2` (cannot be installed via pip/conda) |
| PyMC installation fails | `conda install -c conda-forge pymc arviz` |

---

## Environment Reference

Developed and tested with:
- **Python** 3.13.12 (via conda)
- **Quarto** 1.7.31 (via Homebrew)
- **Pandoc** 3.8.3 (via Homebrew)
- **D2** 0.7.1 (via Homebrew)
- **ImageMagick** 7.1.2 + **Ghostscript** 10.06 (via Homebrew)
- **macOS** arm64 (Apple Silicon)
