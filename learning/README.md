# AI Learning Gems

Textbook-style chapters on technical/mathematical topics, generated using LLM agents and rendered with Quarto.

Agents maintain repository structure and migration details in
[ARCHITECTURE.md](ARCHITECTURE.md).

## How It Works

Reusable procedures live under `.agents/skills/`. The required harnesses are Codex, Claude Code, Cursor/Grok Build, and Antigravity. Chapter procedures, reusable guidance, and helper scripts are maintained as shared skills.

Use Fletcher for new textbook diagrams.

## Writing a textbook chapter

Choose a stage by its skill name in the [project skills directory](.agents/skills/). In Codex, enter `$` followed by the installed name. In Claude Code, use `/` followed by the name.

| Stage | Skill | What you provide and receive |
|---|---|---|
| Research | `chapter-research` | Give your chapter prompt, reader prerequisites, and depth. `modules/<Module>/<Chapter>/TEXTBOOK-PLAN.md` preserves your exact prompt under `## User Query`. |
| Write | `chapter-write` | Give the plan path. The writer checks the original sources and creates `modules/<Module>/<Chapter>.qmd` with its section files in `modules/<Module>/<Chapter>/`. |
| Edit | `chapter-edit` | Give the chapter index path. The editor checks clarity, notation, and semantic coloring. |
| Exercises | `chapter-exercises` | Give the edited index path. This stage adds interactive questions and feedback. |
| Update | `chapter-update` | Give the existing index and new sources. This stage updates the plan and affected sections. |

Explicitly select each stage you want to run. `chapter-research` uses `deep-factual-search` to gather and verify evidence. `chapter-write` can return to the same research workers when a passage leaves a question open. You can also use `deep-factual-search` directly for a factual answer in chat.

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
└── modules/<Module>/            # Quarto chapter indexes, sections, and assets
```

The homepage groups chapter cards by module. Earlier chapter versions under `modules/testing/` appear in a separate **TESTING** section when at least one is available. Local preview lists the chapter indexes present in your working tree, including untracked chapters. GitHub Pages builds from the chapter files committed to `mainline`.

---

## Setup

### Command-line tools

On macOS, install the rendering and figure tools with Homebrew.

```bash
brew install --cask quarto    # Document rendering (.qmd → HTML/PDF)
brew install d2               # Diagram generation
brew install pandoc            # Document conversion
brew install imagemagick       # PDF figure → PNG conversion
brew install ghostscript       # PDF rasterization
brew install typst poppler     # Fletcher diagrams and PDF inspection

# Pin versions to prevent brew auto-upgrading them
brew pin d2 pandoc imagemagick ghostscript typst poppler
```

On Linux, install the tools through your package manager, conda-forge, or the official releases. Check the commands on your PATH.
```bash
quarto --version    # Local module build tested with 1.8.27
d2 --version        # 0.7.x (tested with 0.7.1)
pandoc --version    # 3.8.x (tested with 3.8.3)
magick --version    # 7.1.x (tested with 7.1.2)
gs --version        # 10.x  (tested with 10.06)
typst --version     # Fletcher 0.6.0 requires Typst 0.15 or later
pdfinfo -v
```

`brew pin` keeps the installed versions during routine Homebrew upgrades.

### Python Environment (conda + uv)

Run the setup from inside the checkout. Create the conda environment once, then activate it for subsequent sessions.

```bash
# Create the environment on first setup
conda create -n ai-learning-gems python=3.13 --yes
conda activate ai-learning-gems

# Install uv in the active environment
python -m pip install uv

# Install all Python dependencies
cd "$(git rev-parse --show-toplevel)"
uv pip install -r requirements.txt

# Register as Jupyter kernel (used by Quarto for .qmd code execution)
python -m ipykernel install --user --name=ai-learning-gems --display-name="Python (ai-learning-gems)"
```

Verify:
```bash
conda activate ai-learning-gems
python --version                                    # 3.13.x
python -c "import numpy, pandas, matplotlib, scipy, crawl4ai; print('OK')"
jupyter kernelspec list | grep ai-learning-gems     # Should show the kernel
quarto check jupyter                                # Should show ai-learning-gems in kernel list
```

### Crawl4AI Browser Setup (for authenticated web extraction)

After installing requirements, set up Playwright browsers for the web extraction tool:

```bash
conda activate ai-learning-gems
crawl4ai-setup    # Downloads Chromium (~90MB, one-time)
```

Then create browser profiles for login-gated sites (one-time per site):

```bash
cd "$(git rev-parse --show-toplevel)"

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
cd "$(git rev-parse --show-toplevel)"
quarto add pandoc-ext/diagram
```

### VS Code / Cursor Extensions

Install:
- **Quarto** (`quarto.quarto`)
- **Python** (`ms-python.python`)

---

## Source Extraction Tools

The `web-source-fetching` skill owns the tools for downloading web sources as clean Markdown with local images. See the [web source fetching skill](.agents/skills/web-source-fetching/SKILL.md) for retrieval instructions.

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

Set `TRANSCRIBE_MODEL=mistral-ocr` with `MISTRAL_API_KEY` for native OCR. Other models use the configured vision endpoint. Configuration variables are documented in [.env.example](.env.example). See the [transcription skill](.agents/skills/transcribe/SKILL.md) for setup and verification.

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
cd "$(git rev-parse --show-toplevel)"

# Preview the site and reload on section changes
python .agents/skills/quarto-website/scripts/preview.py

# Render the site or a single chapter
quarto render
quarto render "modules/Statistics/Bayesian Statistics.qmd"
```

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| D2 diagrams show as plain text | Check that D2 is installed and render from the project root so `_quarto.yml` supplies the filter |
| Wrong Jupyter kernel | Run `python -m ipykernel install --user --name=ai-learning-gems --display-name="Python (ai-learning-gems)"` |
| Extension not found | Run `quarto render` from the project root, not a subdirectory |
| Authenticated extraction returns login page | Run `.agents/skills/web-source-fetching/scripts/setup_browser_profile.py` again if the session has expired |
| `crawl4ai-setup` hangs | It downloads ~90MB Chromium; wait or check network |
| Quarto can't find kernel | Run `conda activate ai-learning-gems && jupyter kernelspec list` to verify |
| D2 command not found | Install D2 and check that `d2 --version` works in the render environment |
| PyMC installation fails | `conda install -c conda-forge pymc arviz` |

---

## Environment Reference

Developed and tested with:
- **Python** 3.13.12 (via conda)
- **Quarto** 1.8.27 for the local module build and preview
- **Pandoc** 3.8.3 (via Homebrew)
- **D2** 0.7.1 (via Homebrew)
- **ImageMagick** 7.1.2 + **Ghostscript** 10.06 (via Homebrew)
- **macOS** arm64 (Apple Silicon)
