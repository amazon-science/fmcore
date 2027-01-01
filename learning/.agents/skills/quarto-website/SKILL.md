---
name: quarto-website
description: Render, preview, and maintain the Quarto textbook website, chapter listings, static assets, and optional local chat backend. Use for Quarto builds, preview/reload problems, render cleanup, or website assets.
---

# Quarto website

Keep subprocess temporary files in the project cache:

```bash
mkdir -p .cache/tmp
export TMPDIR="$PWD/.cache/tmp"
```

Run website commands from the Git repository root with the `ai-learning-gems` conda environment. Resolve paths from that root when the conversation starts in a chapter directory.

## Render

```bash
conda run -n ai-learning-gems quarto render "modules/Module/Chapter.qmd"
```

Use `quarto render` for an explicitly requested whole-site build. Quarto renders the root homepage and `modules/*/*.qmd` chapter indexes from the repository root. The project configuration supplies the diagram filter and invokes the skill-owned listing and post-render helpers.

Check the render diagnostics, section includes, references, figures, code outputs, and exercise controls. `_quarto.yml` currently permits rendering to continue after a code error, so inspect diagnostics as well as the exit code.

### Check a chapter

Run the [shared checker](scripts/check-chapter.py) from the project environment on the actual index and its fresh render. Select the stage that produced the version under review.

```sh
python .agents/skills/quarto-website/scripts/check-chapter.py "modules/Module/Chapter.qmd" --stage exercises
```

Use `--stage write` or `--stage edit` before exercises are assigned. Use `--structure-only` during setup. Record the printed source and HTML SHA-256 values with the verified revision. Render the same source snapshot before checking it. The digests identify the files inspected and cannot by themselves establish how an old HTML file was produced. The final check reports the index include paths and section labels, explanatory prose words per section, internal anchors, a captioned scene image with alt text in the motivating example, and the source and rendered exercise inventories. The writer checks the actual image’s meaning and provenance. Use `--omit-scene` only for an explicit user opt-out. Counts exclude headings, source callouts, code, equations, tables, figures, captions and exercise blocks. For an explicitly different budget use `--budget SECTION-ID=MIN:MAX` or `--exercise-budget SECTION-ID=MIN:MAX`. Leave MAX empty for an open upper bound. `--html PATH` selects the actual saved render when it lives elsewhere.

The checker opens the saved page in Playwright Chromium at desktop (1,280 px) and phone (390 px) widths. It serves files from the rendered site through an offline browser route. The site root defaults to the enclosing `_book/` directory or, for a standalone HTML file, its own directory. For a differently named output bundle, pass `--html <page> --render-root <site-output-directory>` so shared resources resolve from the same root as in the website. Pass `--channel chrome` to use an installed Chrome.

Save the `Asset SHA-256:` lines and `Rendered local assets SHA-256:` alongside the source and HTML digests in the stage record. The per-file lines name bundle-relative paths and hash the actual bytes the checker served. They include images, responsive variants, styles, fonts, scripts and nested dependencies requested during either initial width check. A replaced SVG at the same URL changes its asset digest even when the HTML stays identical. The combined digest uses the sorted paths and their content hashes. Inline content, including data URLs, belongs to its containing HTML or asset. External origins are reported separately. A missing local dependency or a path escaping the render root makes the check fail.

Record the render command, relevant configuration, stage revision, and the learner task that depends on each reviewed figure or control. Inspect additional states where they matter: assets visible only after interaction, at other sizes, or through an external service need a check in that state. Use the normal preview for remote resources. When a reviewed asset changes, compare its new bytes, caption and alt text with the source credit and intended visual task. Repeat the affected visual or learner review. A layout change can require inspecting a table again while its earlier arithmetic check remains valid.

A nonzero exit names a defect or an unverified check. On both widths confirm that related table cells, figure labels, questions and displayed controls are readable, including revealed feedback. Allow horizontal scrolling inside a wide table or use a stacked layout preserving header relationships. Whole-page overflow, clipped controls and unreadably small type need repair. Use the separate learner and evidence checks for content correctness.

## Preview

```bash
conda run -n ai-learning-gems python .agents/skills/quarto-website/scripts/preview.py
```

The preview binds to `127.0.0.1:4200` and includes chapter indexes present in the working tree. It queues a rebuild in the same preview server when included sections or HTML controls change. Reuse an existing preview when possible. When the user wants the site left running, keep it available during checks and after handoff.

To make an earlier version readable alongside the current chapter, use a distinct index name and matching section directory under `modules/testing/`. Give it a descriptive title and update its include and asset paths. Its card appears under `TESTING` while the chapter is present.

## Build helpers

- `scripts/generate-listings.py` creates the chapter data from `modules/`. `templates/module-cards.ejs.md` groups the homepage cards by module.
- `scripts/clean-render-artifacts.sh` removes generated figure and library folders beside chapter indexes under `modules/`.
- `scripts/build-chat.sh` copies the browser chat script beside its CSS.
- `scripts/build-highlighter.sh` copies the highlighter script beside its CSS.
- `scripts/fix-panel-esm.sh` supplies Panel's required module shim.
- `scripts/preview.py` runs the preview and handles included-file changes.

The cleanup helper operates on generated chapter assets. Preserve downloaded sources and other local data while diagnosing a build.

## Optional local chat backend

```bash
conda run -n ai-learning-gems python .agents/skills/quarto-website/scripts/chat_server.py
```

The backend binds to `127.0.0.1:8000`. It uses the configured model provider credentials. Configure credentials through the user's existing environment and report missing settings without displaying secret values.

Keep `_quarto.yml` and `_extensions/` in their native Quarto locations. Update hook paths whenever a helper moves. Explain build results and remaining issues in chat.
