# PDF chapter organization

Use this prompt only for an explicitly requested chapter/index organization.
It is a private-worker step after the canonical `transcribe` procedure.

## Required inputs

- The verified merged `.qmd` and its existing figures.
- Available TOC-page images, heading outline, and batch/page metadata.
- The requested output directory and a document ID supplied by the user or input filename.
- The configured verification and fixing worker models.

## Privacy and backend selection

Only authorized document-handling workers inspect document content or derived artifacts.
The main agent receives paths, counts, page numbers, and structured status only.
If an authorized worker or its required file access is unavailable, stop and report that limitation.
The main agent must never process the pages as a fallback.

Complete conversion, verification, fixing, and merging through `transcribe` before organization.
Reuse completed verified outputs; do not repeat extraction or OCR for this organization pass.
`TRANSCRIBE_MODEL=mistral-ocr` is the only selector for native Mistral OCR.
That backend uses `MISTRAL_API_KEY`; other model values use the configured vision endpoint.
Use `python .agents/skills/transcribe/scripts/transcribe_notes.py --check-config` from the repository root to validate settings. Never read or print `.env`.
This prompt has no alternate conversion backend or direct OCR command.

## Faithful organization

Keep the original PDF and the verified merged transcription unchanged.
Retain wording, paragraph order, equations, lists, tables, captions, footnotes, and uncertainty markers.
Retain verified figures and plots. Change only paths required by the new directory structure.
Apply the existing `quarto-conventions` skill for includes, labels, YAML, and relative paths.
Reuse relevant guidance already present in the worker's context.

For a single-document request, retain the merged `.qmd`; a chapter split is unnecessary.
For explicitly requested chapter output, use the original TOC and verified headings to locate boundaries.
Where page markers are available, check the corresponding page ranges.
Where boundaries are uncertain, the authorized worker checks only the relevant source pages.
Preserve source order, include all verified content, and flag unresolved boundaries without guessing.

## Existing chapter/index layout

Use neutral file names so returned paths do not expose private chapter titles:

```text
<output>/
  <document-id>.qmd
  <document-id>/
    _01-chapter.qmd
    _02-chapter.qmd
    figures/
```

The index includes each chapter file in order with Quarto `{{< include >}}` directives.
Keep the verified figures available under the chapter folder and update their relative links.
Preserve the source heading hierarchy while adapting levels to the index and included sections.

## Verification and worker return

The configured verification worker checks completeness, order, equations, headings, includes, and figure paths.
The configured fixing worker repairs only flagged organization errors; repeat the affected checks.
Render the index through `quarto-website` and inspect diagnostics in the private worker.
Keep source PDFs, page images, merged output, and verification artifacts available; do not delete them.
Store temporary work under `.cache/`, never `/tmp/`; preserve an explicitly chosen final output location.
Return only status, file paths, chapter/page counts, and unresolved page numbers or issue codes.
Do not return private headings, passages, captions, or render-error snippets to the main agent.

A programmatic chapter-output mode remains a TODO. This preserves the existing worker organization procedure.
