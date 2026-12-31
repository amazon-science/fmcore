#!/bin/bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$REPO_ROOT"
# Remove generated asset directories next to the website's rendered chapter sources.
# Research downloads and the running preview can also contain real *_files folders.
find modules -mindepth 2 -maxdepth 2 -type f -name '*.qmd' -not -name '_*' -print0 |
  while IFS= read -r -d '' chapter; do
    assets="${chapter%.qmd}_files"
    if [[ -d "$assets" ]]; then
      rm -rf -- "$assets/figure-html" "$assets/libs"
      rmdir -- "$assets" 2>/dev/null || true
    fi
  done
