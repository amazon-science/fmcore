#!/bin/bash
# Post-render: Copy Panel's bundled es-module-shims.min.js to each chapter's
# static directory in _book/. Panel's Bokeh output references this file at a
# relative path (static/extensions/panel/bundled/reactiveesm/...) but Quarto
# doesn't copy Panel's bundled assets automatically.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
# Use the Python running Quarto, including setup-python on the Pages runner.
PANEL_DIST="$("${QUARTO_PYTHON:-python3}" -c '
from importlib.util import find_spec
from pathlib import Path
spec = find_spec("panel")
print(Path(spec.origin).parent / "dist" if spec else "")')"
shopt -s nullglob
shims=()
if [[ -n "$PANEL_DIST" ]]; then
    shims=("$PANEL_DIST"/bundled/reactiveesm/es-module-shims@*/dist/es-module-shims.min.js)
fi
if [[ ${#shims[@]} -eq 0 ]]; then
    echo "Panel es-module-shims not installed in the render environment, skipping"
    exit 0
fi

COPIED=0
while IFS= read -r -d '' html; do
  grep -q 'es-module-shims' "$html" || continue
    HTML_DIR="$(dirname "$html")"
    for shim in "${shims[@]}"; do
        target="$HTML_DIR/static/extensions/panel/${shim#"$PANEL_DIST/"}"
        if [[ ! -f "$target" ]]; then
            mkdir -p "$(dirname "$target")"
            cp "$shim" "$target"
            COPIED=$((COPIED + 1))
        fi
    done
done < <(find "$REPO_ROOT/_book" -name '*.html' -type f -print0)

if [ "$COPIED" -gt 0 ]; then
    echo "Copied $COPIED Panel asset(s)"
else
    echo "es-module-shims.min.js already present in all chapters (or no chapters use Panel)"
fi
