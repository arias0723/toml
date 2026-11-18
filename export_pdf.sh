#!/usr/bin/env bash
# Export notebooks to PDF without the code: only markdown, printed output and figures.
# Goes through HTML + headless Chrome (the LaTeX route drops characters like θ and ✓).
#
# Usage:
#   ./export_pdf.sh                          # every notebook in the current folder
#   ./export_pdf.sh 02_mle_cop               # every notebook in a folder
#   ./export_pdf.sh 02_mle_cop/01_*.ipynb    # specific notebooks
#
# The PDF is written next to each notebook. Only saved outputs are exported,
# so run and save the notebook first. Interactive widgets come out blank.

set -euo pipefail

CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
JUPYTER="$(command -v jupyter || echo /opt/anaconda3/bin/jupyter)"
PYTHON="$(dirname "$JUPYTER")/python"

[[ -x "$CHROME" ]] || { echo "Google Chrome not found at $CHROME" >&2; exit 1; }
[[ -x "$JUPYTER" ]] || { echo "jupyter not found" >&2; exit 1; }
"$PYTHON" -c "import plotly" 2>/dev/null || { echo "plotly not installed for $PYTHON" >&2; exit 1; }

# collect notebooks from the arguments (files or folders; default: current folder)
notebooks=()
for arg in "${@:-.}"; do
    if [[ -d "$arg" ]]; then
        for f in "$arg"/*.ipynb; do [[ -e "$f" ]] && notebooks+=("$f"); done
    elif [[ "$arg" == *.ipynb && -f "$arg" ]]; then
        notebooks+=("$arg")
    else
        echo "skipping $arg (not a notebook or folder)" >&2
    fi
done
[[ ${#notebooks[@]} -gt 0 ]] || { echo "no notebooks found" >&2; exit 1; }

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

for nb in "${notebooks[@]}"; do
    name="$(basename "${nb%.ipynb}")"
    pdf="$(cd "$(dirname "$nb")" && pwd)/$name.pdf"
    printf '%-50s ' "$nb"
    # Plotly figures saved by VS Code only carry Plotly JSON, which nbconvert can't render:
    # add an HTML version of each one (plotly.js from the CDN) so Chrome can draw it
    "$PYTHON" - "$nb" "$tmp/$name.ipynb" <<'PY'
import sys, nbformat, plotly.io as pio
nb = nbformat.read(sys.argv[1], 4)
for cell in nb.cells:
    for out in cell.get("outputs", []):
        data = out.get("data", {})
        fig = data.get("application/vnd.plotly.v1+json")
        if fig and "text/html" not in data:
            data["text/html"] = pio.to_html(fig, include_plotlyjs="cdn", full_html=False,
                                            config={"displayModeBar": False})
            del data["application/vnd.plotly.v1+json"]
nbformat.write(nb, sys.argv[2])
PY
    "$JUPYTER" nbconvert --to html --no-input "$tmp/$name.ipynb" --output-dir "$tmp" --log-level ERROR
    # the time budget gives MathJax and plotly.js (loaded from the web) time to render;
    # SwiftShader gives headless Chrome software WebGL for the 3-D plots
    "$CHROME" --headless --use-angle=swiftshader --enable-unsafe-swiftshader \
        --no-pdf-header-footer --virtual-time-budget=15000 \
        --print-to-pdf="$pdf" "$tmp/$name.html" >/dev/null 2>&1
    [[ -s "$pdf" ]] && echo "→ ${pdf#"$PWD"/}" || echo "FAILED"
done
