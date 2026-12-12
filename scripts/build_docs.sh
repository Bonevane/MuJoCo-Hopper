#!/usr/bin/env bash
# Builds report/report.pdf from the html source with headless Chrome.
# The slides are made in PowerPoint (slides/slides.pptx), export them to pdf from there.
# Needs Google Chrome and the Google Sans font installed.
cd "$(dirname "$0")/.."
CHROME=${CHROME:-"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"}
for doc in report/report; do
    "$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --virtual-time-budget=10000 \
        --allow-file-access-from-files --print-to-pdf="$PWD/$doc.pdf" "file://$PWD/$doc.html" 2>/dev/null
    echo "built $doc.pdf"
done
