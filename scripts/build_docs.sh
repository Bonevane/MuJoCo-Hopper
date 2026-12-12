#!/usr/bin/env bash
# Builds report/report.pdf and slides/slides.pdf from the html sources with headless Chrome.
# Needs Google Chrome and the Google Sans font installed.
cd "$(dirname "$0")/.."
CHROME=${CHROME:-"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"}
for doc in report/report slides/slides; do
    "$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --virtual-time-budget=10000 \
        --allow-file-access-from-files --print-to-pdf="$PWD/$doc.pdf" "file://$PWD/$doc.html" 2>/dev/null
    echo "built $doc.pdf"
done
