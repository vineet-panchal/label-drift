#!/usr/bin/env bash
# Full study: fetch images, run, build the report. ~30-60 min on an Intel MacBook.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
[ -d data/ai ] && [ "$(ls data/ai | wc -l)" -gt 0 ] || python -m labeldrift fetch --per-class 120
python -m labeldrift run --n "${N:-100}"
python -m labeldrift report
echo "open site/index.html"
