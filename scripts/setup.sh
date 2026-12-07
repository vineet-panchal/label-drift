#!/usr/bin/env bash
# Create .venv with a Python that PyTorch supports on this machine, then install.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=""
for c in python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1; then
    v=$("$c" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
    case "$v" in 3.10|3.11|3.12) PY="$c"; break;; 3.13|3.14) [ "$(uname -m)" != "x86_64" ] && { PY="$c"; break; };; esac
  fi
done
if [ -z "$PY" ]; then
  echo "Need Python 3.10-3.12 (Intel Macs can't run newer PyTorch). Try: brew install python@3.12" >&2
  exit 1
fi
echo "using $PY ($($PY --version))"
"$PY" -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt
echo "done. next: source .venv/bin/activate && python -m pytest -q"
