#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
if ! command -v python3 >/dev/null 2>&1; then echo 'Python 3.10 or newer is required.' >&2; exit 1; fi
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' || { echo 'Python 3.10 or newer is required.' >&2; exit 1; }
if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then echo 'Node.js and npm are required.' >&2; exit 1; fi
node -e 'const [a,b]=process.versions.node.split(".").map(Number);process.exit((a===20&&b>=19)||(a===22&&b>=12)||a>=23?0:1)' || { echo 'Vite requires Node.js 20.19+ or 22.12+ (Node 21 is unsupported).' >&2; exit 1; }
if [ ! -x .venv/bin/python ]; then python3 -m venv .venv; fi
.venv/bin/python -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' || { echo 'Existing .venv needs Python 3.10 or newer; recreate it.' >&2; exit 1; }
.venv/bin/python -m pip --version >/dev/null 2>&1 || .venv/bin/python -m ensurepip --upgrade
.venv/bin/python -m pip install --upgrade -e '.[notebook,quantum,api]'
(cd app/frontend && npm ci)
.venv/bin/python scripts/setup_data.py
printf '%s\n' 'Setup complete. Start the live application with ./scripts/start.sh'
