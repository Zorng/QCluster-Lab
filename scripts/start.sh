#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
if [ ! -x "$ROOT/.venv/bin/python" ]; then echo 'Run ./scripts/setup.sh first.' >&2; exit 1; fi
exec "$ROOT/.venv/bin/python" "$ROOT/scripts/launch.py"
