#!/bin/bash
#

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$SCRIPT_DIR"
SERVER_HOST="${SERVER_HOST:-127.0.0.1}"
PORT="${PORT:-8800}"

python "$PROJECT_ROOT/scripts/build_atr42_variables.py"
exec python "$PROJECT_ROOT/FCI/web/local_server.py" --host "$SERVER_HOST" --port "$PORT"
