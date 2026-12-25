#!/usr/bin/env bash
set -euo pipefail
umask 077

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"

port="${PYIXIA_AGENT_PORT:-18421}"
if [[ "$(uname -s)" == Darwin && "${PYIXIA_NO_BROWSER:-0}" != 1 ]]; then
    (sleep 1 && open "http://127.0.0.1:${port}/") &
fi
exec python3 -m agent serve --port "$port" "$@"
