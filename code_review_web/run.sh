#!/usr/bin/env bash
set -eu
project="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${SOURCE_REVIEW_PYTHON:-$project/.venv/bin/python}"

if [[ ! -x "$python_bin" && -x "$HOME/.venvs/jupyter/bin/python" ]]; then
    python_bin="$HOME/.venvs/jupyter/bin/python"
    flask_lib="$project/.local-deps"
    if [[ -d "$flask_lib/flask" ]]; then
        export PYTHONPATH="$flask_lib${PYTHONPATH:+:$PYTHONPATH}"
    fi
fi

if [[ ! -x "$python_bin" ]]; then
    echo "Set up the web environment using code_review_web/README.md." >&2
    exit 1
fi
exec "$python_bin" "$project/server.py"
