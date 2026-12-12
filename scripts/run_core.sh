#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec uv run --project "$PROJECT_ROOT" --locked python -I "$PROJECT_ROOT/scripts/run_core.py" "$@"
