#!/usr/bin/env bash
set -euo pipefail

# 从任意工作目录启动时，仍使用本项目的锁定环境。
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec uv run --project "$PROJECT_ROOT" --locked python -I -m pytest \
    "$PROJECT_ROOT/tests/integration/test_gpu_model.py" --run-gpu -q "$@"
