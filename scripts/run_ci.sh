#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
uv sync --locked --dev

# 依赖装好后离线运行，防止测试隐式使用本机显卡、下载模型或上传数据。
export UV_OFFLINE=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 WANDB_MODE=disabled
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
uv run --locked python scripts/make_report.py --registry-only
uv run --locked python scripts/make_final_report.py --registry-only
bash scripts/run_core.sh --dry-run --no-track
