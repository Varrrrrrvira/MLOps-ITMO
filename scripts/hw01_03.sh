#!/usr/bin/env bash
set -euo pipefail
mkdir -p reports
uv sync
uv run spectraops inspect
uv run ruff format .
uv run ruff check .
uv run ty check src/spectraops/config.py src/spectraops/data.py
if [ ! -d .dvc ]; then
  uv run dvc init
fi
if ! uv run dvc remote list | grep -q '^local'; then
  mkdir -p ../spectraops-dvc-storage
  uv run dvc remote add -d local ../spectraops-dvc-storage
fi
uv run dvc repro split
uv run dvc push
uv run dvc dag
uv run dvc status
