#!/usr/bin/env bash
set -euo pipefail
uv sync --group ml --group tracking --group service
uv run --no-sync pytest -q --cov=spectraops.data --cov=spectraops.model --cov=spectraops.train --cov-report=term-missing
uv run --no-sync dvc repro
uv run --no-sync dvc metrics show
uv run --no-sync python -m spectraops.experiments
uv run --no-sync dvc exp run -S train.hidden=16 -S train.lr=0.01
uv run --no-sync dvc exp run -S train.hidden=32 -S train.lr=0.02
uv run --no-sync dvc exp show
uv run --no-sync python -m spectraops.profile
uv run --no-sync python -m spectraops.registry
uv run --no-sync python -m spectraops.export --registry
uv run --no-sync dvc add models/model.onnx
uv run --no-sync dvc push
