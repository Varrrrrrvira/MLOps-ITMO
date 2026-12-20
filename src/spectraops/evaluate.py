"""Compute test metrics from held-out data."""

import json
from pathlib import Path

import torch

from spectraops.model import load_model
from spectraops.train import tensors


def main() -> None:
    x, y = tensors("data/test.csv")
    with torch.no_grad():
        error = load_model()(x) - y
    metrics = {
        "rmse": float(torch.sqrt((error**2).mean())),
        "mae": float(error.abs().mean()),
        "test_samples": len(x),
    }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
