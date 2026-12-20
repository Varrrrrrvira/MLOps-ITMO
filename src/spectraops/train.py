"""Train a deterministic MLP; optionally track the run in MLflow."""

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from spectraops.config import load_config
from spectraops.data import read_csv
from spectraops.model import make_model


def tensors(path: str) -> tuple[torch.Tensor, torch.Tensor]:
    data = read_csv(path)
    return torch.tensor(data[:, :-1], dtype=torch.float32), torch.tensor(
        data[:, -1:], dtype=torch.float32
    )


def fit(cfg: dict[str, Any], train_path: str = "data/train.csv", val_path: str = "data/val.csv"):
    torch.manual_seed(int(cfg["seed"]))
    torch.set_num_threads(1)
    model = make_model(int(cfg["hidden"]))
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))
    loss_fn = nn.MSELoss()
    x, y = tensors(train_path)
    vx, vy = tensors(val_path)
    loader = DataLoader(
        TensorDataset(x, y),
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        generator=torch.Generator().manual_seed(int(cfg["seed"])),
    )
    history = []
    for epoch in range(int(cfg["epochs"])):
        model.train()
        batch_losses = []
        for features, targets in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(features), targets)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            val_rmse = float(torch.sqrt(loss_fn(model(vx), vy)))
        history.append(
            {"epoch": epoch + 1, "train_loss": float(np.mean(batch_losses)), "val_rmse": val_rmse}
        )
    return model.eval(), history


def save(
    model: nn.Module, cfg: dict[str, Any], history: list[dict], path: str = "models/model.pt"
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"hidden": cfg["hidden"], "state_dict": model.state_dict()}, path)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/training.json").write_text(json.dumps(history[-1], indent=2) + "\n")


def configure_mlflow():
    import mlflow

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("spectraops")
    return mlflow


def log_run(cfg: dict[str, Any], model: nn.Module, history: list[dict], label: str) -> str:
    mlflow = configure_mlflow()
    with mlflow.start_run(run_name=label) as run:
        mlflow.log_params(cfg)
        for row in history:
            mlflow.log_metrics(
                {"train_loss": row["train_loss"], "val_rmse": row["val_rmse"]}, step=row["epoch"]
            )
        mlflow.pytorch.log_model(model, artifact_path="model", pip_requirements=["torch", "numpy"])
        return run.info.run_id


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", action="store_true")
    args = parser.parse_args()
    cfg = load_config()["train"]
    model, history = fit(cfg)
    save(model, cfg, history)
    if args.track:
        print("MLflow run:", log_run(cfg, model, history, "baseline"))
    print(json.dumps(history[-1], indent=2))


if __name__ == "__main__":
    main()
