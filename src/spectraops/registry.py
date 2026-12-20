"""Register two observed experiment runs and select the lower validation RMSE."""

import json
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from spectraops.train import configure_mlflow

NAME = "SpectraOpsRegressor"


def main() -> None:
    configure_mlflow()
    results = json.loads(Path("reports/experiments.json").read_text())
    if len(results) < 2:
        raise ValueError("First run spectraops.experiments")
    client = MlflowClient()
    versions = []
    # Register second-best first, then best, demonstrating distinct versions.
    for row in [results[1], results[0]]:
        version = mlflow.register_model(f"runs:/{row['run_id']}/model", NAME)
        versions.append(
            {"version": str(version.version), "run_id": row["run_id"], "val_rmse": row["val_rmse"]}
        )
    client.set_registered_model_alias(NAME, "champion", versions[-1]["version"])
    Path("reports/registry.json").write_text(json.dumps(versions, indent=2) + "\n")
    print("champion:", client.get_model_version_by_alias(NAME, "champion").version)


if __name__ == "__main__":
    main()
