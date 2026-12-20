"""Track independent hyperparameter experiments and save observed run IDs."""

import json
from pathlib import Path

from spectraops.config import load_config
from spectraops.train import fit, log_run


def main() -> None:
    base = load_config()["train"]
    results = []
    for hidden, lr in [(12, 0.005), (24, 0.02), (40, 0.01), (48, 0.02)]:
        cfg = {**base, "hidden": hidden, "lr": lr}
        model, history = fit(cfg)
        run_id = log_run(cfg, model, history, f"hidden-{hidden}_lr-{lr}")
        results.append(
            {"run_id": run_id, "hidden": hidden, "lr": lr, "val_rmse": history[-1]["val_rmse"]}
        )
    results.sort(key=lambda item: item["val_rmse"])
    Path("reports").mkdir(exist_ok=True)
    Path("reports/experiments.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
