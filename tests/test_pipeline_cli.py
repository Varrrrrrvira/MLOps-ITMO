"""Additional tests for command-line execution, checkpoints and tracking boundaries."""

import sys
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml

from spectraops import data
from spectraops.config import load_config


@pytest.fixture
def configured_workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = {
        "data": {"seed": 8, "samples": 50, "noise": 0.01},
        "train": {"seed": 8, "epochs": 2, "hidden": 8, "lr": 0.02, "batch_size": 8},
    }
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(config))
    return tmp_path


@pytest.mark.e2e
def test_data_cli(configured_workspace, monkeypatch, capsys):
    for stage in ("inspect", "generate", "split"):
        monkeypatch.setattr(sys, "argv", ["spectraops", stage])
        data.main()
    assert "Samples: 50" in capsys.readouterr().out
    assert data.read_csv("data/raw.csv").shape == (50, 6)
    assert data.read_csv("data/train.csv").shape == (35, 6)
    assert sum(len(data.read_csv(f"data/{n}.csv")) for n in ("train", "val", "test")) == 50


@pytest.mark.unit
def test_invalid_values_and_config(tmp_path):
    invalid = str(tmp_path / "bad.csv")
    rows = data.generate(10, 2, 0.01)
    rows[0, 0] = np.nan
    data.save_csv(invalid, rows)
    with pytest.raises(ValueError, match="non-finite"):
        data.read_csv(invalid)
    with pytest.raises(ValueError, match="Not enough"):
        data.split(rows[:3], 2)
    config = tmp_path / "bad.yaml"
    config.write_text("- item")
    with pytest.raises(ValueError, match="Invalid YAML"):
        load_config(str(config))


@pytest.mark.e2e
def test_train_cli_checkpoint(configured_workspace, monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    from spectraops import train
    from spectraops.model import load_model

    for stage in ("generate", "split"):
        monkeypatch.setattr(sys, "argv", ["spectraops", stage])
        data.main()
    tracker = MagicMock(return_value="test-run")
    monkeypatch.setattr(train, "log_run", tracker)
    monkeypatch.setattr(sys, "argv", ["train", "--track"])
    train.main()
    tracker.assert_called_once()
    assert "test-run" in capsys.readouterr().out
    assert (configured_workspace / "reports/training.json").is_file()
    model = load_model()
    assert model(torch.ones(3, 5)).shape == (3, 1)


@pytest.mark.unit
def test_tracking_boundary(monkeypatch):
    pytest.importorskip("torch")
    from spectraops import train
    from spectraops.model import make_model

    client = MagicMock()
    monkeypatch.setitem(sys.modules, "mlflow", client)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///test-only.db")
    client.start_run.return_value.__enter__.return_value.info.run_id = "unit-test"
    model = make_model(8)
    cfg = {"hidden": 8}
    history = [{"epoch": 1, "train_loss": 0.1, "val_rmse": 0.2}]
    assert train.log_run(cfg, model, history, "example") == "unit-test"
    client.set_tracking_uri.assert_called_once_with("sqlite:///test-only.db")
    client.set_experiment.assert_called_once_with("spectraops")
    client.log_params.assert_called_once_with(cfg)
    client.log_metrics.assert_called_once_with({"train_loss": 0.1, "val_rmse": 0.2}, step=1)
    client.pytorch.log_model.assert_called_once()
