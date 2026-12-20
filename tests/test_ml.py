import pytest

torch = pytest.importorskip("torch")

from spectraops.data import generate, save_csv, split  # noqa: E402
from spectraops.model import make_model  # noqa: E402
from spectraops.train import fit  # noqa: E402


@pytest.mark.unit
def test_model_shape():
    assert make_model(12)(torch.ones(7, 5)).shape == (7, 1)


@pytest.mark.smoke
@pytest.mark.e2e
def test_fit(tmp_path):
    a, b, _ = split(generate(100, 7, 0.01), 9)
    train, val = str(tmp_path / "train.csv"), str(tmp_path / "val.csv")
    save_csv(train, a)
    save_csv(val, b)
    cfg = {"seed": 12, "hidden": 16, "lr": 0.02, "batch_size": 16, "epochs": 20}
    model, history = fit(cfg, train, val)
    assert len(history) == 20
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert history[-1]["val_rmse"] < 0.2
    assert model(torch.ones(2, 5)).shape == (2, 1)


@pytest.mark.overfit
def test_overfit():
    torch.manual_seed(8)
    model = make_model(16)
    opt = torch.optim.Adam(model.parameters(), lr=0.03)
    x = torch.ones(4, 5)
    y = torch.full((4, 1), 0.4)
    for _ in range(100):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()
        assert all(p.grad is not None for p in model.parameters())
        opt.step()
    assert float(loss.detach()) < 0.005
