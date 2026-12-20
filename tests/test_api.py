import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from spectraops.api import app  # noqa: E402

client = TestClient(app)


def test_invalid_length(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    assert client.post("/predict", json={"samples": [[1, 2]]}).status_code == 422


def test_secret(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-only")
    assert client.post("/predict", json={"samples": [[1, 2, 3, 4, 5]]}).status_code == 401
