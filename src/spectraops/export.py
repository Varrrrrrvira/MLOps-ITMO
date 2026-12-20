"""Export PyTorch to ONNX and validate numerical equivalence."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from spectraops.data import N_FEATURES
from spectraops.model import load_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", action="store_true")
    args = parser.parse_args()
    if args.registry:
        from spectraops.registry import NAME
        from spectraops.train import configure_mlflow

        mlflow = configure_mlflow()
        model = mlflow.pytorch.load_model(f"models:/{NAME}@champion", map_location="cpu").eval()
    else:
        model = load_model()
    x = torch.rand(16, N_FEATURES)
    path = "models/model.onnx"
    Path(path).parent.mkdir(exist_ok=True)
    torch.onnx.export(
        model,
        x,
        path,
        input_names=["absorbance"],
        output_names=["concentration"],
        dynamic_axes={"absorbance": {0: "batch"}, "concentration": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(path))
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        reference = model(x).numpy()
        start = time.perf_counter()
        for _ in range(50):
            model(x)
        torch_ms = (time.perf_counter() - start) * 20
    actual = session.run(None, {"absorbance": x.numpy()})[0]
    np.testing.assert_allclose(reference, actual, rtol=1e-4, atol=1e-5)
    start = time.perf_counter()
    for _ in range(50):
        session.run(None, {"absorbance": x.numpy()})
    metrics = {
        "max_abs_error": float(np.max(np.abs(reference - actual))),
        "pytorch_ms_per_batch": torch_ms,
        "onnx_ms_per_batch": (time.perf_counter() - start) * 20,
        "size_bytes": Path(path).stat().st_size,
    }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/onnx.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
