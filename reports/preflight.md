# Preflight verification

Checks actually run in a Linux Python 3.12 environment with NumPy and PyYAML:

- Deterministic synthetic dataset generation: PASS.
- 480 observations, five numerical input features, one target.
- Split sizes: train 336, validation 72, test 72.
- CSV reload shape (336, 6): PASS.
- Python compileall for source, tests and DAG: PASS.
- YAML parsing for plain Kubernetes manifests, Compose, DVC and GitHub Actions: PASS.
- Shell syntax check for the three execution scripts: PASS.

PyTorch, pytest, DVC, MLflow, ONNX, Docker, Helm, Kubernetes and Airflow were not installed in this verification environment. Their integration runs are pending and must be confirmed separately. No fabricated metrics or run logs are included.
