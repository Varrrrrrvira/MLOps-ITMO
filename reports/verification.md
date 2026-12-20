# Verification and results

- HW1: Ruff lint and formatting, ty checks completed locally.
- HW2: [PR #1](https://github.com/Varrrrrrvira/MLOps-ITMO/pull/1) and [PR #2](https://github.com/Varrrrrrvira/MLOps-ITMO/pull/2) demonstrate feature branches and resolving a deliberate documentation conflict. The final PR status is visible at these links.
- HW3: reproducible DVC pipeline with 480 synthetic observations; train/validation/test: 336/72/72. Local DVC remote upload completed.
- HW4: tested MLP; actual training and test metrics in training.json and metrics.json; additional test coverage in test-coverage.txt.
- HW5: four MLflow experiments; actual run IDs and validation RMSE in experiments.json.
- HW6: two DVC experiments and CPU/memory profiling, recorded in dvc-experiments.json and profiler-evidence.txt.
- HW7: two registered versions; champion alias version 2; numerical ONNX equivalence verified. See registry.json and onnx.json.
- HW8–10: Docker, Compose, containerized training and HTTP inference jobs passed remotely.
- HW11–12: Kubernetes deployment, rolling update, rollback, config, Secret authentication and PVC persistence passed remotely.
- HW13: [successful CI/CD run](https://github.com/Varrrrrrvira/MLOps-ITMO/actions/runs/50674718562).
- HW14: Helm lint, install, upgrade and rollback passed remotely.
- HW15: Airflow DAG test passed remotely.

The three infrastructure jobs succeeded in [Infrastructure homework checks](https://github.com/Varrrrrrvira/MLOps-ITMO/actions/runs/50675247484). GitHub Actions artifacts contain actual observed results. The dataset is simulated, not experimental laboratory measurements. Docker and Kubernetes were executed on a GitHub-hosted Linux runner, not on the local Mac.
