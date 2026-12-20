#!/usr/bin/env bash
set -euo pipefail
# Run each command block individually when time, memory, and the required tools allow.
case "${1:-}" in
  docker)
    docker build -f Dockerfile.serve -t spectraops-serving:local .
    docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/models:/app/models:ro" spectraops-serving:local
    ;;
  compose)
    docker compose up --build -d
    docker compose ps -a
    ;;
  k8s)
    docker build -f Dockerfile.serve -t spectraops-serving:local .
    docker build -f Dockerfile.k8s -t spectraops-k8s:local .
    kind create cluster --name spectraops --config k8s/kind.yaml
    kind load docker-image spectraops-k8s:local --name spectraops
    kubectl create namespace spectraops
    kubectl -n spectraops apply -f k8s/hw11.yaml
    kubectl -n spectraops rollout status deployment/spectraops --timeout=180s
    kubectl -n spectraops get pods,svc
    ;;
  config)
    kubectl -n spectraops create secret generic spectraops-secret --from-literal=API_KEY=local-demo-key --dry-run=client -o yaml | kubectl apply -f -
    kubectl -n spectraops apply -f k8s/hw12.yaml
    kubectl -n spectraops rollout status deployment/spectraops --timeout=180s
    kubectl -n spectraops get configmap,pvc,resourcequota,limitrange
    ;;
  helm)
    helm lint helm/spectraops
    helm upgrade --install spectraops-helm helm/spectraops -n spectraops-helm --create-namespace --wait
    helm upgrade spectraops-helm helm/spectraops -n spectraops-helm --set replicaCount=1 --set appVersion=helm-v2 --wait
    helm rollback spectraops-helm 1 -n spectraops-helm --wait
    helm history spectraops-helm -n spectraops-helm
    ;;
  airflow)
    docker compose -f compose.airflow.yaml up -d
    docker compose -f compose.airflow.yaml ps
    ;;
  *) echo "Usage: bash scripts/hw08_15.sh {docker|compose|k8s|config|helm|airflow}"; exit 1 ;;
esac
