# SpectraOps — MLOps ITMO

Учебный проект: предсказание относительной концентрации вещества по пяти синтетическим значениям оптической плотности. Данные сгенерированы программно и не являются измерениями реальных образцов. Сравнение качества проводится на отложенной выборке. Модель — маленькая полносвязная нейронная сеть PyTorch.

## Подготовка

Python 3.12, uv, Git; Docker Desktop (Apple Silicon), Kind, kubectl и Helm нужны только для контейнеров и Kubernetes. Проект работает на CPU; GPU не требуется.

```bash
uv python install 3.12
uv sync
uv run spectraops inspect
```

## Таблица домашних заданий

Реализации и инструкции подготовлены по материалам практик; статус запуска каждой работы следует подтверждать фактическими логами. Исходный код не означает, что все задания уже были успешно выполнены.

| № | Тема | Файлы / результат проверки |
|---|---|---|
| 1 | Python, uv, Ruff, ty | pyproject.toml, src/spectraops, команды ниже |
| 2 | Git branches, PR, conflict | выполнить ветки и PR по инструкции |
| 3 | DVC | dvc.yaml, params.yaml, создать dvc.lock |
| 4 | PyTorch + pytest | src/spectraops/model.py, train.py, tests/ |
| 5 | MLflow | experiments.py, reports/experiments.json после запуска |
| 6 | DVC experiments + PyTorch profiler | profile.py, команды dvc exp |
| 7 | Registry, ONNX | registry.py, export.py, отчёты после запуска |
| 8 | Docker + API | Dockerfile.serve, api.py |
| 9 | Compose | compose.yaml, compose.dev.yaml |
| 10 | ML training containers | Dockerfile.train, Dockerfile.mlflow |
| 11 | Kubernetes | k8s/hw11.yaml |
| 12 | ConfigMap, Secret, PVC, quota | k8s/hw12.yaml |
| 13 | CI/CD | .github/workflows/ci.yml |
| 14 | Helm | helm/spectraops |
| 15 | Airflow | airflow/dags/spectra_etl.py |

## ДЗ 1 — проект и качество кода

```bash
uv sync
uv run spectraops
uv run ruff format .
uv run ruff check .
uv run ruff format --check .
uv run ty check src/spectraops/config.py src/spectraops/data.py
```

## ДЗ 2 — Git

Сохранить первоначальное состояние первым коммитом. Создать две независимые ветки с изменениями одной строки в params.yaml (например, epochs: 50 и epochs: 80). Отправить ветки на GitHub, открыть Pull Requests, влить первую ветку и разрешить конфликт второй (объединить main во вторую ветку, выбрать значение, закоммитить). Не делать force push. В README добавить ссылки на фактически созданные PR. Проверить:

```bash
git log --all --oneline --graph --decorate
git status
```

## ДЗ 3 — DVC

Из корня Git-репозитория:

```bash
bash scripts/hw01_03.sh
uv run dvc repro split
uv run dvc status
uv run dvc dag
```

Первый скрипт инициализирует DVC, создаёт локальное хранилище за пределами репозитория и генерирует/разделяет датасет. Добавить .dvc/config, dvc.yaml, dvc.lock, params.yaml в Git. При переносе локальный remote недоступен, однако данные воспроизводимы через dvc repro split. Для проверки восстановления удалить только сгенерированный CSV после dvc push и выполнить dvc checkout; при необходимости dvc pull.

## ДЗ 4–7 — ML, тесты, эксперименты, экспорт

```bash
uv sync --group ml --group tracking --group service
uv run --no-sync pytest -q --cov=spectraops.data --cov=spectraops.model --cov=spectraops.train --cov-report=term-missing
uv run --no-sync dvc repro
uv run --no-sync dvc metrics show
uv run --no-sync python -m spectraops.experiments
uv run --no-sync dvc exp run -S train.hidden=16 -S train.lr=0.01
uv run --no-sync dvc exp run -S train.hidden=32 -S train.lr=0.02
uv run --no-sync dvc exp show
uv run --no-sync python -m spectraops.profile
uv run --no-sync python -m spectraops.registry
uv run --no-sync python -m spectraops.export --registry
uv run --no-sync dvc add models/model.onnx
uv run --no-sync dvc push
```

Или выполнить bash scripts/hw04_07.sh. Локальные метрики, список экспериментальных run IDs, версии зарегистрированных моделей и сравнение ONNX сохраняются в reports. Оптимальная конфигурация выбирается по validation RMSE, окончательный тест — отдельно. Для UI MLflow:

```bash
uv run --no-sync mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

## ДЗ 8 — Docker и API

Сначала получить models/model.onnx (ДЗ 7). Запустить:

```bash
docker build -f Dockerfile.serve -t spectraops-serving:local .
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/models:/app/models:ro" spectraops-serving:local
```

В другом терминале:
```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{"samples":[[0.2,0.5,0.8,0.4,0.1]]}'
```

## ДЗ 9 — Docker Compose

```bash
docker compose config
docker compose up --build -d
docker compose ps -a
docker compose logs train
```

Сервис inference запускается после завершения обучения. Трекинг MLflow использует отдельный named volume; training и serving разделяют volume модели. Проверить 5000, 8000, пересоздание контейнера и сохранение артефактов. Остановить docker compose down (без -v, чтобы оставить volumes).

## ДЗ 10 — Docker для ML

Отдельные образы training и serving; обучение на CPU с лимитами Compose. Проверка:
```bash
docker compose build
docker compose up --build train
docker compose images
docker compose logs train
```

## ДЗ 11 — Kubernetes

Установить kubectl, kind, helm (например, через Homebrew). Docker должен работать. Нужен ONNX из ДЗ 7.
```bash
bash scripts/hw08_15.sh k8s
kubectl -n spectraops port-forward svc/spectraops 8000:80
```
Проверить /health и /predict с другого терминала. Масштабировать и провести контролируемый rollout:
```bash
kubectl -n spectraops scale deployment/spectraops --replicas=3
kubectl -n spectraops set env deployment/spectraops APP_VERSION=v2
kubectl -n spectraops rollout status deployment/spectraops
kubectl -n spectraops rollout undo deployment/spectraops
```

## ДЗ 12 — конфигурация и хранилище

```bash
bash scripts/hw08_15.sh config
kubectl -n spectraops get pods,pvc
kubectl -n spectraops port-forward svc/spectraops 8000:80
```
В другом терминале проверить без ключа (401), с демонстрационным ключом (200):
```bash
curl -i -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{"samples":[[0.2,0.5,0.8,0.4,0.1]]}'
curl -i -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -H 'X-API-Key: local-demo-key' -d '{"samples":[[0.2,0.5,0.8,0.4,0.1]]}'
```
Проверить PVC до и после перезапуска pod. local-demo-key учебный, не настоящий пароль.

## ДЗ 13 — CI/CD

GitHub Actions выполняет проверку качества кода, тесты, обучение, экспорт, проверку Compose и сборку/HTTP smoke-тест Docker-образа. После push открыть вкладку Actions, проверить конкретный workflow и скачать артефакт с метриками.

## ДЗ 14 — Helm

```bash
bash scripts/hw08_15.sh helm
helm list -n spectraops-helm
```
Проверяется установка, обновление, откат и история релиза.

## ДЗ 15 — Airflow

```bash
docker compose -f compose.airflow.yaml up -d
docker compose -f compose.airflow.yaml logs airflow
```
Открыть http://localhost:8080, взять логин/пароль standalone из логов, запустить DAG spectra_etl. Четыре этапа: extract, file sensor, transform, load. Проверка результата:
```bash
docker compose -f compose.airflow.yaml exec airflow cat /opt/airflow/work/summary.json
```
Проверить состояния task instances в UI; расписание daily и retries=2 указаны в DAG.

## Воспроизводимость и ограничения

Синтетические данные не дают оснований для выводов о реальных веществах. Все результаты измеряются после запуска команд, фиксируются в reports и не подменяются выдуманными значениями. Локальный CPU — базовый режим; Kubernetes и Airflow требуют дополнительно установленного и работающего Docker.

## Быстрый порядок запуска

1. Сохранить текущий код первым коммитом в собственный репозиторий.
2. Выполнить `bash scripts/quick_start.sh` для первых проверок и DVC.
3. Добавить новый `uv.lock`, `.dvc`, `dvc.lock` и реальные отчёты в Git.
4. Выполнить `bash scripts/hw04_07.sh`; проверять сообщения об ошибках, не выдавать непрошедшие этапы за успешные.
5. Запускать контейнерные задания по разделам README, когда установлен Docker.

## Проверка инфраструктуры в GitHub Actions

Workflow **Infrastructure homework checks** запускает Docker Compose, Kind/Kubernetes,
Helm и Airflow непосредственно на Ubuntu runner. Это воспроизводимая альтернатива
локальной установке Docker Desktop. Вкладка Actions показывает фактический статус
каждого job, а после выполнения доступны лог-файлы в Artifacts. Неуспешные проверки
остаются видимыми; результаты не подменяются примерами.

## Подтверждённые результаты

Сводка выполненных проверок, ссылки на PR и реальные GitHub Actions runs:
[reports/verification.md](reports/verification.md).
