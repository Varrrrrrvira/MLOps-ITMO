"""Reproducible ETL on deterministic synthetic spectroscopy measurements."""

import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

from airflow.decorators import dag, task
from airflow.sensors.filesystem import FileSensor

WORK = Path("/opt/airflow/work")


@dag(
    dag_id="spectra_etl",
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(seconds=30)},
    tags=["spectroscopy", "mlops"],
)
def spectra_etl():
    @task
    def extract():
        WORK.mkdir(parents=True, exist_ok=True)
        with (WORK / "raw.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["sample", "absorbance"])
            writer.writerows([["A", 0.20], ["B", 0.44], ["C", ""], ["D", 0.8], ["E", -0.1]])

    sensor = FileSensor(
        task_id="wait_for_csv",
        filepath=str(WORK / "raw.csv"),
        fs_conn_id="fs_default",
        poke_interval=5,
        timeout=120,
    )

    @task
    def transform():
        rows = []
        with (WORK / "raw.csv").open() as f:
            for row in csv.DictReader(f):
                try:
                    absorbance = float(row["absorbance"])
                except (ValueError, TypeError):
                    continue
                if 0 <= absorbance <= 1:
                    rows.append(
                        {
                            "sample": row["sample"],
                            "concentration_relative": round(absorbance / 1.15, 4),
                        }
                    )
        return rows

    @task
    def load(rows):
        with (WORK / "clean.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["sample", "concentration_relative"])
            writer.writeheader()
            writer.writerows(rows)
        summary = {
            "rows": len(rows),
            "mean_concentration": sum(row["concentration_relative"] for row in rows) / len(rows),
        }
        (WORK / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary

    generated = extract()
    transformed = transform()
    generated >> sensor >> transformed
    load(transformed)


spectra_etl()
