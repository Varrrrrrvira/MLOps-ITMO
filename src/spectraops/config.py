"""Read reproducible parameters from YAML."""

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str = "params.yaml") -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("Invalid YAML configuration")
    return config
