"""Small helpers shared by the run scripts: logging, paths and saving."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from home_pricing_lab.demand import DemandModel

SIMULATED = "SIMULATED DATA. The numbers describe a made-up market, not real homes."
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format=LOG_FORMAT, datefmt="%H:%M:%S")


def read_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def save_tables(folder: Path, **tables: pd.DataFrame) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False, float_format="%.6f")


def save_json(path: Path, content: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def save_demand_model(path: Path, model: DemandModel) -> None:
    save_json(path, {"label": SIMULATED, "model": model.to_dict()})


def load_demand_model(path: str | Path) -> DemandModel:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return DemandModel.from_dict(raw["model"])
