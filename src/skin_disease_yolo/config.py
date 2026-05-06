from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class TrainConfig:
    data_yaml: str
    model: str = "yolov8n.pt"
    epochs: int = 30
    imgsz: int = 640
    project: str = "artifacts/runs"
    name: str = "baseline"


def load_train_config(config_path: str) -> TrainConfig:
    payload = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    return TrainConfig(**payload)
