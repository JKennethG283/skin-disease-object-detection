from __future__ import annotations

from ultralytics import YOLO

from .config import TrainConfig


def run_training(cfg: TrainConfig) -> str:
    model = YOLO(cfg.model)
    results = model.train(
        data=cfg.data_yaml,
        epochs=cfg.epochs,
        imgsz=cfg.imgsz,
        project=cfg.project,
        name=cfg.name,
    )
    return str(results.save_dir)
