from __future__ import annotations

from ultralytics import YOLO


def predict_image(model_path: str, image_path: str, conf: float = 0.25) -> str:
    model = YOLO(model_path)
    results = model.predict(source=image_path, conf=conf, save=True, project="artifacts", name="predictions")
    return str(results[0].save_dir)
