from __future__ import annotations

import json
from pathlib import Path

from ultralytics import YOLO


def run_evaluation(model_path: str, data_yaml: str, output_json: str = "artifacts/eval_metrics.json") -> dict:
    model = YOLO(model_path)
    metrics = model.val(data=data_yaml)
    report = {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
    }
    out = Path(output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
