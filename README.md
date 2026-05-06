# Skin Disease Detection (YOLO Workflow)

Production-style computer vision workflow for skin lesion detection using Ultralytics YOLO, with config-driven training, evaluation, and inference commands.

## Key results
- Baseline notebook snapshot (around epoch 42): **Box mAP@50 = 0.696**, **mAP@50-95 = 0.418**.
- Box precision/recall snapshot: **0.663 / 0.666**.
- Training logs surfaced invalid-label issues; data validation is identified as the top quality improvement step.

## Why this project matters
- Shows practical deep learning engineering with reproducible experiment configuration.
- Supports model training, mAP evaluation export, and image-level inference.
- Includes CI/testing scaffolding and documentation for safe portfolio presentation.

## Repository structure
- `src/skin_disease_yolo/` config loader, train/evaluate/infer modules, CLI
- `configs/train.yaml` experiment config
- `tests/` config smoke tests
- `scripts/` common PowerShell execution flows
- `.github/workflows/ci.yml` lint + tests

## Quickstart
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .
```

Train:
```bash
python -m skin_disease_yolo train --config configs/train.yaml
```

Evaluate:
```bash
python -m skin_disease_yolo evaluate --model-path artifacts/runs/baseline/weights/best.pt --data-yaml data/skin_lesions/data.yaml --output-json artifacts/eval_metrics.json
```

Predict:
```bash
python -m skin_disease_yolo predict --model-path artifacts/runs/baseline/weights/best.pt --image-path data/skin_lesions/sample.jpg --conf 0.25
```

## Dataset contract
- Raw image dataset is intentionally excluded from git due to size and licensing constraints.
- YOLO-compatible dataset YAML (`train`, `val`, `test`, `names`).
- Labels must be normalized and in-bounds.
- Add data validation before retraining if converting datasets.

## Safety and limitations
- Portfolio/research project only; not intended for diagnosis or treatment decisions.
- Dataset bias and annotation quality directly affect outcomes.
- Clinical deployment requires regulatory approval and clinical validation.

See `RESULTS.md` for experiment notes and tracking format.
