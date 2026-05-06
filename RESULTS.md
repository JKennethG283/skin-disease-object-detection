# Results Log

Use this file to keep a concise experiment timeline.

## Baseline training snapshot (YOLO notebook)
- Run ID / name: Assignment 3 YOLO segmentation baseline
- Dataset: 589 validation images / 2515 instances (as reported by notebook logs)
- Model checkpoint: notebook training run (`best.pt` in run directory)
- Epochs / image size: up to 300 planned, metrics snapshot shown around epoch 42, `imgsz=640`
- Box Precision: 0.663
- Box Recall: 0.666
- Box mAP@50: 0.696
- Box mAP@50-95: 0.418
- Error analysis notes:
  - Training logs indicate multiple invalid labels ("non-normalized or out of bounds coordinates") were skipped.
  - Label cleanup/validation is likely the highest-impact next quality improvement.

## Follow-up snapshot (next epoch)
- Epoch: 43
- Box Precision/Recall/mAP50/mAP50-95: 0.662 / 0.673 / 0.684 / 0.403
- Indicates normal epoch-to-epoch variance around the baseline above.

## Current status
- Project converted from a notebook-only workflow into reusable package modules and CLI.
- Evaluation metrics are exported to `artifacts/eval_metrics.json`.
