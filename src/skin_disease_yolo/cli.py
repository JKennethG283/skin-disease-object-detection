from __future__ import annotations

import argparse

from .config import load_train_config
from .evaluate import run_evaluation
from .infer import predict_image
from .train import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Skin disease YOLO workflow")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--config", default="configs/train.yaml")

    eval_parser = subparsers.add_parser("evaluate")
    eval_parser.add_argument("--model-path", required=True)
    eval_parser.add_argument("--data-yaml", required=True)
    eval_parser.add_argument("--output-json", default="artifacts/eval_metrics.json")

    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("--model-path", required=True)
    predict_parser.add_argument("--image-path", required=True)
    predict_parser.add_argument("--conf", type=float, default=0.25)

    args = parser.parse_args()
    if args.command == "train":
        cfg = load_train_config(args.config)
        print(run_training(cfg))
    elif args.command == "evaluate":
        print(run_evaluation(args.model_path, args.data_yaml, args.output_json))
    else:
        print(predict_image(args.model_path, args.image_path, args.conf))


if __name__ == "__main__":
    main()
