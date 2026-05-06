from pathlib import Path

from skin_disease_yolo.config import load_train_config


def test_load_train_config(tmp_path: Path) -> None:
    config_path = tmp_path / "train.yaml"
    config_path.write_text(
        "data_yaml: data/skin/data.yaml\nmodel: yolov8n.pt\nepochs: 1\nimgsz: 640\nproject: artifacts/runs\nname: test\n",
        encoding="utf-8",
    )
    cfg = load_train_config(str(config_path))
    assert cfg.epochs == 1
    assert cfg.model == "yolov8n.pt"
