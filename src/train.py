"""Train and evaluate YOLOv8 on the preprocessed NEU-DET steel surface defect dataset."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any, Iterable

from src.preprocess import NEU_CLASSES


def _safe_float(val: Any) -> float:
    try:
        return round(float(val), 6)
    except (TypeError, ValueError):
        return 0.0


def _extract_metrics_dict(val_results: Any) -> dict[str, Any]:
    """Extract mAP@50, mAP@50-95, Precision, Recall, and per-class AP from Ultralytics results."""
    box = getattr(val_results, "box", None)
    if box is None:
        return {}

    precision = _safe_float(getattr(box, "mp", 0.0))
    recall = _safe_float(getattr(box, "mr", 0.0))
    map50 = _safe_float(getattr(box, "map50", 0.0))
    map50_95 = _safe_float(getattr(box, "map", 0.0))
    f1 = (
        (2 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )

    per_class: list[dict[str, Any]] = []
    names = getattr(val_results, "names", {}) or {}
    ap50_data = getattr(box, "ap50", [])
    ap50_list = list(ap50_data) if len(ap50_data) > 0 else []
    p_list = list(getattr(box, "p", []) or [])
    r_list = list(getattr(box, "r", []) or [])

    for idx, cls_name in enumerate(NEU_CLASSES):
        resolved_name = (
            names.get(idx, cls_name) if isinstance(names, dict) else cls_name
        )
        per_class.append(
            {
                "class_id": idx,
                "class_name": resolved_name,
                "precision": _safe_float(p_list[idx]) if idx < len(p_list) else None,
                "recall": _safe_float(r_list[idx]) if idx < len(r_list) else None,
                "mAP50": _safe_float(ap50_list[idx]) if idx < len(ap50_list) else None,
                "mAP50_95": _safe_float(ap_list[idx]) if idx < len(ap_list) else None,
            }
        )

    return {
        "mAP50": map50,
        "mAP50_95": map50_95,
        "precision": precision,
        "recall": recall,
        "f1": round(f1, 6),
        "per_class": per_class,
    }


def _copy_metric_artifacts(
    src_dir: Path, metrics_dir: Path, prefix: str = ""
) -> list[str]:
    """Copy Ultralytics evaluation plots (confusion matrix, PR curves, etc.) to runs/metrics/."""
    copied: list[str] = []
    if not src_dir.exists():
        return copied

    artifact_names = (
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "PR_curve.png",
        "F1_curve.png",
        "P_curve.png",
        "R_curve.png",
        "results.png",
        "results.csv",
    )
    for filename in artifact_names:
        candidate = src_dir / filename
        if candidate.exists():
            dest_name = f"{prefix}{filename}" if prefix else filename
            shutil.copy2(candidate, metrics_dir / dest_name)
            copied.append(dest_name)
    return copied


def train_and_evaluate(
    data_yaml: Path = Path("data/dataset.yaml"),
    model_weights: str = "yolov8n.pt",
    epochs: int = 30,
    imgsz: int = 200,
    batch: int = 16,
    device: str = "",
    project: Path = Path("runs/train"),
    name: str = "neu_det_yolov8",
    weights_out: Path = Path("weights/best.pt"),
    metrics_dir: Path = Path("runs/metrics"),
    workers: int = 4,
    patience: int = 15,
    seed: int = 42,
) -> dict[str, Any]:
    """Train YOLOv8 on NEU-DET, export best.pt, and save val/test metrics and confusion matrix."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "ultralytics is required for training. Install dependencies via `pip install -r requirements.txt`."
        ) from exc

    data_yaml = Path(data_yaml)
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found at {data_yaml}. Run `python src/preprocess.py` first."
        )

    metrics_dir = Path(metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    weights_out = Path(weights_out)
    weights_out.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(model_weights)
    train_kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "project": str(project),
        "name": name,
        "workers": workers,
        "patience": patience,
        "seed": seed,
        "exist_ok": True,
        "plots": True,
    }
    if device:
        train_kwargs["device"] = device

    train_results = model.train(**train_kwargs)
    save_dir = Path(getattr(train_results, "save_dir", Path(project) / name))

    best_src = save_dir / "weights" / "best.pt"
    last_src = save_dir / "weights" / "last.pt"
    resolved_best = best_src if best_src.exists() else last_src
    if not resolved_best.exists():
        raise FileNotFoundError(
            f"Expected trained checkpoint in {save_dir / 'weights'}, found none."
        )

    shutil.copy2(resolved_best, weights_out)
    _copy_metric_artifacts(save_dir, metrics_dir, prefix="train_")

    best_model = YOLO(str(weights_out))
    val_kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "imgsz": imgsz,
        "batch": batch,
        "project": str(metrics_dir),
        "name": "val_eval",
        "exist_ok": True,
        "plots": True,
    }
    if device:
        val_kwargs["device"] = device

    val_res = best_model.val(split="val", **val_kwargs)
    val_metrics = _extract_metrics_dict(val_res)
    _copy_metric_artifacts(
        Path(getattr(val_res, "save_dir", metrics_dir / "val_eval")), metrics_dir
    )

    test_metrics: dict[str, Any] = {}
    yaml_text = data_yaml.read_text(encoding="utf-8")
    if "test:" in yaml_text:
        test_kwargs = dict(val_kwargs, name="test_eval")
        test_res = best_model.val(split="test", **test_kwargs)
        test_metrics = _extract_metrics_dict(test_res)
        _copy_metric_artifacts(
            Path(getattr(test_res, "save_dir", metrics_dir / "test_eval")),
            metrics_dir,
            prefix="test_",
        )

    summary = {
        "model": model_weights,
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "weights_path": str(weights_out),
        "validation": val_metrics,
        "test": test_metrics,
    }
    (metrics_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # Export flat per-class CSV for easy inspection
    primary_eval = test_metrics if test_metrics else val_metrics
    per_class_rows = primary_eval.get("per_class", [])
    if per_class_rows:
        csv_path = metrics_dir / "class_metrics.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "class_id",
                    "class_name",
                    "precision",
                    "recall",
                    "mAP50",
                    "mAP50_95",
                ],
            )
            writer.writeheader()
            writer.writerows(per_class_rows)

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for YOLOv8 training."""
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 on NEU-DET steel surface defects and export metrics."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/dataset.yaml"),
        help="Path to dataset.yaml",
    )
    parser.add_argument(
        "--model", type=str, default="yolov8n.pt", help="Base model or checkpoint path"
    )
    parser.add_argument(
        "--epochs", type=int, default=30, help="Number of training epochs (default: 30)"
    )
    parser.add_argument(
        "--imgsz", type=int, default=200, help="Input image size (default: 200)"
    )
    parser.add_argument(
        "--batch", type=int, default=16, help="Batch size (default: 16)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Device id e.g. '0' or 'cpu' (default: auto)",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=Path("runs/train"),
        help="Ultralytics run directory",
    )
    parser.add_argument(
        "--name", type=str, default="neu_det_yolov8", help="Run experiment name"
    )
    parser.add_argument(
        "--weights-out",
        type=Path,
        default=Path("weights/best.pt"),
        help="Destination for best.pt",
    )
    parser.add_argument(
        "--metrics-dir",
        type=Path,
        default=Path("runs/metrics"),
        help="Metrics & plot output dir",
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="DataLoader workers (default: 4)"
    )
    parser.add_argument(
        "--patience", type=int, default=15, help="Early stopping patience (default: 15)"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed (default: 42)"
    )
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    """CLI entrypoint for training and evaluation."""
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    summary = train_and_evaluate(
        data_yaml=args.data,
        model_weights=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        weights_out=args.weights_out,
        metrics_dir=args.metrics_dir,
        workers=args.workers,
        patience=args.patience,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
