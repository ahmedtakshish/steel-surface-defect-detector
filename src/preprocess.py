"""OpenCV CLAHE preprocessing, Pascal VOC -> YOLO parser, and leakage-free NEU-DET splitter."""

from __future__ import annotations

import argparse
import json
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:  # pragma: no cover - fallback only if opencv is absent
    cv2 = None  # type: ignore[assignment]

try:
    import yaml
except ImportError:  # pragma: no cover - fallback only if PyYAML is absent
    yaml = None  # type: ignore[assignment]

NEU_CLASSES: tuple[str, ...] = (
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
)
CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(NEU_CLASSES)}

_CLASS_ALIASES: dict[str, str] = {
    "crazing": "crazing",
    "cr": "crazing",
    "inclusion": "inclusion",
    "in": "inclusion",
    "patches": "patches",
    "pa": "patches",
    "pitted_surface": "pitted_surface",
    "pitted-surface": "pitted_surface",
    "pitted surface": "pitted_surface",
    "ps": "pitted_surface",
    "rolled-in_scale": "rolled-in_scale",
    "rolled_in_scale": "rolled-in_scale",
    "rolled in scale": "rolled-in_scale",
    "rs": "rolled-in_scale",
    "scratches": "scratches",
    "sc": "scratches",
}

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp"})
_STEM_PATTERN = re.compile(r"^(?P<cls>.+?)[_-](?P<idx>\d+)$")


def normalize_class_name(raw_name: str) -> str:
    """Normalize NEU-DET class labels across annotation and filename variants."""
    cleaned = raw_name.strip().lower()
    if cleaned in _CLASS_ALIASES:
        return _CLASS_ALIASES[cleaned]
    raise ValueError(f"Unknown NEU-DET class label: {raw_name!r}")


def _to_grayscale_uint8(image: np.ndarray, input_color_space: str) -> np.ndarray:
    """Convert an input image array to 2D uint8 grayscale."""
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 2:
        return arr
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")

    channels = arr.shape[2]
    if channels == 1:
        return arr[:, :, 0]

    color_space = input_color_space.upper()
    if cv2 is not None:
        if channels == 4:
            code = cv2.COLOR_BGRA2GRAY if color_space == "BGR" else cv2.COLOR_RGBA2GRAY
        elif color_space == "BGR":
            code = cv2.COLOR_BGR2GRAY
        elif color_space == "RGB":
            code = cv2.COLOR_RGB2GRAY
        else:
            raise ValueError(f"Unsupported input_color_space: {input_color_space!r}")
        return cv2.cvtColor(arr, code)

    rgb = arr[:, :, :3]
    if color_space == "BGR":
        rgb = rgb[:, :, ::-1]
    elif color_space != "RGB":
        raise ValueError(f"Unsupported input_color_space: {input_color_space!r}")
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    return np.clip(lum, 0, 255).astype(np.uint8)


def _clahe_numpy_fallback(gray: np.ndarray, clip_limit: float, tile_grid_size: tuple[int, int]) -> np.ndarray:
    """Pure-NumPy local histogram equalization fallback when OpenCV is unavailable."""
    h, w = gray.shape
    rows, cols = tile_grid_size
    tile_h = max(1, h // max(1, rows))
    tile_w = max(1, w // max(1, cols))
    out = np.empty_like(gray, dtype=np.float32)

    for r in range(0, h, tile_h):
        r_end = min(h, r + tile_h)
        for c in range(0, w, tile_w):
            c_end = min(w, c + tile_w)
            patch = gray[r:r_end, c:c_end]
            hist = np.bincount(patch.ravel(), minlength=256).astype(np.float32)
            limit = max(1.0, clip_limit * (patch.size / 256.0))
            excess = np.maximum(hist - limit, 0.0).sum()
            hist = np.minimum(hist, limit) + excess / 256.0
            cdf = np.cumsum(hist)
            cdf = (cdf - cdf.min()) / max(1e-6, cdf.max() - cdf.min()) * 255.0
            out[r:r_end, c:c_end] = cdf[patch]

    blended = 0.75 * out + 0.25 * gray.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
    input_color_space: str = "RGB",
) -> np.ndarray:
    """Enhance uneven industrial steel lighting via OpenCV CLAHE and return 3-channel RGB.

    Args:
        image: Input grayscale, RGB, or BGR image array.
        clip_limit: Contrast limiting threshold passed to ``cv2.createCLAHE``.
        tile_grid_size: Grid size ``(rows, cols)`` passed to ``cv2.createCLAHE``.
        input_color_space: ``"RGB"`` (e.g., PIL/Streamlit) or ``"BGR"`` (e.g., ``cv2.imread``).

    Returns:
        A 3-channel ``uint8`` RGB numpy array ready for YOLOv8 inference/training.
    """
    gray = _to_grayscale_uint8(image, input_color_space=input_color_space)
    if cv2 is not None:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        enhanced = clahe.apply(gray)
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)

    enhanced = _clahe_numpy_fallback(gray, clip_limit=clip_limit, tile_grid_size=tile_grid_size)
    return np.stack([enhanced, enhanced, enhanced], axis=-1)


def parse_voc_xml(
    xml_path: Path,
    image_width: int | None = None,
    image_height: int | None = None,
) -> list[tuple[int, float, float, float, float]]:
    """Parse a Pascal VOC XML annotation file into normalized YOLO bounding boxes.

    Returns:
        List of ``(class_id, x_center, y_center, width, height)`` tuples normalized to ``[0, 1]``.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size_node = root.find("size")
    xml_w = int(float(size_node.findtext("width", "0"))) if size_node is not None else 0
    xml_h = int(float(size_node.findtext("height", "0"))) if size_node is not None else 0

    width = image_width if image_width and image_width > 0 else xml_w
    height = image_height if image_height and image_height > 0 else xml_h
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions ({width}x{height}) for {xml_path}")

    yolo_boxes: list[tuple[int, float, float, float, float]] = []
    for obj in root.findall("object"):
        raw_name = obj.findtext("name", "")
        if not raw_name.strip():
            continue
        cls_name = normalize_class_name(raw_name)
        cls_id = CLASS_TO_ID[cls_name]

        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue

        xmin = max(0.0, min(float(width), float(bndbox.findtext("xmin", "0"))))
        ymin = max(0.0, min(float(height), float(bndbox.findtext("ymin", "0"))))
        xmax = max(0.0, min(float(width), float(bndbox.findtext("xmax", "0"))))
        ymax = max(0.0, min(float(height), float(bndbox.findtext("ymax", "0"))))

        if xmax <= xmin or ymax <= ymin:
            continue

        x_center = ((xmin + xmax) / 2.0) / width
        y_center = ((ymin + ymax) / 2.0) / height
        box_w = (xmax - xmin) / width
        box_h = (ymax - ymin) / height
        yolo_boxes.append((cls_id, x_center, y_center, box_w, box_h))

    return yolo_boxes


def extract_class_and_index(stem: str) -> tuple[str, int]:
    """Extract normalized NEU class name and 1-based sample index from a filename stem."""
    match = _STEM_PATTERN.match(stem.strip())
    if not match:
        raise ValueError(f"Filename stem does not match '<class>_<index>': {stem!r}")
    cls_name = normalize_class_name(match.group("cls"))
    index = int(match.group("idx"))
    return cls_name, index


def resolve_split(image_index: int) -> str:
    """Assign leakage-free block-wise split: 1-240 train, 241-270 val, 271-300 test."""
    if 1 <= image_index <= 240:
        return "train"
    if 241 <= image_index <= 270:
        return "val"
    if 271 <= image_index <= 300:
        return "test"
    raise ValueError(f"Expected NEU-DET index in [1, 300], got {image_index}")


def _discover_pairs(raw_dir: Path) -> list[tuple[Path, Path | None]]:
    """Recursively match NEU-DET images with Pascal VOC XML files by stem."""
    images_by_stem: dict[str, Path] = {}
    xmls_by_stem: dict[str, Path] = {}

    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        stem_key = path.stem.lower()
        if suffix in IMAGE_EXTENSIONS and stem_key not in images_by_stem:
            images_by_stem[stem_key] = path
        elif suffix == ".xml" and stem_key not in xmls_by_stem:
            xmls_by_stem[stem_key] = path

    return [(img_path, xmls_by_stem.get(stem)) for stem, img_path in sorted(images_by_stem.items())]


def _write_dataset_yaml(yaml_path: Path, dataset_root: Path) -> None:
    """Write Ultralytics-compatible dataset.yaml configuration."""
    payload = {
        "path": str(dataset_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(NEU_CLASSES),
        "names": {idx: name for idx, name in enumerate(NEU_CLASSES)},
    }
    if yaml is not None:
        yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        return

    lines = [
        f"path: {payload['path']}",
        f"train: {payload['train']}",
        f"val: {payload['val']}",
        f"test: {payload['test']}",
        f"nc: {payload['nc']}",
        "names:",
    ]
    for idx, name in enumerate(NEU_CLASSES):
        lines.append(f"  {idx}: {name}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read_rgb_image(image_path: Path) -> np.ndarray:
    """Read an image file from disk as an RGB uint8 numpy array."""
    if cv2 is not None:
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to read image: {image_path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    with Image.open(image_path) as img:
        return np.array(img.convert("RGB"), dtype=np.uint8)


def _save_rgb_image(rgb: np.ndarray, dest_path: Path) -> None:
    """Write an RGB uint8 numpy array to disk."""
    if cv2 is not None:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(dest_path), bgr):
            raise OSError(f"Failed to write image: {dest_path}")
        return
    Image.fromarray(rgb, mode="RGB").save(dest_path)


def prepare_dataset(
    raw_dir: Path,
    output_dir: Path = Path("data"),
    use_clahe: bool = True,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> dict[str, object]:
    """Preprocess NEU-DET images, convert XML annotations, and build block-wise YOLO splits."""
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    for split in ("train", "val", "test"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    pairs = _discover_pairs(raw_dir)
    if not pairs:
        raise RuntimeError(f"No images found inside {raw_dir}")

    split_counts: dict[str, dict[str, int]] = {
        split: {cls_name: 0 for cls_name in NEU_CLASSES} for split in ("train", "val", "test")
    }
    total_boxes = defaultdict(int)
    skipped_files: list[str] = []

    for img_path, xml_path in pairs:
        try:
            cls_name, idx = extract_class_and_index(img_path.stem)
            split = resolve_split(idx)
        except ValueError:
            skipped_files.append(img_path.name)
            continue

        rgb = _read_rgb_image(img_path)
        height, width = rgb.shape[:2]

        if use_clahe:
            processed = apply_clahe(
                rgb,
                clip_limit=clip_limit,
                tile_grid_size=tile_grid_size,
                input_color_space="RGB",
            )
        else:
            processed = rgb

        canonical_stem = f"{cls_name}_{idx}"
        out_img = output_dir / "images" / split / f"{canonical_stem}.jpg"
        out_lbl = output_dir / "labels" / split / f"{canonical_stem}.txt"
        _save_rgb_image(processed, out_img)

        yolo_lines: list[str] = []
        if xml_path is not None and xml_path.exists():
            boxes = parse_voc_xml(xml_path, image_width=width, image_height=height)
            for cls_id, xc, yc, bw, bh in boxes:
                yolo_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                total_boxes[split] += 1

        out_lbl.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
        split_counts[split][cls_name] += 1

    yaml_path = output_dir / "dataset.yaml"
    _write_dataset_yaml(yaml_path, output_dir)

    summary = {
        "dataset_yaml": str(yaml_path),
        "clahe_enabled": use_clahe,
        "clip_limit": clip_limit,
        "tile_grid_size": list(tile_grid_size),
        "split_counts": split_counts,
        "split_totals": {s: sum(c.values()) for s, c in split_counts.items()},
        "box_totals": dict(total_boxes),
        "skipped_files": skipped_files,
    }
    (output_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for dataset preprocessing."""
    parser = argparse.ArgumentParser(
        description="Preprocess NEU-DET with OpenCV CLAHE and leakage-free block-wise YOLO splits."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        required=True,
        help="Path to raw NEU-DET directory containing images and Pascal VOC XML files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Destination directory for YOLO images/, labels/, and dataset.yaml (default: data).",
    )
    parser.add_argument(
        "--clip-limit",
        type=float,
        default=2.0,
        help="CLAHE clipLimit parameter (default: 2.0).",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=8,
        help="CLAHE tileGridSize N for (N, N) grid (default: 8).",
    )
    parser.add_argument(
        "--no-clahe",
        action="store_true",
        help="Disable CLAHE enhancement during preprocessing (for ablation comparisons).",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    """CLI entrypoint for NEU-DET preprocessing."""
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    summary = prepare_dataset(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        use_clahe=not args.no_clahe,
        clip_limit=args.clip_limit,
        tile_grid_size=(args.tile_size, args.tile_size),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
