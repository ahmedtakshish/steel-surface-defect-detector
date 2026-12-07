"""YOLOv8 inference pipeline, OpenCV annotation, and QA metadata for NEU-DET steel defects."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from src.preprocess import CLASS_TO_ID, NEU_CLASSES, apply_clahe

try:
    import cv2
except ImportError:  # pragma: no cover - fallback only if opencv is absent
    cv2 = None  # type: ignore[assignment]


# High-contrast RGB color palette per NEU-DET defect class
DEFECT_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "crazing": (255, 159, 28),          # Amber
    "inclusion": (239, 71, 111),        # Crimson
    "patches": (6, 214, 160),           # Teal
    "pitted_surface": (168, 85, 247),   # Violet
    "rolled-in_scale": (250, 204, 21),  # Gold
    "scratches": (56, 189, 248),        # Sky Blue
}

DEFECT_QA_METADATA: dict[str, dict[str, str]] = {
    "crazing": {
        "base_severity": "Critical",
        "description": "Network of fine surface micro-fissures caused by thermal stress or rolling tension.",
        "qa_action": "Quarantine coil; perform dye-penetrant / ultrasonic crack depth check and review hot-strip cooling gradient.",
    },
    "inclusion": {
        "base_severity": "Critical",
        "description": "Non-metallic slag or oxide impurity embedded near the steel surface.",
        "qa_action": "Reject affected sheet segment for structural/forming grades; audit tundish filtration & continuous casting flux.",
    },
    "patches": {
        "base_severity": "Moderate",
        "description": "Irregular mottled oxide or scale patches across the rolled strip.",
        "qa_action": "Route to pickling / surface re-conditioning line; verify descaling spray header pressure.",
    },
    "pitted_surface": {
        "base_severity": "High",
        "description": "Clustered localized corrosion cavities or roll-imprinted surface pits.",
        "qa_action": "Hold batch for profilometer depth measurement; inspect work-roll surface wear and acid bath inhibitors.",
    },
    "rolled-in_scale": {
        "base_severity": "High",
        "description": "Mill oxide scale pressed into the steel substrate during hot/cold rolling passes.",
        "qa_action": "Downgrade coil to non-exposed grade or trim affected tail; calibrate high-pressure descaler nozzles.",
    },
    "scratches": {
        "base_severity": "Moderate",
        "description": "Linear mechanical abrasion grooves from guide rollers, coiler tension, or handling.",
        "qa_action": "Inspect conveyor guides and pinch rolls for burrs; polish or downgrade if depth exceeds tolerance.",
    },
}

SEVERITY_RANK: dict[str, int] = {"Low": 1, "Moderate": 2, "High": 3, "Critical": 4}


@dataclass(slots=True)
class DefectDetection:
    """Structured metadata for a single detected steel surface defect."""

    defect_class: str
    class_id: int
    confidence: float
    bbox: list[int]
    area_pct: float
    severity: str
    qa_action: str
    color_hex: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class InferenceResult:
    """Full output bundle returned to the Streamlit UI or downstream consumers."""

    detections: list[DefectDetection]
    raw_image: np.ndarray
    preprocessed_image: np.ndarray
    clahe_preview: np.ndarray
    annotated_image: np.ndarray
    mode: str
    mode_description: str
    use_clahe: bool
    latency_ms: float
    disposition: str


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def _compute_severity(defect_class: str, confidence: float, area_pct: float) -> str:
    """Adjust base metallurgical severity using defect footprint and detection confidence."""
    meta = DEFECT_QA_METADATA.get(defect_class, {"base_severity": "Moderate"})
    base = meta["base_severity"]
    if base == "Moderate" and (area_pct >= 12.0 or (area_pct >= 6.0 and confidence >= 0.75)):
        return "High"
    if base == "High" and area_pct >= 18.0 and confidence >= 0.70:
        return "Critical"
    if base == "Moderate" and area_pct < 1.5 and confidence < 0.50:
        return "Low"
    return base


def _compute_disposition(detections: list[DefectDetection]) -> str:
    if not detections:
        return "PASS"
    max_rank = max(SEVERITY_RANK.get(d.severity, 2) for d in detections)
    if max_rank >= 4:
        return "REJECT / REWORK"
    if max_rank >= 2:
        return "HOLD FOR QA REVIEW"
    return "PASS"


def _ensure_rgb_uint8(image: np.ndarray | Image.Image) -> np.ndarray:
    """Convert PIL Image or numpy array to 3-channel RGB uint8 array."""
    if isinstance(image, Image.Image):
        return np.array(image.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        return np.stack([arr, arr, arr], axis=-1)
    if arr.shape[2] == 1:
        return np.repeat(arr, 3, axis=2)
    if arr.shape[2] >= 3:
        return arr[:, :, :3]
    raise ValueError(f"Unsupported image shape: {arr.shape}")


def draw_detections(image_rgb: np.ndarray, detections: list[DefectDetection]) -> np.ndarray:
    """Draw crisp, color-coded OpenCV bounding boxes, labels, and confidence percentages."""
    h, w = image_rgb.shape[:2]
    # Upscale small 200x200 industrial patches so OpenCV labels render sharply
    scale = max(1, int(round(600 / max(h, w)))) if max(h, w) < 480 else 1
    out_w, out_h = w * scale, h * scale

    if cv2 is not None:
        if scale > 1:
            canvas_rgb = cv2.resize(image_rgb, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
        else:
            canvas_rgb = image_rgb.copy()

        canvas_bgr = cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2BGR)
        thickness = max(2, int(round(min(out_w, out_h) / 240)))
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.48, min(0.85, min(out_w, out_h) / 900.0))

        for det in detections:
            x1, y1, x2, y2 = [coord * scale for coord in det.bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(out_w - 1, x2), min(out_h - 1, y2)

            rgb = DEFECT_COLORS_RGB.get(det.defect_class, (56, 189, 248))
            bgr = (rgb[2], rgb[1], rgb[0])
            cv2.rectangle(canvas_bgr, (x1, y1), (x2, y2), bgr, thickness)

            label = f"{det.defect_class} {det.confidence * 100:.1f}%"
            (tw, th), baseline = cv2.getTextSize(label, font, font_scale, max(1, thickness - 1))
            pad = 6
            box_h = th + baseline + pad
            label_y1 = max(0, y1 - box_h) if y1 - box_h >= 0 else min(out_h - box_h, y1)
            label_y2 = label_y1 + box_h
            label_x2 = min(out_w - 1, x1 + tw + pad * 2)

            cv2.rectangle(canvas_bgr, (x1, label_y1), (label_x2, label_y2), bgr, -1)
            lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            text_bgr = (15, 23, 42) if lum > 155 else (255, 255, 255)
            cv2.putText(
                canvas_bgr,
                label,
                (x1 + pad, label_y2 - baseline - 3),
                font,
                font_scale,
                text_bgr,
                max(1, thickness - 1),
                cv2.LINE_AA,
            )

        return cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)

    # PIL fallback only when OpenCV is not installed
    pil_img = Image.fromarray(image_rgb, mode="RGB")
    if scale > 1:
        pil_img = pil_img.resize((out_w, out_h), resample=Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(pil_img)
    for det in detections:
        x1, y1, x2, y2 = [coord * scale for coord in det.bbox]
        rgb = DEFECT_COLORS_RGB.get(det.defect_class, (56, 189, 248))
        draw.rectangle([x1, y1, x2, y2], outline=rgb, width=3)
        label = f"{det.defect_class} {det.confidence * 100:.1f}%"
        ly1 = max(0, y1 - 20)
        draw.rectangle([x1, ly1, min(out_w - 1, x1 + len(label) * 7 + 10), ly1 + 20], fill=rgb)
        draw.text((x1 + 5, ly1 + 4), label, fill=(15, 23, 42))
    return np.asarray(pil_img, dtype=np.uint8)


def _demo_detect_image_aware(
    image_rgb: np.ndarray,
    conf_threshold: float,
    image_hint: str | None = None,
) -> list[DefectDetection]:
    """Generate deterministic, image-aware synthetic NEU-DET detections when weights/best.pt is absent."""
    h, w = image_rgb.shape[:2]
    gray = np.mean(image_rgb.astype(np.float32), axis=2)

    # Estimate local anomaly intensity (dark inclusions/pits/cracks + sharp edges)
    med = float(np.median(gray))
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    anomaly_map = np.maximum(0.0, med - gray) * 0.8 + (gx + gy) * 0.55

    # Determine dominant defect class from filename hint or texture signature
    hinted_class: str | None = None
    if image_hint:
        low_hint = image_hint.lower()
        for cls_name in NEU_CLASSES:
            if cls_name in low_hint:
                hinted_class = cls_name
                break

    if hinted_class is None:
        # Simple morphological heuristic across directional gradients & dark-spot ratio
        dark_ratio = float(np.mean(gray < (med - 28.0)))
        edge_energy = float(np.mean(gx + gy))
        if edge_energy > 26.0 and dark_ratio < 0.08:
            hinted_class = "scratches"
        elif dark_ratio > 0.14:
            hinted_class = "patches"
        elif edge_energy > 20.0:
            hinted_class = "crazing"
        elif dark_ratio > 0.06:
            hinted_class = "rolled-in_scale"
        elif float(np.std(gray)) > 24.0:
            hinted_class = "pitted_surface"
        else:
            hinted_class = "inclusion"

    # Find up to 2–3 high-anomaly regions via sliding grid cells
    grid = 5
    cell_h, cell_w = max(1, h // grid), max(1, w // grid)
    candidates: list[tuple[float, int, int, int, int]] = []
    for r in range(grid):
        for c in range(grid):
            y1, y2 = r * cell_h, min(h, (r + 1) * cell_h)
            x1, x2 = c * cell_w, min(w, (c + 1) * cell_w)
            score = float(np.percentile(anomaly_map[y1:y2, x1:x2], 88))
            candidates.append((score, x1, y1, x2, y2))

    candidates.sort(key=lambda item: item[0], reverse=True)

    # Class-specific bounding-box proportions matching NEU-DET defect morphology
    box_presets: dict[str, list[tuple[list[int], float]]] = {
        "crazing": [([26, 28, 174, 172], 0.86)],
        "inclusion": [([52, 28, 92, 108], 0.89), ([114, 94, 150, 162], 0.78)],
        "patches": [([34, 46, 114, 122], 0.84), ([108, 106, 176, 172], 0.72)],
        "pitted_surface": [([44, 52, 114, 126], 0.85), ([106, 94, 172, 164], 0.74)],
        "rolled-in_scale": [([34, 42, 134, 84], 0.82), ([78, 92, 172, 130], 0.71), ([28, 132, 120, 168], 0.63)],
        "scratches": [([18, 32, 182, 162], 0.91), ([88, 18, 118, 182], 0.68)],
    }

    detections: list[DefectDetection] = []
    if image_hint and hinted_class in box_presets and w == 200 and h == 200:
        raw_boxes = box_presets[hinted_class]
    else:
        raw_boxes = []
        top_score = max(1e-5, candidates[0][0])
        for idx, (score, cx1, cy1, cx2, cy2) in enumerate(candidates[:3]):
            pad_x = max(8, int(w * 0.08))
            pad_y = max(8, int(h * 0.08))
            bx1 = max(4, cx1 - pad_x)
            by1 = max(4, cy1 - pad_y)
            bx2 = min(w - 4, cx2 + pad_x)
            by2 = min(h - 4, cy2 + pad_y)
            conf = round(float(np.clip(0.58 + 0.30 * (score / top_score) - idx * 0.09, 0.25, 0.92)), 4)
            raw_boxes.append(([bx1, by1, bx2, by2], conf))

    for bbox, conf in raw_boxes:
        if conf < conf_threshold:
            continue
        x1, y1, x2, y2 = bbox
        area_pct = round(((x2 - x1) * (y2 - y1)) / max(1, w * h) * 100.0, 2)
        severity = _compute_severity(hinted_class, conf, area_pct)
        qa_action = DEFECT_QA_METADATA[hinted_class]["qa_action"]
        rgb = DEFECT_COLORS_RGB[hinted_class]
        detections.append(
            DefectDetection(
                defect_class=hinted_class,
                class_id=CLASS_TO_ID[hinted_class],
                confidence=round(conf, 4),
                bbox=[x1, y1, x2, y2],
                area_pct=area_pct,
                severity=severity,
                qa_action=qa_action,
                color_hex=_rgb_to_hex(rgb),
            )
        )

    detections.sort(key=lambda d: d.confidence, reverse=True)
    return detections


class SteelDefectDetector:
    """NEU-DET steel surface defect detector with CLAHE preprocessing and graceful fallback."""

    def __init__(
        self,
        weights_path: Path | str = Path("weights/best.pt"),
        fallback_weights: str | None = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.fallback_weights = fallback_weights
        self.model: Any = None
        self.mode: str = "demo_fallback"
        self.mode_description: str = (
            "Demo Mode (weights/best.pt not found — showing image-aware synthetic NEU-DET detections)"
        )
        self._load_model()

    def _load_model(self) -> None:
        try:
            from ultralytics import YOLO
        except ImportError:
            return

        if self.weights_path.exists():
            self.model = YOLO(str(self.weights_path))
            self.mode = "custom_weights"
            self.mode_description = f"Active Custom YOLOv8 Model ({self.weights_path.as_posix()})"
            return

        if self.fallback_weights:
            self.model = YOLO(self.fallback_weights)
            self.mode = "yolo_base"
            self.mode_description = (
                f"Base YOLOv8 Fallback ({self.fallback_weights} — generic pretrained weights)"
            )

    def predict(
        self,
        image: np.ndarray | Image.Image,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        use_clahe: bool = True,
        image_hint: str | None = None,
    ) -> InferenceResult:
        """Run optional CLAHE preprocessing, YOLOv8/fallback inference, and OpenCV annotation."""
        t0 = time.perf_counter()
        raw_rgb = _ensure_rgb_uint8(image)
        h, w = raw_rgb.shape[:2]

        clahe_rgb = apply_clahe(
            raw_rgb,
            clip_limit=2.0,
            tile_grid_size=(8, 8),
            input_color_space="RGB",
        )
        model_input = clahe_rgb if use_clahe else raw_rgb

        detections: list[DefectDetection] = []
        if self.model is not None and self.mode in ("custom_weights", "yolo_base"):
            results = self.model.predict(
                source=model_input,
                conf=conf_threshold,
                iou=iou_threshold,
                imgsz=max(200, ((max(h, w) + 31) // 32) * 32),
                verbose=False,
            )
            if results:
                res = results[0]
                names = getattr(res, "names", {}) or {}
                boxes = getattr(res, "boxes", None)
                if boxes is not None and len(boxes) > 0:
                    xyxy_arr = boxes.xyxy.cpu().numpy()
                    conf_arr = boxes.conf.cpu().numpy()
                    cls_arr = boxes.cls.cpu().numpy().astype(int)

                    for xyxy, conf_val, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                        x1 = int(max(0, min(w - 1, round(float(xyxy[0])))))
                        y1 = int(max(0, min(h - 1, round(float(xyxy[1])))))
                        x2 = int(max(0, min(w, round(float(xyxy[2])))))
                        y2 = int(max(0, min(h, round(float(xyxy[3])))))
                        if x2 <= x1 or y2 <= y1:
                            continue

                        raw_name = (
                            names.get(int(cls_id), f"class_{cls_id}")
                            if isinstance(names, dict)
                            else str(cls_id)
                        )
                        cls_name = raw_name if raw_name in DEFECT_QA_METADATA else NEU_CLASSES[int(cls_id) % len(NEU_CLASSES)]
                        conf_f = round(float(conf_val), 4)
                        area_pct = round(((x2 - x1) * (y2 - y1)) / max(1, w * h) * 100.0, 2)
                        severity = _compute_severity(cls_name, conf_f, area_pct)
                        qa_action = DEFECT_QA_METADATA.get(
                            cls_name, {"qa_action": "Inspect surface anomaly manually."}
                        )["qa_action"]
                        rgb = DEFECT_COLORS_RGB.get(cls_name, (56, 189, 248))

                        detections.append(
                            DefectDetection(
                                defect_class=cls_name,
                                class_id=int(cls_id),
                                confidence=conf_f,
                                bbox=[x1, y1, x2, y2],
                                area_pct=area_pct,
                                severity=severity,
                                qa_action=qa_action,
                                color_hex=_rgb_to_hex(rgb),
                            )
                        )
            detections.sort(key=lambda d: d.confidence, reverse=True)
        else:
            detections = _demo_detect_image_aware(
                model_input,
                conf_threshold=conf_threshold,
                image_hint=image_hint,
            )

        annotated_rgb = draw_detections(model_input, detections)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return InferenceResult(
            detections=detections,
            raw_image=raw_rgb,
            preprocessed_image=model_input,
            clahe_preview=clahe_rgb,
            annotated_image=annotated_rgb,
            mode=self.mode,
            mode_description=self.mode_description,
            use_clahe=use_clahe,
            latency_ms=latency_ms,
            disposition=_compute_disposition(detections),
        )


def load_detector(weights_path: Path | str = Path("weights/best.pt")) -> SteelDefectDetector:
    """Convenience loader for SteelDefectDetector."""
    return SteelDefectDetector(weights_path=weights_path)
