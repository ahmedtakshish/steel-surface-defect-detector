"""Streamlit Web Application for the Industrial Steel Surface Defect Detection System."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from src.inference import (
    DEFECT_COLORS_RGB,
    DEFECT_QA_METADATA,
    InferenceResult,
    SteelDefectDetector,
)
from src.preprocess import NEU_CLASSES

SAMPLES_DIR = Path("assets/samples")
WEIGHTS_PATH = Path("weights/best.pt")
METRICS_DIR = Path("runs/metrics")


st.set_page_config(
    page_title="Steel Surface Defect Detection System",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background: radial-gradient(circle at top right, #162032 0%, #0b0f17 55%);
    }
    .hero-banner {
        background: linear-gradient(135deg, rgba(20, 29, 46, 0.95), rgba(15, 23, 42, 0.92));
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-left: 5px solid #38bdf8;
        border-radius: 10px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        color: #94a3b8;
        font-size: 0.95rem;
        margin: 0;
    }
    .status-pill {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-top: 0.55rem;
    }
    .pill-live {
        background: rgba(16, 185, 129, 0.16);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.45);
    }
    .pill-demo {
        background: rgba(245, 158, 11, 0.16);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.45);
    }
    .kpi-card {
        background: rgba(19, 26, 38, 0.9);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
    }
    .kpi-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #f1f5f9;
    }
    .qa-card {
        background: rgba(19, 26, 38, 0.92);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
    }
    .sev-badge {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
    }
    .sev-Critical { background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.45); }
    .sev-High { background: rgba(249, 115, 22, 0.2); color: #fb923c; border: 1px solid rgba(249, 115, 22, 0.45); }
    .sev-Moderate { background: rgba(250, 204, 21, 0.18); color: #facc15; border: 1px solid rgba(250, 204, 21, 0.4); }
    .sev-Low { background: rgba(34, 197, 94, 0.18); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.4); }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_detector(weights_exists: bool) -> SteelDefectDetector:
    """Cache the loaded detector; cache key invalidates automatically if weights/best.pt appears."""
    _ = weights_exists
    return SteelDefectDetector(weights_path=WEIGHTS_PATH)


def _load_sample_images() -> dict[str, Path]:
    samples: dict[str, Path] = {}
    for cls_name in NEU_CLASSES:
        candidate = SAMPLES_DIR / f"{cls_name}.png"
        if candidate.exists():
            samples[cls_name] = candidate
    return samples


def _image_to_png_bytes(rgb_array) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb_array, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _render_sidebar(samples: dict[str, Path]) -> tuple[float, float, bool, bool, Image.Image | None, str | None]:
    st.sidebar.markdown("### ⚙️ Inspection Controls")

    conf_threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.15,
        max_value=0.90,
        value=0.35,
        step=0.05,
        help="Minimum confidence required to report a detected surface defect.",
    )
    iou_threshold = st.sidebar.slider(
        "NMS IoU Threshold",
        min_value=0.20,
        max_value=0.80,
        value=0.45,
        step=0.05,
        help="Intersection-over-Union threshold for Non-Maximum Suppression.",
    )

    use_clahe = st.sidebar.toggle(
        "Enable OpenCV CLAHE Preprocessing",
        value=True,
        help="Apply CLAHE (clipLimit=2.0, tileGridSize=(8, 8)) to normalize uneven factory lighting.",
    )
    show_comparison = st.sidebar.toggle(
        "Show Raw vs CLAHE Comparison",
        value=True,
        help="Display side-by-side comparison between raw steel surface and CLAHE-enhanced output.",
    )

    st.sidebar.divider()
    st.sidebar.markdown("### 📷 Surface Image Source")
    source_mode = st.sidebar.radio(
        "Choose Input Mode",
        options=("NEU-DET Sample Library", "Upload Inspection Image"),
        label_visibility="collapsed",
    )

    selected_image: Image.Image | None = None
    image_hint: str | None = None

    if source_mode == "NEU-DET Sample Library":
        if not samples:
            st.sidebar.warning("No sample PNGs found in `assets/samples/`. Run `python -m src.generate_samples`.")
        else:
            if "selected_sample" not in st.session_state or st.session_state["selected_sample"] not in samples:
                st.session_state["selected_sample"] = next(iter(samples))

            st.sidebar.caption("Click any NEU-DET defect sample to inspect:")
            cols = st.sidebar.columns(2)
            for idx, cls_name in enumerate(samples):
                is_active = st.session_state["selected_sample"] == cls_name
                label = f"● {cls_name}" if is_active else cls_name
                if cols[idx % 2].button(label, key=f"sample_btn_{cls_name}", width="stretch"):
                    st.session_state["selected_sample"] = cls_name

            active_cls = st.session_state["selected_sample"]
            sample_path = samples[active_cls]
            selected_image = Image.open(sample_path).convert("RGB")
            image_hint = sample_path.name
    else:
        uploaded = st.sidebar.file_uploader(
            "Upload steel coil/strip image",
            type=["png", "jpg", "jpeg", "bmp"],
            help="Upload a grayscale or RGB surface inspection image.",
        )
        if uploaded is not None:
            selected_image = Image.open(uploaded).convert("RGB")
            image_hint = uploaded.name

    st.sidebar.divider()
    with st.sidebar.expander("NEU-DET Defect Classes (6)", expanded=False):
        for cls_name in NEU_CLASSES:
            rgb = DEFECT_COLORS_RGB[cls_name]
            hex_c = "#{:02x}{:02x}{:02x}".format(*rgb)
            sev = DEFECT_QA_METADATA[cls_name]["base_severity"]
            st.markdown(
                f"<span style='color:{hex_c}; font-weight:700;'>■</span> "
                f"<code>{cls_name}</code> — <em>{sev}</em>",
                unsafe_allow_html=True,
            )

    return conf_threshold, iou_threshold, use_clahe, show_comparison, selected_image, image_hint


def _render_kpis(result: InferenceResult) -> None:
    count = len(result.detections)
    top_defect = result.detections[0].defect_class if count > 0 else "None"
    top_conf = f"{result.detections[0].confidence * 100:.1f}%" if count > 0 else "—"
    disp_color = {
        "PASS": "#4ade80",
        "HOLD FOR QA REVIEW": "#facc15",
        "REJECT / REWORK": "#f87171",
    }.get(result.disposition, "#e2e8f0")

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Defects Detected</div>"
        f"<div class='kpi-value'>{count}</div></div>",
        unsafe_allow_html=True,
    )
    c2.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Dominant Defect</div>"
        f"<div class='kpi-value'>{top_defect} <span style='font-size:0.9rem;color:#94a3b8;'>({top_conf})</span></div></div>",
        unsafe_allow_html=True,
    )
    c3.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Coil QA Disposition</div>"
        f"<div class='kpi-value' style='color:{disp_color}; font-size:1.2rem;'>{result.disposition}</div></div>",
        unsafe_allow_html=True,
    )
    clahe_tag = "CLAHE ON" if result.use_clahe else "CLAHE OFF"
    c4.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Inference Latency</div>"
        f"<div class='kpi-value'>{result.latency_ms:.1f} ms <span style='font-size:0.8rem;color:#38bdf8;'>({clahe_tag})</span></div></div>",
        unsafe_allow_html=True,
    )


def _render_inspection_panels(result: InferenceResult, show_comparison: bool) -> None:
    st.markdown("#### 🔍 Visual Inspection Pipeline")
    if show_comparison:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.image(result.raw_image, caption="1. Raw Steel Surface", width="stretch")
        with col2:
            clahe_caption = (
                "2. OpenCV CLAHE (clipLimit=2.0, 8×8) — Active"
                if result.use_clahe
                else "2. OpenCV CLAHE Preview (Disabled for Inference)"
            )
            st.image(result.clahe_preview, caption=clahe_caption, width="stretch")
        with col3:
            st.image(
                result.annotated_image,
                caption=f"3. YOLOv8 Detections ({len(result.detections)} found)",
                width="stretch",
            )
    else:
        col1, col2 = st.columns(2)
        with col1:
            in_caption = (
                "Preprocessed Input (OpenCV CLAHE)" if result.use_clahe else "Raw Surface Input (CLAHE Off)"
            )
            st.image(result.preprocessed_image, caption=in_caption, width="stretch")
        with col2:
            st.image(
                result.annotated_image,
                caption=f"YOLOv8 Detections ({len(result.detections)} found)",
                width="stretch",
            )


def _render_detection_report(result: InferenceResult, image_hint: str | None) -> None:
    st.markdown("#### 📋 Detection Metadata & QA Recommendations")
    if not result.detections:
        st.success(
            "No surface defects exceeded the current confidence threshold. Surface passes automated optical inspection."
        )
    else:
        rows = [
            {
                "Defect Class": d.defect_class,
                "Confidence (%)": round(d.confidence * 100, 1),
                "BBox [x1, y1, x2, y2]": str(d.bbox),
                "Area (%)": d.area_pct,
                "Severity": d.severity,
                "Recommended QA Action": d.qa_action,
            }
            for d in result.detections
        ]
        df = pd.DataFrame(rows)
        st.dataframe(df, width="stretch", hide_index=True)

        for idx, det in enumerate(result.detections, start=1):
            st.markdown(
                f"<div class='qa-card' style='border-left: 4px solid {det.color_hex};'>"
                f"<div style='display:flex; justify-content:space-between; align-items:center;'>"
                f"<strong>#{idx} &nbsp; {det.defect_class}</strong>"
                f"<span class='sev-badge sev-{det.severity}'>{det.severity} · {det.confidence * 100:.1f}%</span>"
                f"</div>"
                f"<div style='color:#94a3b8; font-size:0.84rem; margin:0.3rem 0;'>"
                f"Bounding Box: <code>{det.bbox}</code> &nbsp;|&nbsp; Surface Area: <code>{det.area_pct}%</code>"
                f"</div>"
                f"<div style='color:#e2e8f0; font-size:0.9rem;'><strong>QA Action:</strong> {det.qa_action}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

        dl1, dl2 = st.columns(2)
        stem = Path(image_hint).stem if image_hint else "steel_surface"
        dl1.download_button(
            "⬇️ Download Annotated Inspection Image (PNG)",
            data=_image_to_png_bytes(result.annotated_image),
            file_name=f"{stem}_inspected.png",
            mime="image/png",
            width="stretch",
        )
        dl2.download_button(
            "⬇️ Download QA Inspection Report (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=f"{stem}_qa_report.csv",
            mime="text/csv",
            width="stretch",
        )


def _render_reference_tabs() -> None:
    tab1, tab2 = st.tabs(["📚 NEU-DET Defect Taxonomy", "📊 Training Pipeline & Metrics"])
    with tab1:
        taxonomy_rows = [
            {
                "Class": cls_name,
                "Base Severity": DEFECT_QA_METADATA[cls_name]["base_severity"],
                "Morphology": DEFECT_QA_METADATA[cls_name]["description"],
                "Standard QA Action": DEFECT_QA_METADATA[cls_name]["qa_action"],
            }
            for cls_name in NEU_CLASSES
        ]
        st.dataframe(pd.DataFrame(taxonomy_rows), width="stretch", hide_index=True)

    with tab2:
        st.markdown(
            """
            - **Dataset**: NEU Surface Defect Database (NEU-DET) — 1,800 grayscale images (`200×200`), 300 per class across 6 classes.
            - **Leakage-Free Block-Wise Split**: Samples `1–240` → `train` (1,440), `241–270` → `val` (180), `271–300` → `test` (180).
            - **Preprocessing**: OpenCV `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))` to normalize uneven rolling-mill illumination before 3-channel RGB YOLOv8n inference.
            - **Training**: `yolov8n.pt`, 30 epochs, `imgsz=200`, `batch=16` via `src/train.py` or `notebooks/train_colab.ipynb`.
            """
        )
        metrics_file = METRICS_DIR / "metrics.json"
        if metrics_file.exists():
            metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
            eval_block = metrics.get("test") or metrics.get("validation", {})
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("mAP@50", f"{eval_block.get('mAP50', 0):.3f}")
            m2.metric("mAP@50-95", f"{eval_block.get('mAP50_95', 0):.3f}")
            m3.metric("Precision", f"{eval_block.get('precision', 0):.3f}")
            m4.metric("Recall", f"{eval_block.get('recall', 0):.3f}")

            class_csv = METRICS_DIR / "class_metrics.csv"
            if class_csv.exists():
                st.dataframe(pd.read_csv(class_csv), width="stretch", hide_index=True)

            for cm_name in ("test_confusion_matrix_normalized.png", "confusion_matrix_normalized.png"):
                cm_path = METRICS_DIR / cm_name
                if cm_path.exists():
                    st.image(str(cm_path), caption="Normalized Confusion Matrix", width=560)
                    break
        else:
            st.info(
                "No local training metrics found in `runs/metrics/metrics.json` yet. "
                "Run `notebooks/train_colab.ipynb` on a T4 GPU or `python -m src.train` to populate live benchmarks."
            )


def main() -> None:
    samples = _load_sample_images()
    detector = get_detector(WEIGHTS_PATH.exists())

    pill_cls = "pill-live" if detector.mode == "custom_weights" else "pill-demo"
    st.markdown(
        f"<div class='hero-banner'>"
        f"<div class='hero-title'>⚙️ Steel Surface Defect Detection System</div>"
        f"<p class='hero-subtitle'>Real-time automated optical inspection for hot/cold-rolled steel strips using "
        f"OpenCV CLAHE illumination normalization &amp; Ultralytics YOLOv8 (NEU-DET 6-Class).</p>"
        f"<span class='status-pill {pill_cls}'>{detector.mode_description}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    conf_thresh, iou_thresh, use_clahe, show_comparison, image, image_hint = _render_sidebar(samples)

    if image is None:
        st.info("Select a NEU-DET sample from the sidebar or upload a steel surface image to begin inspection.")
        _render_reference_tabs()
        return

    result = detector.predict(
        image=image,
        conf_threshold=conf_thresh,
        iou_threshold=iou_thresh,
        use_clahe=use_clahe,
        image_hint=image_hint,
    )

    _render_kpis(result)
    st.write("")
    _render_inspection_panels(result, show_comparison=show_comparison)
    st.write("")
    _render_detection_report(result, image_hint=image_hint)
    st.divider()
    _render_reference_tabs()


if __name__ == "__main__":
    main()
