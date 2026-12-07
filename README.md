# Industrial Steel Surface Defect Detection System

End-to-end Computer Vision quality-assurance pipeline built with **PyTorch**, **Ultralytics YOLOv8**, **OpenCV**, and **Streamlit**, engineered for the **NEU Surface Defect Database (NEU-DET)** across 6 steel surface defect classes:

- `crazing`
- `inclusion`
- `patches`
- `pitted_surface`
- `rolled-in_scale`
- `scratches`

---

## Project Architecture

```text
├── app.py                        # Dark/industrial Streamlit web application
├── requirements.txt              # Deployment dependencies (opencv-python-headless)
├── .streamlit/config.toml        # Industrial dark theme config
├── assets/samples/               # 6 realistic 200x200 grayscale steel surface PNGs
├── notebooks/train_colab.ipynb   # Ready-to-run Google Colab T4 GPU training notebook
├── src/
│   ├── preprocess.py             # OpenCV CLAHE, VOC XML -> YOLO parser, block-wise splitter
│   ├── train.py                  # YOLOv8n training & mAP/confusion-matrix evaluation CLI
│   ├── inference.py              # Weight loading, CLAHE preprocessing, OpenCV annotation & QA metadata
│   └── generate_samples.py       # Synthetic NEU-DET sample generator
└── weights/                      # Place trained best.pt here
```

---

## Key Technical Highlights

1. **Illumination Normalization (OpenCV CLAHE)**  
   Applies `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))` identically during training preprocessing and live inference, converting normalized grayscale back to 3-channel RGB to stabilize defect contrast under uneven factory lighting.
2. **Leakage-Free Block-Wise Dataset Splitting**  
   Because NEU-DET images are captured sequentially along steel coils (`1–300` per class), random splitting can leak near-identical adjacent frames across train/val/test. `src/preprocess.py` enforces deterministic block-wise splits per class:
   - `1–240` → `train` (1,440 images)
   - `241–270` → `val` (180 images)
   - `271–300` → `test` (180 images)
3. **Graceful Deployment & QA Decision Engine**  
   If `weights/best.pt` is present, `src/inference.py` runs live YOLOv8 inference; if absent, it gracefully falls back to image-aware demo detections so the Streamlit UI works immediately out of the box. Each detection outputs structured bounding boxes, confidence, area coverage, severity tier, and actionable metallurgical QA recommendations.

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit App Locally
```bash
streamlit run app.py
```

### 3. Train Custom Weights on Google Colab (Free T4 GPU)
Open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) in Google Colab to:
1. Download NEU-DET from Kaggle via `kagglehub`
2. Run `python -m src.preprocess`
3. Train `yolov8n.pt` for 30 epochs (`imgsz=200`, `batch=16`)
4. Evaluate test-set mAP@50, Precision, Recall & Confusion Matrix
5. Download `weights/best.pt` and place it in `weights/best.pt`
