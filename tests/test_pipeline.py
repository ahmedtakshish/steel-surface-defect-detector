"""Verification tests for preprocessing, sample generation, inference, and notebook integrity."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.inference import DEFECT_QA_METADATA, SteelDefectDetector
from src.preprocess import (
    NEU_CLASSES,
    apply_clahe,
    extract_class_and_index,
    parse_voc_xml,
    prepare_dataset,
    resolve_split,
)


class PipelineTests(unittest.TestCase):
    def test_clahe_returns_3_channel_rgb(self) -> None:
        gray = np.full((200, 200), 110, dtype=np.uint8)
        gray[40:90, 40:90] = 60
        out = apply_clahe(gray, clip_limit=2.0, tile_grid_size=(8, 8))
        self.assertEqual(out.shape, (200, 200, 3))
        self.assertEqual(out.dtype, np.uint8)

    def test_block_wise_split_boundaries(self) -> None:
        self.assertEqual(resolve_split(1), "train")
        self.assertEqual(resolve_split(240), "train")
        self.assertEqual(resolve_split(241), "val")
        self.assertEqual(resolve_split(270), "val")
        self.assertEqual(resolve_split(271), "test")
        self.assertEqual(resolve_split(300), "test")

    def test_extract_class_and_index(self) -> None:
        self.assertEqual(extract_class_and_index("rolled-in_scale_245"), ("rolled-in_scale", 245))
        self.assertEqual(extract_class_and_index("pitted_surface_300"), ("pitted_surface", 300))

    def test_voc_xml_and_prepare_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            out_dir = tmp_path / "data"
            raw_dir.mkdir()

            sample_specs = [
                ("crazing_1", "crazing", (20, 30, 120, 130)),
                ("inclusion_245", "inclusion", (10, 10, 80, 90)),
                ("scratches_280", "scratches", (5, 40, 190, 60)),
            ]
            for stem, cls_name, (xmin, ymin, xmax, ymax) in sample_specs:
                Image.fromarray(np.full((200, 200), 120, dtype=np.uint8), mode="L").save(raw_dir / f"{stem}.jpg")
                xml_content = (
                    f"<annotation><size><width>200</width><height>200</height></size>"
                    f"<object><name>{cls_name}</name><bndbox>"
                    f"<xmin>{xmin}</xmin><ymin>{ymin}</ymin><xmax>{xmax}</xmax><ymax>{ymax}</ymax>"
                    f"</bndbox></object></annotation>"
                )
                (raw_dir / f"{stem}.xml").write_text(xml_content, encoding="utf-8")

            boxes = parse_voc_xml(raw_dir / "crazing_1.xml")
            self.assertEqual(len(boxes), 1)
            self.assertEqual(boxes[0][0], 0)
            self.assertAlmostEqual(boxes[0][1], 0.35, places=4)

            summary = prepare_dataset(raw_dir=raw_dir, output_dir=out_dir, use_clahe=True)
            self.assertEqual(summary["split_totals"], {"train": 1, "val": 1, "test": 1})
            self.assertTrue((out_dir / "dataset.yaml").exists())
            self.assertTrue((out_dir / "labels" / "train" / "crazing_1.txt").exists())
            self.assertTrue((out_dir / "labels" / "val" / "inclusion_245.txt").exists())
            self.assertTrue((out_dir / "labels" / "test" / "scratches_280.txt").exists())

    def test_samples_and_fallback_inference(self) -> None:
        detector = SteelDefectDetector(weights_path=Path("weights/nonexistent_best.pt"))
        self.assertEqual(detector.mode, "demo_fallback")

        for cls_name in NEU_CLASSES:
            sample_path = Path("assets/samples") / f"{cls_name}.png"
            self.assertTrue(sample_path.exists(), f"Missing sample: {sample_path}")
            img = Image.open(sample_path)
            self.assertEqual(img.size, (200, 200))
            self.assertEqual(img.mode, "L")

            res = detector.predict(img, conf_threshold=0.35, use_clahe=True, image_hint=sample_path.name)
            self.assertGreaterEqual(len(res.detections), 1)
            self.assertEqual(res.detections[0].defect_class, cls_name)
            self.assertIn(res.detections[0].defect_class, DEFECT_QA_METADATA)
            self.assertEqual(res.raw_image.shape, (200, 200, 3))
            self.assertEqual(res.clahe_preview.shape, (200, 200, 3))
            self.assertEqual(res.annotated_image.shape[2], 3)

    def test_colab_notebook_valid_json(self) -> None:
        nb = json.loads(Path("notebooks/train_colab.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 6)


if __name__ == "__main__":
    unittest.main()
