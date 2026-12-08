"""Counting datasets (GWHD 2021 / MTC / FSC-147) and counting metrics."""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pytest
from PIL import Image

import elysia_cv  # noqa: F401

TRANSFORMS = [
    {"type": "LoadImageFromFile"},
    {"type": "LoadAnnotations"},
    {"type": "Resize", "scale": [64, 64], "keep_ratio": False},
    {"type": "Normalize", "mean": [0.0, 0.0, 0.0], "std": [255.0, 255.0, 255.0]},
    {"type": "PackDetInputs"},
]


def _make_jpg(path, size=(64, 48)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((size[1], size[0], 3), dtype=np.uint8)).save(path, quality=90)


# ── GWHD 2021 ───────────────────────────────────────────────


@pytest.fixture()
def gwhd_root(tmp_path):
    root = tmp_path / "GWHD2021"
    _make_jpg(root / "images" / "train" / "a.jpg")
    _make_jpg(root / "images" / "train" / "b.jpg")   # no annotation
    _make_jpg(root / "images" / "val" / "c.jpg")

    rows = defaultdict(list)
    rows["a.jpg"] = [(1, 2, 11, 12), (20, 20, 30, 40)]
    rows["c.jpg"] = [(0, 0, 5, 5)]

    (root / "annotations").mkdir(parents=True)
    for split, names in (("train", ["a.jpg", "b.jpg"]), ("val", ["c.jpg"])):
        lines = ["image_name,xmin,ymin,xmax,ymax,width,height,domain,country,location,stage"]
        for n in names:
            for x1, y1, x2, y2 in rows.get(n, []):
                lines.append(f"{n},{x1},{y1},{x2},{y2},64,48,france,France,loc,filling")
        (root / "annotations" / f"{split}.csv").write_text("\n".join(lines) + "\n")
    return root


class TestGWHD2021:
    def test_train_split(self, gwhd_root):
        from elysia_cv.data import GWHD2021Dataset

        ds = GWHD2021Dataset(root=str(gwhd_root), split="train", transforms=TRANSFORMS)
        assert len(ds) == 2
        assert ds.num_classes == 1
        assert ds.classes == ["wheat_head"]

        sample = ds[0]
        assert sample["count"] == 2
        assert sample["gt_bboxes"].shape == (2, 4)
        assert sample["gt_labels"].tolist() == [0, 0]
        assert sample["gt_points"].shape == (2, 2)
        assert sample["inputs"].shape[0] == 3

        # image without annotation -> zero-target sample
        zero = ds[1]
        assert zero["count"] == 0
        assert zero["gt_bboxes"].shape[0] == 0

    def test_counts_helpers(self, gwhd_root):
        from elysia_cv.data import GWHD2021Dataset

        ds = GWHD2021Dataset(root=str(gwhd_root), split="train", transforms=[])
        assert ds.counts().tolist() == [2, 0]

    def test_missing_csv(self, tmp_path):
        from elysia_cv.data import GWHD2021Dataset

        with pytest.raises(FileNotFoundError):
            GWHD2021Dataset(root=str(tmp_path), split="train", transforms=[])


# ── MTC ─────────────────────────────────────────────────────


@pytest.fixture()
def mtc_root(tmp_path):
    root = tmp_path / "MTC"
    _make_jpg(root / "images" / "1.jpg", size=(200, 100))
    _make_jpg(root / "images" / "2.jpg", size=(200, 100))
    (root / "points").mkdir(parents=True)
    (root / "points" / "annotations_points.json").write_text(
        json.dumps(
            {
                "1.jpg": {"width": 200, "height": 100, "count": 2,
                          "points": [[10.0, 20.0], [50.0, 60.0]]},
                "2.jpg": {"width": 200, "height": 100, "count": 0, "points": []},
            }
        )
    )
    (root / "splits").mkdir(parents=True)
    (root / "splits" / "train.txt").write_text("1.jpg\n")
    (root / "splits" / "test.txt").write_text("2.jpg\n")
    return root


class TestMTC:
    def test_points_to_boxes(self, mtc_root):
        from elysia_cv.data import MTCDataset

        ds = MTCDataset(root=str(mtc_root), split="train", transforms=[], point_radius=5)
        assert len(ds) == 1
        sample = ds[0]
        assert sample["count"] == 2
        boxes = np.asarray(sample["gt_bboxes"])
        assert boxes.shape == (2, 4)
        # box centre equals the annotation point (no resize applied)
        assert np.allclose(boxes[0], [5.0, 15.0, 15.0, 25.0])
        assert np.allclose(np.asarray(sample["gt_points"]), [[10.0, 20.0], [50.0, 60.0]])

    def test_resize_scales_boxes(self, mtc_root):
        from elysia_cv.data import MTCDataset

        ds = MTCDataset(root=str(mtc_root), split="train", transforms=TRANSFORMS, point_radius=5)
        sample = ds[0]
        assert sample["count"] == 2
        # 200x100 -> 64x64 : x scaled by 0.32, y by 0.64
        assert np.allclose(np.asarray(sample["gt_bboxes"])[0], [1.6, 9.6, 4.8, 16.0], atol=1e-3)

    def test_radius_from_config(self, mtc_root):
        from elysia_cv.data import MTCDataset

        ds = MTCDataset(root=str(mtc_root), split="train", transforms=[], point_radius=10)
        b = ds[0]["gt_bboxes"]
        assert b[0].tolist() == [0.0, 10.0, 20.0, 30.0]

    def test_clipped_to_image(self, mtc_root):
        from elysia_cv.data import MTCDataset

        ds = MTCDataset(root=str(mtc_root), split="train", transforms=[], point_radius=50)
        b = ds[0]["gt_bboxes"]
        assert b[:, 0].min() >= 0 and b[:, 1].min() >= 0
        assert b[:, 2].max() <= 199 and b[:, 3].max() <= 99


# ── FSC-147 ─────────────────────────────────────────────────


@pytest.fixture()
def fsc_root(tmp_path):
    root = tmp_path / "FSC147"
    _make_jpg(root / "images_384_VarV2" / "1.jpg")
    _make_jpg(root / "images_384_VarV2" / "2.jpg")
    (root / "annotation_FSC147_384.json").write_text(
        json.dumps(
            {
                "1.jpg": {"points": [[5.0, 5.0], [10.0, 12.0], [20.0, 20.0]],
                          "box_examples_coordinates": [[
                              {"x": 1, "y": 1}, {"x": 3, "y": 1},
                              {"x": 3, "y": 3}, {"x": 1, "y": 3}]]},
                "2.jpg": {"points": [[30.0, 30.0]], "box_examples_coordinates": []},
            }
        )
    )
    (root / "Train_Test_Val_FSC_147.json").write_text(
        json.dumps({"train": ["1.jpg"], "val": [], "test": ["2.jpg"]})
    )
    return root


class TestFSC147:
    def test_split_and_examples(self, fsc_root):
        from elysia_cv.data import FSC147Dataset

        train = FSC147Dataset(root=str(fsc_root), split="train", transforms=TRANSFORMS)
        assert len(train) == 1
        assert train[0]["count"] == 3
        assert len(train[0]["box_examples"]) == 1

        test = FSC147Dataset(root=str(fsc_root), split="test", transforms=[])
        assert len(test) == 1
        assert test[0]["count"] == 1


# ── Counting metrics ────────────────────────────────────────


class TestCountingMetrics:
    def test_perfect_prediction(self):
        import torch

        from elysia_cv.metrics.counting import CountingMetrics

        m = CountingMetrics(score_thr=0.5)
        for n in (3, 10):
            m.update(
                pred_boxes=torch.zeros(n, 4),
                pred_scores=torch.full((n,), 0.9),
                pred_labels=torch.zeros(n, dtype=torch.long),
                gt_boxes=torch.zeros(n, 4),
                gt_labels=torch.zeros(n, dtype=torch.long),
            )
        out = m.compute()
        assert out["MAE"] == 0.0 and out["RMSE"] == 0.0
        assert out["NAE"] == 0.0 and out["SRE"] == 0.0

    def test_known_errors(self):
        import torch

        from elysia_cv.metrics.counting import CountingMetrics

        m = CountingMetrics(score_thr=0.3)
        # image 1: pred 2 (one below thr), gt 5  -> |2-5| = 3
        m.update(
            pred_boxes=torch.zeros(3, 4),
            pred_scores=torch.tensor([0.9, 0.8, 0.1]),
            pred_labels=torch.zeros(3, dtype=torch.long),
            gt_boxes=torch.zeros(5, 4),
            gt_labels=torch.zeros(5, dtype=torch.long),
        )
        # image 2: pred 0, gt 1
        m.update(pred_count=0, gt_count=1)

        out = m.compute()
        assert out["MAE"] == pytest.approx((3 + 1) / 2)
        assert out["RMSE"] == pytest.approx(np.sqrt((9 + 1) / 2))
        assert out["NAE"] == pytest.approx((3 / 5 + 1 / 1) / 2)
        assert out["Bias"] == pytest.approx((-3 - 1) / 2)

    def test_registered(self):
        from elysia_cv.core.registry import METRICS

        assert "CountingMetrics" in METRICS
