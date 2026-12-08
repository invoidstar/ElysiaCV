"""Counting-task datasets — GWHD 2021, MTC (maize tassel), FSC-147.

Three public counting benchmarks, all normalised to the same detection-style
sample dict so existing YOLO / FCOS detectors can be used as a
"detect-then-count" baseline, while ``gt_points`` / ``count`` stay available
for density-map and point-supervised methods.

Sample format returned by ``__getitem__``::

    {
        "img_path":  str,
        "img_id":    int | str,
        "ori_shape": (H, W, 3),
        "gt_bboxes": np.ndarray [N, 4] float32 xyxy,
        "gt_labels": np.ndarray [N]   int64,
        "gt_points": np.ndarray [N, 2] float32 (x, y),
        "count":     int,
    }

Point-only datasets (MTC / FSC-147) synthesise a square box of side
``2 * point_radius`` around every point so that box-based detectors can be
trained; set ``point_radius`` to roughly half the target size.

Layouts
-------
GWHD2021::

    GWHD2021/
      images/{train,val,test}/*.jpg
      annotations/{train,val,test}.csv     # image_name,xmin,ymin,xmax,ymax,...

MTC::

    MTC_maize_tassel/
      images/*.jpg
      points/annotations_points.json      # {file: {width,height,count,points}}
      splits/{train,test}.txt

FSC147::

    FSC147/
      images_384_VarV2/*.jpg
      annotation_FSC147_384.json
      Train_Test_Val_FSC_147.json
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from elysia_cv.data.transforms import build_pipeline


# ---------------------------------------------------------------------------
# Shared behaviour
# ---------------------------------------------------------------------------


class _CountingDatasetBase:
    """Common plumbing: transform pipeline, sample protocol, properties."""

    task = "counting"

    def __init__(
        self,
        root: str,
        split: str,
        transforms: list[dict[str, Any]] | None,
        classes: list[str],
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.transforms_cfg = transforms or []
        self._pipeline = build_pipeline(list(self.transforms_cfg))
        self._classes = list(classes)
        self._samples: list[dict[str, Any]] = []

    # -- protocol ---------------------------------------------------------
    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self._samples[index]
        results: dict[str, Any] = {
            "img_path": sample["img_path"],
            "img_id": sample["img_id"],
            "ori_shape": sample["ori_shape"],
            "gt_bboxes": sample["gt_bboxes"].copy(),
            "gt_labels": sample["gt_labels"].copy(),
            "gt_points": sample["gt_points"].copy(),
            "count": sample["count"],
        }
        if "box_examples" in sample:
            results["box_examples"] = sample["box_examples"]
        for transform in self._pipeline:
            results = transform(results)
        return results

    # -- properties -------------------------------------------------------
    @property
    def num_classes(self) -> int:
        return len(self._classes)

    @property
    def classes(self) -> list[str]:
        return list(self._classes)

    def counts(self) -> np.ndarray:
        """Per-image object counts (useful for MAE/RMSE bookkeeping)."""
        return np.asarray([s["count"] for s in self._samples], dtype=np.int32)

    # -- helpers ----------------------------------------------------------
    @staticmethod
    def _points_to_boxes(points: np.ndarray, radius: float) -> np.ndarray:
        if len(points) == 0:
            return np.zeros((0, 4), dtype=np.float32)
        r = float(radius)
        return np.concatenate(
            [points[:, 0:1] - r, points[:, 1:2] - r, points[:, 0:1] + r, points[:, 1:2] + r],
            axis=1,
        ).astype(np.float32)

    def _clip_boxes(self, boxes: np.ndarray, width: int, height: int) -> np.ndarray:
        if len(boxes) == 0:
            return boxes
        boxes[:, 0::2] = boxes[:, 0::2].clip(0, width - 1)
        boxes[:, 1::2] = boxes[:, 1::2].clip(0, height - 1)
        return boxes


# ---------------------------------------------------------------------------
# GWHD 2021 — wheat head detection / counting
# ---------------------------------------------------------------------------


class GWHD2021Dataset(_CountingDatasetBase):
    """Global Wheat Head Detection 2021 (single class, bbox annotations).

    Args:
        root: Dataset root (contains ``images/`` and ``annotations/``).
        split: ``train`` / ``val`` / ``test`` / ``all``.
        transforms: ElysiaCV transform config list.
        min_box_size: Drop degenerate boxes smaller than this (pixels, original).
    """

    def __init__(
        self,
        root: str = "",
        split: str = "train",
        transforms: list[dict[str, Any]] | None = None,
        min_box_size: float = 2.0,
        split_file: str = "",
    ) -> None:
        super().__init__(root, split, transforms, classes=["wheat_head"])
        self.min_box_size = min_box_size
        self.split_file = split_file
        self._samples = self._load_samples()

    def _csv_path(self) -> Path:
        ann_dir = self.root / "annotations"
        if self.split == "all" or self.split_file:
            return ann_dir / "all.csv"
        return ann_dir / f"{self.split}.csv"

    def _image_dir(self) -> Path:
        if self.split == "all" or self.split_file:
            return self.root / "images"
        return self.root / "images" / self.split

    def _load_samples(self) -> list[dict[str, Any]]:
        csv_path = self._csv_path()
        if not csv_path.exists():
            raise FileNotFoundError(f"annotation CSV not found: {csv_path}")

        rows: dict[str, list[list[float]]] = defaultdict(list)
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                x1, y1 = float(row["xmin"]), float(row["ymin"])
                x2, y2 = float(row["xmax"]), float(row["ymax"])
                if x2 - x1 < self.min_box_size or y2 - y1 < self.min_box_size:
                    continue
                rows[row["image_name"]].append([x1, y1, x2, y2])

        img_dir = self._image_dir()
        if self.split_file:
            # Explicit image-list split (e.g. the random 80/10/10 protocol used
            # by counting papers); names are resolved across all image folders.
            list_path = Path(self.split_file)
            if not list_path.is_absolute():
                list_path = self.root / list_path
            if not list_path.exists():
                raise FileNotFoundError(f"split file not found: {list_path}")
            names = [ln.strip() for ln in list_path.read_text().splitlines() if ln.strip()]
            lookup = {p.name: p for p in img_dir.rglob("*.jpg")}
            missing = [n for n in names if n not in lookup]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} image(s) from {list_path} not found, e.g. {missing[:3]}"
                )
            img_paths = [lookup[n] for n in names]
        else:
            img_paths = sorted(img_dir.rglob("*.jpg"))

        samples: list[dict[str, Any]] = []
        # Images without annotation still count as zero-target samples.
        for img_path in img_paths:
            name = img_path.name
            boxes = np.asarray(rows.get(name, []), dtype=np.float32)
            if boxes.size == 0:
                boxes = np.zeros((0, 4), dtype=np.float32)
                points = np.zeros((0, 2), dtype=np.float32)
            else:
                points = np.stack(
                    [(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], axis=1
                ).astype(np.float32)
            samples.append(
                {
                    "img_path": str(img_path),
                    "img_id": name,
                    "ori_shape": (1024, 1024, 3),
                    "gt_bboxes": boxes,
                    "gt_labels": np.zeros(len(boxes), dtype=np.int64),
                    "gt_points": points,
                    "count": int(len(boxes)),
                }
            )
        return samples


# ---------------------------------------------------------------------------
# MTC — maize tassel counting (point annotations)
# ---------------------------------------------------------------------------


class MTCDataset(_CountingDatasetBase):
    """Maize Tassel Counting dataset (361 images, official 186/175 split).

    Args:
        root: Dataset root (contains ``images/``, ``points/``, ``splits/``).
        split: ``train`` / ``test`` / ``all``.
        transforms: ElysiaCV transform config list.
        point_radius: Half side of the synthetic box around each tassel centre
            (pixels, original 3648×2736 resolution).
    """

    def __init__(
        self,
        root: str = "",
        split: str = "train",
        transforms: list[dict[str, Any]] | None = None,
        point_radius: float = 24.0,
    ) -> None:
        super().__init__(root, split, transforms, classes=["tassel"])
        self.point_radius = point_radius
        self._samples = self._load_samples()

    def _load_samples(self) -> list[dict[str, Any]]:
        pts_file = self.root / "points" / "annotations_points.json"
        if not pts_file.exists():
            raise FileNotFoundError(f"point annotations not found: {pts_file}")
        with open(pts_file) as f:
            point_ann: dict[str, dict] = json.load(f)

        if self.split == "all":
            names = sorted(point_ann)
        else:
            split_file = self.root / "splits" / f"{self.split}.txt"
            if not split_file.exists():
                raise FileNotFoundError(f"split file not found: {split_file}")
            names = [ln.strip() for ln in split_file.read_text().splitlines() if ln.strip()]

        samples: list[dict[str, Any]] = []
        for name in names:
            ann = point_ann.get(name)
            if ann is None:
                continue
            w, h = int(ann["width"]), int(ann["height"])
            points = np.asarray(ann.get("points", []), dtype=np.float32).reshape(-1, 2)
            boxes = self._clip_boxes(self._points_to_boxes(points, self.point_radius), w, h)
            samples.append(
                {
                    "img_path": str(self.root / "images" / name),
                    "img_id": name,
                    "ori_shape": (h, w, 3),
                    "gt_bboxes": boxes,
                    "gt_labels": np.zeros(len(boxes), dtype=np.int64),
                    "gt_points": points,
                    "count": int(ann.get("count", len(points))),
                }
            )
        return samples


# ---------------------------------------------------------------------------
# FSC-147 — few-shot object counting benchmark
# ---------------------------------------------------------------------------


class FSC147Dataset(_CountingDatasetBase):
    """FSC-147 few-shot counting benchmark (6,135 images, 147 categories).

    Args:
        root: Dataset root (``images_384_VarV2/`` + JSON annotations).
        split: ``train`` / ``val`` / ``test`` / ``all``.
        transforms: ElysiaCV transform config list.
        point_radius: Half side of the synthetic box around each point
            (pixels, 384-long-edge images).
    """

    def __init__(
        self,
        root: str = "",
        split: str = "train",
        transforms: list[dict[str, Any]] | None = None,
        point_radius: float = 8.0,
    ) -> None:
        super().__init__(root, split, transforms, classes=["object"])
        self.point_radius = point_radius
        self._samples = self._load_samples()

    def _load_samples(self) -> list[dict[str, Any]]:
        ann_file = self.root / "annotation_FSC147_384.json"
        split_file = self.root / "Train_Test_Val_FSC_147.json"
        for p in (ann_file, split_file):
            if not p.exists():
                raise FileNotFoundError(f"FSC-147 annotation missing: {p}")

        with open(ann_file) as f:
            annotations: dict[str, dict] = json.load(f)
        with open(split_file) as f:
            splits: dict[str, list[str]] = json.load(f)

        names = sorted(annotations) if self.split == "all" else splits.get(self.split, [])

        samples: list[dict[str, Any]] = []
        for name in names:
            ann = annotations.get(name)
            if ann is None:
                continue
            img_path = self.root / "images_384_VarV2" / name
            points = np.asarray(ann.get("points", []), dtype=np.float32).reshape(-1, 2)
            h = int(ann.get("H", 0)) or 384
            w = int(ann.get("W", 0)) or 384
            boxes = self._clip_boxes(self._points_to_boxes(points, self.point_radius), w, h)
            samples.append(
                {
                    "img_path": str(img_path),
                    "img_id": name,
                    "ori_shape": (h, w, 3),
                    "gt_bboxes": boxes,
                    "gt_labels": np.zeros(len(boxes), dtype=np.int64),
                    "gt_points": points,
                    "count": int(len(points)),
                    "box_examples": ann.get("box_examples_coordinates", []),
                }
            )
        return samples
