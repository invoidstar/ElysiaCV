"""Output formatting transforms — convert to tensor, pack batch-ready data."""

from __future__ import annotations

import numpy as np

from elysia_cv.core.registry import TRANSFORMS


@TRANSFORMS.register_module()
class PackInputs:
    """Pack image into batch-ready dict.

    Converts numpy array to torch tensor with C×H×W layout.
    """

    def __init__(self) -> None:
        pass

    def __call__(self, results: dict) -> dict:
        import torch

        img = results["img"]
        if isinstance(img, np.ndarray):
            if img.ndim == 3:
                img = img.transpose(2, 0, 1)  # HWC → CHW
            img = torch.from_numpy(np.ascontiguousarray(img))
        results["inputs"] = img.float() if img.dtype in (np.float32, np.float64) else img

        # Clean up intermediate fields
        results.pop("img", None)
        return results


@TRANSFORMS.register_module()
class PackDetInputs(PackInputs):
    """Pack detection-specific data (images + ground-truth bboxes/labels)."""

    def __call__(self, results: dict) -> dict:
        results = super().__call__(results)
        import torch
        if "gt_bboxes" in results:
            results["gt_bboxes"] = torch.tensor(np.array(results["gt_bboxes"], dtype=np.float32))
        if "gt_labels" in results:
            results["gt_labels"] = torch.tensor(np.array(results["gt_labels"], dtype=np.int64))
        return results


@TRANSFORMS.register_module()
class PackCountInputs(PackInputs):
    """Pack counting inputs — image tensor + per-image target count.

    Keeps ``inputs`` / ``count`` only; box and point annotations are dropped so
    count-supervised models (CSNet) are not slowed down by unused targets.
    """

    def __call__(self, results: dict) -> dict:
        results = super().__call__(results)
        results["count"] = int(results.get("count", 0))
        for key in ("gt_bboxes", "gt_labels", "gt_points", "box_examples"):
            results.pop(key, None)
        return results


def _gaussian_density(
    centers: np.ndarray,
    height: int,
    width: int,
    sigmas: np.ndarray,
    radius: float = 3.0,
) -> np.ndarray:
    """Render a sum-of-Gaussians density map (unit mass per point)."""
    density = np.zeros((height, width), dtype=np.float32)
    for (cx, cy), sigma in zip(centers, sigmas):
        sigma = float(max(sigma, 1e-2))
        rad = max(1, int(radius * sigma))
        x0, x1 = max(0, int(cx) - rad), min(width, int(cx) + rad + 1)
        y0, y1 = max(0, int(cy) - rad), min(height, int(cy) + rad + 1)
        if x0 >= x1 or y0 >= y1:
            # point falls outside the image after augmentation — drop it
            continue
        xs = np.arange(x0, x1, dtype=np.float32) - cx
        ys = np.arange(y0, y1, dtype=np.float32) - cy
        kernel = np.exp(-(ys[:, None] ** 2 + xs[None, :] ** 2) / (2.0 * sigma * sigma))
        total = kernel.sum()
        if total > 0:
            density[y0:y1, x0:x1] += (kernel / total).astype(np.float32)
    return density


def _adaptive_sigmas(centers: np.ndarray, k: int, beta: float,
                     min_sigma: float, max_sigma: float) -> np.ndarray:
    """Geometry-adaptive kernel widths (mean distance to the k nearest heads)."""
    n = len(centers)
    if n <= 1:
        return np.full(n, float(min_sigma), dtype=np.float32)
    # pairwise distances (n is small: wheat images have ~40 heads)
    diff = centers[:, None, :] - centers[None, :, :]
    dist = np.sqrt((diff ** 2).sum(-1))
    np.fill_diagonal(dist, np.inf)
    kk = min(k, n - 1)
    nearest = np.partition(dist, kk - 1, axis=1)[:, :kk]
    sigmas = beta * nearest.mean(axis=1)
    return np.clip(sigmas, min_sigma, max_sigma).astype(np.float32)


@TRANSFORMS.register_module()
class PackDensityInputs(PackInputs):
    """Pack density-map counting inputs (point-supervised models).

    Builds a Gaussian-kernel density map from the box centres of the sample and
    block-sums it down to the model's output stride, so that
    ``density.sum() == count`` exactly. Used by MCNN (stride 4) and CSRNet
    (stride 8).

    Args:
        stride: output stride of the density map.
        sigma_mode: ``"adaptive"`` (CSRNet geometry-adaptive kernels) or
            ``"fixed"``.
        k: number of nearest neighbours for the adaptive sigma.
        beta: scale factor for the adaptive sigma (0.3 in CSRNet).
        min_sigma / max_sigma: clamps for the adaptive sigma (pixels).
        fixed_sigma: kernel width when ``sigma_mode="fixed"``.
    """

    def __init__(
        self,
        stride: int = 8,
        sigma_mode: str = "adaptive",
        k: int = 3,
        beta: float = 0.3,
        min_sigma: float = 1.0,
        max_sigma: float = 15.0,
        fixed_sigma: float = 3.0,
        radius: float = 3.0,
    ) -> None:
        self.stride = int(stride)
        self.sigma_mode = str(sigma_mode).lower()
        self.k = int(k)
        self.beta = float(beta)
        self.min_sigma = float(min_sigma)
        self.max_sigma = float(max_sigma)
        self.fixed_sigma = float(fixed_sigma)
        self.radius = float(radius)

    def __call__(self, results: dict) -> dict:
        import torch

        img = results["img"]
        height, width = img.shape[:2]
        bboxes = results.get("gt_bboxes")
        bboxes = np.asarray(bboxes, dtype=np.float32).reshape(-1, 4) if bboxes is not None \
            else np.zeros((0, 4), dtype=np.float32)

        centers = np.stack(
            [(bboxes[:, 0] + bboxes[:, 2]) / 2.0, (bboxes[:, 1] + bboxes[:, 3]) / 2.0],
            axis=1,
        ) if len(bboxes) else np.zeros((0, 2), dtype=np.float32)

        if len(centers) == 0:
            sigmas = np.zeros(0, dtype=np.float32)
        elif self.sigma_mode == "fixed":
            sigmas = np.full(len(centers), self.fixed_sigma, dtype=np.float32)
        else:
            sigmas = _adaptive_sigmas(centers, self.k, self.beta,
                                      self.min_sigma, self.max_sigma)

        full = _gaussian_density(centers, height, width, sigmas, self.radius)

        s = self.stride
        h, w = height // s, width // s
        cropped = full[: h * s, : w * s]
        density = cropped.reshape(h, s, w, s).sum(axis=(1, 3))

        results["density"] = torch.from_numpy(density.astype(np.float32)).unsqueeze(0)
        results["count"] = int(len(centers))

        results = super().__call__(results)
        for key in ("gt_bboxes", "gt_labels", "gt_points", "box_examples"):
            results.pop(key, None)
        return results


@TRANSFORMS.register_module()
class PackPointInputs(PackInputs):
    """Pack point-set counting inputs (P2PNet, point supervision).

    Converts the box annotations into a *set* of object centres normalised to
    ``[0, 1]``.  No density map and no pseudo-box is produced: P2PNet predicts
    points directly, so the target is exactly the annotated point set.

    Coordinates are normalised by the image size because the number of points
    varies per image; normalisation keeps the Hungarian cost comparable across
    images and lets one model serve any input resolution.
    """

    def __call__(self, results: dict) -> dict:
        import torch

        img = results["img"]
        height, width = img.shape[:2]
        bboxes = results.get("gt_bboxes")
        bboxes = np.asarray(bboxes, dtype=np.float32).reshape(-1, 4) if bboxes is not None \
            else np.zeros((0, 4), dtype=np.float32)

        if len(bboxes):
            centers = np.stack(
                [(bboxes[:, 0] + bboxes[:, 2]) / 2.0,
                 (bboxes[:, 1] + bboxes[:, 3]) / 2.0],
                axis=1,
            )
            centers = centers / np.array([width, height], dtype=np.float32)
            centers = np.clip(centers, 0.0, 1.0)
        else:
            centers = np.zeros((0, 2), dtype=np.float32)

        results["gt_points"] = torch.from_numpy(centers.astype(np.float32))
        results["count"] = int(len(centers))

        results = super().__call__(results)
        for key in ("gt_bboxes", "gt_labels", "density", "box_examples"):
            results.pop(key, None)
        return results


@TRANSFORMS.register_module()
class PackLocalCountInputs(PackInputs):
    """Pack local-count targets for TasselNet-style patch regression.

    The image is partitioned into a ``stride``-sized grid and every object
    centre is binned into one cell.  The target is therefore an integer
    *count map* (``H/stride x W/stride``) rather than a Gaussian density, and
    its sum equals the object count exactly.

    Args:
        stride: cell size in pixels; must match the network's output stride so
            one predicted value corresponds to exactly one cell.
    """

    def __init__(self, stride: int = 8, **kwargs) -> None:
        super().__init__(**kwargs)
        self.stride = int(stride)

    def __call__(self, results: dict) -> dict:
        import torch

        img = results["img"]
        height, width = img.shape[:2]
        bboxes = results.get("gt_bboxes")
        bboxes = np.asarray(bboxes, dtype=np.float32).reshape(-1, 4) if bboxes is not None \
            else np.zeros((0, 4), dtype=np.float32)

        grid_h = max(height // self.stride, 1)
        grid_w = max(width // self.stride, 1)
        target = np.zeros((grid_h, grid_w), dtype=np.float32)

        if len(bboxes):
            cx = (bboxes[:, 0] + bboxes[:, 2]) / 2.0
            cy = (bboxes[:, 1] + bboxes[:, 3]) / 2.0
            xi = np.clip((cx // self.stride).astype(np.int64), 0, grid_w - 1)
            yi = np.clip((cy // self.stride).astype(np.int64), 0, grid_h - 1)
            np.add.at(target, (yi, xi), 1.0)

        results["gt_local_count"] = torch.from_numpy(target)
        results["count"] = int(target.sum())

        results = super().__call__(results)
        for key in ("gt_bboxes", "gt_labels", "density", "box_examples"):
            results.pop(key, None)
        return results


@TRANSFORMS.register_module()
class PackSegInputs(PackInputs):
    """Pack segmentation-specific data (images + ground-truth masks)."""

    def __call__(self, results: dict) -> dict:
        results = super().__call__(results)
        import torch
        if "gt_semantic_seg" in results:
            mask = results["gt_semantic_seg"]
            if isinstance(mask, np.ndarray):
                mask = torch.from_numpy(mask).long()
            results["gt_semantic_seg"] = mask
        return results