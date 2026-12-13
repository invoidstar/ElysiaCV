#!/usr/bin/env python3
"""Spatial qualitative figures for the GWHD 2021 counting benchmark.

The quantitative figures in ``viz_counting_results.py`` only need the dumped
CSVs.  Showing *what each paradigm actually outputs* needs a forward pass, so
this script loads the four trained checkpoints, runs them on a handful of test
images, and draws:

    fig8_paradigm_grid   one image per density level (sparse / medium / dense),
                         columns: GT boxes, CSRNet density, TasselNetV2 local
                         counts, YOLO11s detections, CSNet global count
    fig9_failure_modes   the worst three images for the best density model
                         (CSRNet) and the best detector (YOLO11s)

Every panel reports the model's own prediction for that image together with
the ground truth, so a reader can check the figure against the test split.

The inferred counts are cross-checked against ``outputs/counting_predictions``
(``--verify``, on by default): if an in-process forward pass disagrees with the
dumped CSV, the preprocessing or the checkpoint is wrong and the script stops
instead of drawing a plausible-looking but false figure.

Usage::

    python tools/viz_counting_qualitative.py
    python tools/viz_counting_qualitative.py --cache outputs/figures/counting/qual_cache.npz
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

DATA_ROOT = Path("/data/hdd3/chuqi/data/datasets/GWHD2021")
PRED_DIR = PROJECT_ROOT / "outputs/counting_predictions"

# Calibrated on val, frozen before test (see docs/counting/results.md).
SCORE_THR = {"YOLO11s": 0.42, "FCOS-R50": 0.47}

# Display order = paradigm order of the paper, not the MAE ranking.
MODELS = {
    "CSRNet": dict(
        cfg="configs/counting/csrnet_gwhd2021.yaml",
        ckpt="outputs/checkpoints/counting/csrnet_gwhd2021/checkpoint_final.pt",
        csv="csrnet",
        kind="density",
        paradigm="Density map",
        mae=5.2322,
        color="#4C72B0",
    ),
    "TasselNetV2": dict(
        cfg="configs/counting/tasselnetv2_gwhd2021.yaml",
        ckpt="outputs/checkpoints/counting/tasselnetv2_gwhd2021/checkpoint_final.pt",
        csv="tasselnetv2_final",
        kind="patch",
        paradigm="Local count",
        mae=4.5771,
        color="#8172B2",
    ),
    "YOLO11s": dict(
        cfg="configs/counting/yolo11s_gwhd2021.yaml",
        ckpt="outputs/checkpoints/counting/yolo11s_gwhd2021/checkpoint_final.pt",
        csv="yolo11s_final",
        kind="boxes",
        paradigm="Detection",
        mae=5.6503,
        color="#CCB974",
    ),
    "CSNet": dict(
        # The reported row comes from the bs32 run (see launchers/eval_formal.sh),
        # not from the earlier _1gpu directory.
        cfg="configs/counting/csnet_gwhd2021_1gpu.yaml",
        ckpt="outputs/checkpoints/counting/csnet_gwhd2021_1gpu_bs32/checkpoint_final.pt",
        csv="csnet_final",
        kind="scalar",
        paradigm="Global count",
        mae=4.2455,
        color="#C44E52",
    ),
}

GT_COLOR = "#00E676"
BOX_COLOR = "#FFD400"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "Nimbus Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def save(fig, out: Path, stem: str) -> None:
    """PNG at 300 dpi; PDF at 200 dpi for the photo layers only.

    The PDF geometry and text are vector, so lowering dpi affects nothing but
    the embedded photographs, which are what make these figures 5 MB each.
    """
    fig.savefig(out / f"{stem}.png")
    fig.savefig(out / f"{stem}.pdf", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Ground truth and prediction tables
# ---------------------------------------------------------------------------

def load_gt_boxes() -> dict[str, np.ndarray]:
    """Return ``{image name: [N, 4] boxes}`` in original 1024x1024 pixels.

    The official ``annotations/test.csv`` carries no labels (it is the
    competition test split); our random 80/10/10 split is defined by
    ``annotations/splits/*.txt`` and its boxes live in ``all.csv``.
    """
    test_names = {
        line.strip()
        for line in (DATA_ROOT / "annotations/splits/test.txt").read_text().splitlines()
        if line.strip()
    }
    rows: dict[str, list[list[float]]] = {}
    with (DATA_ROOT / "annotations" / "all.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row["image_name"] not in test_names:
                continue
            rows.setdefault(row["image_name"], []).append(
                [float(row["xmin"]), float(row["ymin"]),
                 float(row["xmax"]), float(row["ymax"])]
            )
    return {name: np.asarray(boxes, dtype=np.float32) for name, boxes in rows.items()}


def load_dumped_preds() -> dict[str, dict[str, float]]:
    """``{model: {image basename: predicted count}}`` from the dumped CSVs."""
    table: dict[str, dict[str, float]] = {}
    for name, spec in MODELS.items():
        path = PRED_DIR / f"{spec['csv']}_test.csv"
        with path.open() as handle:
            table[name] = {Path(row["image"]).name: float(row["pred"])
                           for row in csv.DictReader(handle)}
    return table


def load_image_paths() -> dict[str, str]:
    """The split is a random 80/10/10 over one flat pool, so the test images
    live under ``images/train``, ``images/val`` and ``images/test`` alike --
    the CSV's absolute path is the only reliable locator."""
    with (PRED_DIR / "csnet_final_test.csv").open() as handle:
        return {Path(row["image"]).name: row["image"]
                for row in csv.DictReader(handle)}


def select_images(preds: dict[str, dict[str, float]]) -> dict[str, list[str]]:
    """Pick the three paradigm-grid images and the failure-mode images."""
    with (PRED_DIR / "csnet_final_test.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    names = [Path(r["image"]).name for r in rows]
    gt = np.array([float(r["gt"]) for r in rows])

    valid = np.flatnonzero(gt >= 1)  # empty images say nothing about counting
    picked: list[int] = []
    for q in (0.03, 0.50, 0.93):
        target = float(np.quantile(gt[valid], q))
        picked.append(int(valid[np.argmin(np.abs(gt[valid] - target))]))
    grid = list(dict.fromkeys(picked))

    failures: dict[str, list[str]] = {}
    for model in ("CSRNet", "YOLO11s"):
        error = np.abs(np.array([preds[model][n] for n in names]) - gt)
        order = np.argsort(-error)
        failures[model] = [names[i] for i in order[:3]]
    return {"grid": [names[i] for i in grid], "failures": failures}


# ---------------------------------------------------------------------------
# Model loading and forward pass
# ---------------------------------------------------------------------------


def build_dataset_and_model(name: str, spec: dict, device):
    import torch

    from elysia_cv.checkpoint_utils import load_checkpoint
    from elysia_cv.config import load_cv_config_with_object
    from elysia_cv.model_builder import build_model_from_config
    from elysia_cv.training.engine import _build_dataset

    cfg = load_cv_config_with_object(PROJECT_ROOT / spec["cfg"])
    try:  # never download ImageNet weights we are about to overwrite
        cfg.model.pretrained = False
    except Exception:
        pass

    dataset = _build_dataset(cfg.data.test)
    model = build_model_from_config(cfg.model).to(device).eval()
    load_checkpoint(PROJECT_ROOT / spec["ckpt"], model, device)
    # Forward passes stay in fp32: the eval pipeline does the same, and the YOLO
    # neck's nearest-neighbour upsample has no bfloat16 kernel in this torch.
    return dataset, model


def dataset_index(dataset, image_name: str) -> int | None:
    for index, sample in enumerate(dataset._samples):
        if Path(sample["img_path"]).name == image_name:
            return index
    return None


def forward_one(name: str, model, sample: dict, device) -> dict:
    """Run one image through one model; return counts and spatial maps."""
    import torch

    x = sample["inputs"].unsqueeze(0).to(device)
    spec = MODELS[name]
    out: dict[str, object] = {}

    if spec["kind"] == "boxes":
        from elysia_cv.models.detection.yolo.runtime import forward_test

        with torch.no_grad():
            result = forward_test(model, {"inputs": x}, device=device)
        dets = result["pred_instances"][0].float().cpu().numpy()
        if dets.size:
            thr = SCORE_THR.get(name, 0.25)
            dets = dets[dets[:, 4] >= thr]
        boxes = dets[:, :4] if dets.size else np.zeros((0, 4), dtype=np.float32)
        out["boxes"] = boxes
        out["scores"] = dets[:, 4] if dets.size else np.zeros(0, dtype=np.float32)
        out["count"] = float(len(boxes))
        return out

    with torch.no_grad():
        raw = model(x)

    if spec["kind"] == "scalar":
        out["count"] = float(raw.reshape(-1)[0])
        return out

    heat = raw[0, 0].detach().float().cpu().numpy()
    out["count"] = float(heat.sum())
    out["map"] = heat
    return out


def verify(name: str, image: str, inferred: float, dumped: dict) -> float:
    expected = dumped[name][image]
    diff = abs(inferred - expected)
    if MODELS[name]["kind"] == "boxes":
        # Scores cluster densely around the counting threshold (e.g. 0.435,
        # 0.430, 0.428, 0.422, 0.421 -- 0.419, 0.415), and a batch of one selects
        # a different cudnn algorithm than the eval batch, which shifts scores by
        # ~1e-2 and flips a couple of borderline boxes.  Detector counts are
        # therefore checked to +/-2 boxes; anything larger is a real bug.
        tol = 2.0
    else:
        tol = max(0.05, 0.02 * max(expected, 1.0))
    if diff > tol:
        raise SystemExit(
            f"[verify] {name} on {image}: in-process {inferred:.3f} vs dumped "
            f"{expected:.3f} (diff {diff:.3f} > {tol:.3f}) — wrong checkpoint or "
            f"preprocessing, refusing to draw."
        )
    return diff


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

IMAGE_PATHS: dict[str, str] = {}

# The source images are 1024 px; at the printed panel size (1.4-2.3 in) that is
# 440-730 dpi, which only inflates the PDF (5 MB per figure).  640 px is still
# ~280 dpi on the largest panel, and gwhd heads stay resolved because the
# saliency is carried by the density overlays.
MAX_SIDE = 640


def load_rgb(image_name: str) -> np.ndarray:
    path = IMAGE_PATHS.get(image_name)
    if path is None:
        raise SystemExit(f"no image path recorded for {image_name}")
    image = Image.open(path).convert("RGB")
    if max(image.size) > MAX_SIDE:
        image = image.resize((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    return np.asarray(image)


def draw_points(ax, boxes: np.ndarray, color: str, size: float = 3.4,
                filled: bool = False, scale: float = 1.0) -> None:
    """Mark box centres with a fixed *display* size.

    A GWHD head is 1-4 px wide in a 1024 px image, so drawing the boxes
    themselves puts sub-pixel rectangles on the page and the reader sees
    nothing.  Fixed-size markers keep every head legible while the density
    overlays carry the sub-pixel spatial information.
    """
    if len(boxes) == 0:
        return
    cx = (boxes[:, 0] + boxes[:, 2]) * 0.5 * scale
    cy = (boxes[:, 1] + boxes[:, 3]) * 0.5 * scale
    if filled:
        ax.scatter(cx, cy, s=size, c=color, edgecolors="none", alpha=0.95,
                   zorder=3)
    else:
        ax.scatter(cx, cy, s=size, facecolors="none", edgecolors=color,
                   linewidths=0.3, alpha=0.95, zorder=3)


def heat_overlay(ax, heat: np.ndarray, size: int, cmap: str,
                 vmax: float | None = None, alpha: float = 0.72,
                 interp: str = "bilinear") -> None:
    """Overlay a low-resolution count/density map on the panel."""
    if vmax is None:
        vmax = float(np.percentile(heat, 99.5)) or float(heat.max()) or 1.0
    ax.imshow(heat, cmap=cmap, alpha=alpha, vmin=0.0, vmax=vmax,
              extent=(0, size, size, 0), interpolation=interp)


def marker_handles(detector_label: str) -> list:
    """Legend entries matching ``draw_points`` (open = GT, filled = detector)."""
    return [
        Line2D([], [], linestyle="none", marker="o", markersize=3.6,
               markerfacecolor="none", markeredgecolor=GT_COLOR,
               markeredgewidth=0.6, label="ground truth (1-4 px heads)"),
        Line2D([], [], linestyle="none", marker="o", markersize=3.6,
               markerfacecolor=BOX_COLOR, markeredgecolor="none",
               label=detector_label),
    ]


def style_panel(ax, title: str | None = None, subtitle: str | None = None) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8, pad=2.5)
    if subtitle:
        ax.set_xlabel(subtitle, fontsize=7, labelpad=1.5, color="#333333")


# ---------------------------------------------------------------------------
# Figure 8 — one annotation, four representations
# ---------------------------------------------------------------------------

def fig_paradigm_grid(results: dict, selections: dict, gt_boxes: dict,
                      out: Path) -> None:
    image_names = selections["grid"]

    fig, axes = plt.subplots(
        len(image_names), 5,
        figsize=(7.16, 1.62 * len(image_names) + 0.55),
        gridspec_kw={"wspace": 0.03, "hspace": 0.16},
    )
    axes = np.atleast_2d(axes)

    header = {
        0: "Ground truth\nheads (1-4 px)",
        1: f"CSRNet\ndensity map (MAE {MODELS['CSRNet']['mae']:.2f})",
        2: f"TasselNetV2\nlocal counts (MAE {MODELS['TasselNetV2']['mae']:.2f})",
        3: f"YOLO11s\ndetections (MAE {MODELS['YOLO11s']['mae']:.2f})",
        4: f"CSNet\nglobal count (MAE {MODELS['CSNet']['mae']:.2f})",
    }

    for row, image_name in enumerate(image_names):
        image = load_rgb(image_name)
        size = image.shape[1]
        boxes = gt_boxes[image_name]

        # (a) ground truth
        ax = axes[row, 0]
        ax.imshow(image)
        draw_points(ax, boxes, GT_COLOR, scale=size / 1024.0)
        style_panel(ax, header[0] if row == 0 else "", f"{len(boxes)} heads")

        # (b) density map
        ax = axes[row, 1]
        ax.imshow(image)
        entry = results["CSRNet"][image_name]
        heat_overlay(ax, entry["map"], size, cmap="inferno", alpha=0.65)
        style_panel(ax, header[1] if row == 0 else "",
                    f"pred {entry['count']:.1f}  (err {abs(entry['count'] - len(boxes)):.1f})")

        # (c) local count map
        ax = axes[row, 2]
        ax.imshow(image)
        entry = results["TasselNetV2"][image_name]
        heat_overlay(ax, entry["map"], size, cmap="inferno", alpha=0.65)
        style_panel(ax, header[2] if row == 0 else "",
                    f"pred {entry['count']:.1f}  (err {abs(entry['count'] - len(boxes)):.1f})")

        # (d) detections
        ax = axes[row, 3]
        ax.imshow(image)
        entry = results["YOLO11s"][image_name]
        # Detections live in the 512 px model input; the panel shows the image.
        draw_points(ax, entry["boxes"], BOX_COLOR, filled=True,
                    scale=size / 512.0)
        style_panel(ax, header[3] if row == 0 else "",
                    f"pred {entry['count']:.0f}  (err {abs(entry['count'] - len(boxes)):.1f})")

        # (e) scalar regression: the output *is* the number
        ax = axes[row, 4]
        entry = results["CSNet"][image_name]
        ax.imshow(image, alpha=0.30)
        ax.set_facecolor("white")
        error = entry["count"] - len(boxes)
        ax.text(0.5, 0.56, f"{entry['count']:.1f}", transform=ax.transAxes,
                ha="center", va="center", fontsize=17, color=MODELS["CSNet"]["color"],
                fontweight="bold")
        ax.text(0.5, 0.30, f"GT {len(boxes)}\nerr {error:+.1f}",
                transform=ax.transAxes, ha="center", va="center", fontsize=7.5)
        style_panel(ax, header[4] if row == 0 else "", None)

    fig.legend(handles=marker_handles("YOLO11s detection"), loc="lower center",
               ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.005),
               handletextpad=0.4, columnspacing=1.4)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.94, bottom=0.055)
    save(fig, out, "fig8_paradigm_grid")


# ---------------------------------------------------------------------------
# Figure 9 — failure modes of the best density model and best detector
# ---------------------------------------------------------------------------

def fig_failure_modes(results: dict, selections: dict, gt_boxes: dict,
                      out: Path) -> None:
    rows = [("CSRNet", "Density map"), ("YOLO11s", "Detections")]
    # Panels are square (imshow keeps the aspect), so the figure has to be tall
    # enough for the row height to match the column width -- otherwise each
    # panel shrinks to the row height and leaves huge white gaps between columns.
    fig, axes = plt.subplots(
        2, 3, figsize=(7.16, 5.50),
        gridspec_kw={"wspace": 0.05, "hspace": 0.14},
    )

    for row, (model, paradigm) in enumerate(rows):
        for column, image_name in enumerate(selections["failures"][model]):
            ax = axes[row, column]
            image = load_rgb(image_name)
            size = image.shape[1]
            boxes = gt_boxes[image_name]
            entry = results[model][image_name]
            error = entry["count"] - len(boxes)

            ax.imshow(image)
            if model == "YOLO11s":
                draw_points(ax, entry["boxes"], BOX_COLOR, filled=True,
                            scale=size / 512.0)
            else:
                heat_overlay(ax, entry["map"], size, cmap="inferno", alpha=0.65)
            draw_points(ax, boxes, GT_COLOR, scale=size / 1024.0)

            title = (f"{model} ({paradigm})" if column == 0 else "")
            style_panel(
                ax, title,
                f"GT {len(boxes)} | pred {entry['count']:.1f} | err {error:+.1f}",
            )

    fig.legend(handles=marker_handles("YOLO11s detection"), loc="lower center",
               ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.004),
               handletextpad=0.4, columnspacing=1.4)
    fig.subplots_adjust(left=0.006, right=0.994, top=0.945, bottom=0.065)
    save(fig, out, "fig9_failure_modes")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run_inference(image_names: list[str], device) -> dict:
    results: dict[str, dict] = {}
    for name, spec in MODELS.items():
        print(f"  loading {name} ...", flush=True)
        dataset, model = build_dataset_and_model(name, spec, device)
        results[name] = {}
        for image_name in image_names:
            index = dataset_index(dataset, image_name)
            if index is None:
                raise SystemExit(f"{image_name} not found in {spec['cfg']} test split")
            results[name][image_name] = forward_one(
                name, model, dataset[index], device
            )
        del model
        import torch

        torch.cuda.empty_cache()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "outputs/figures/counting"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-verify", action="store_true",
                        help="skip the in-process vs dumped-CSV count check")
    args = parser.parse_args()

    setup_style()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    import torch

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    global IMAGE_PATHS
    IMAGE_PATHS = load_image_paths()

    gt_boxes = load_gt_boxes()
    preds = load_dumped_preds()
    selections = select_images(preds)
    wanted = list(dict.fromkeys(
        selections["grid"]
        + selections["failures"]["CSRNet"]
        + selections["failures"]["YOLO11s"]
    ))
    print(f"{len(wanted)} images selected:")
    for name in selections["grid"]:
        print(f"  grid      {name[:16]}...  GT {len(gt_boxes.get(name, []))}")
    for model, items in selections["failures"].items():
        for name in items:
            print(f"  failure   {model:10s} {name[:16]}...  GT {len(gt_boxes.get(name, []))}")

    print("running forward passes ...", flush=True)
    results = run_inference(wanted, device)

    if not args.no_verify:
        worst = 0.0
        for name in MODELS:
            for image_name, entry in results[name].items():
                worst = max(worst, verify(name, image_name, entry["count"], preds))
        print(f"verify OK: max |in-process - dumped| = {worst:.4f} heads")

    fig_paradigm_grid(results, selections, gt_boxes, out)
    fig_failure_modes(results, selections, gt_boxes, out)
    print(f"wrote {out}/fig8_paradigm_grid.{{png,pdf}}")
    print(f"wrote {out}/fig9_failure_modes.{{png,pdf}}")


if __name__ == "__main__":
    main()
