#!/usr/bin/env python3
"""Paper figures for the GWHD 2021 counting benchmark.

Reads the per-image predictions dumped by ``tools/test.py --dump-preds`` and
writes the paper's quantitative figures, each as PNG (300 dpi) + PDF (vector):

    fig1_main_mae        MAE and R^2 per model, coloured by representation
    fig2_scatter_grid    predicted vs. ground-truth counts, 3x3
    fig3_error_violin    absolute-error distribution per model
    fig4_forest_delta    paired dMAE against CSNet with bootstrap 95% CI
    fig5_error_by_count  MAE per ground-truth count bin (where models fail)
    fig6_qualitative     per-image GT vs. prediction table for four test images

    fig7_training_curves appendix only, requested with --with-training-curves

Spatial qualitative figures (density map / patch map / detection boxes) live in
``tools/viz_counting_qualitative.py`` because they need a forward pass.

The bootstrap follows ``tools/analyze_counting_preds.py`` exactly (10,000
resamples, seed 0, percentile 2.5/97.5) so the figure and ``significance.md``
never disagree.

Usage::

    python tools/viz_counting_results.py
    python tools/viz_counting_results.py --only fig4_forest_delta
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = PROJECT_ROOT / "outputs/counting_predictions"
LOG_DIR = PROJECT_ROOT / "logs/counting_benchmarks"

# (csv stem, display name, representation) ordered by test MAE.
MODELS = [
    ("csnet_final", "CSNet", "Global count"),
    ("tasselnetv2_final", "TasselNetV2", "Local count"),
    ("csrnet", "CSRNet", "Density map"),
    ("yolo11s_final", "YOLO11s", "Detection"),
    ("mcnn", "MCNN", "Density map"),
    ("p2pnet_final", "P2PNet", "Point set"),
    ("transcrowd_gap_final", "TransCrowd-GAP", "Global count"),
    ("transcrowd_token_final", "TransCrowd-Token", "Global count"),
    ("fcos_r50_final", "FCOS-R50", "Detection"),
]

PARADIGM_COLOR = {
    "Global count": "#C44E52",
    "Local count": "#8172B2",
    "Density map": "#4C72B0",
    "Point set": "#55A868",
    "Detection": "#CCB974",
}

# Training log of the run whose final checkpoint was evaluated.
TRAIN_LOGS = {
    "CSNet": ("csnet.train.log", "#C44E52"),
    "TasselNetV2": ("tasselnetv2.retrain.log", "#8172B2"),
    "CSRNet": ("csrnet.train.log", "#4C72B0"),
    "YOLO11s": ("yolo11s.resume.log", "#CCB974"),
    "MCNN": ("mcnn.train.log", "#7FA8D0"),
    "P2PNet": ("p2pnet.train.log", "#55A868"),
    "TransCrowd-GAP": ("transcrowd_gap.train.log", "#DD8452"),
    "TransCrowd-Token": ("transcrowd_token.train.log", "#E8A87C"),
    "FCOS-R50": ("fcos_r50.retrain.log", "#B8A04A"),
}

COUNT_BINS = [0, 10, 25, 50, 100, np.inf]
COUNT_LABELS = ["0-9", "10-24", "25-49", "50-99", "100+"]


def setup_style() -> None:
    """Camera-ready style: serif text, Type-42 fonts, vector-safe output."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "Nimbus Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            # Type-42 keeps the PDF text selectable/editable; Type-3 is rejected
            # by several publishers.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def save(fig, out: Path, stem: str) -> None:
    """Write the figure as PNG (preview) and PDF (vector, for LaTeX)."""
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{ext}")
    plt.close(fig)


def load_predictions() -> dict[str, dict]:
    """Load every dumped test prediction, verifying the image set matches."""
    data: dict[str, dict] = {}
    reference: list[str] | None = None
    for stem, name, paradigm in MODELS:
        path = PRED_DIR / f"{stem}_test.csv"
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        pred = np.array([float(row["pred"]) for row in rows], dtype=np.float64)
        gt = np.array([float(row["gt"]) for row in rows], dtype=np.float64)
        images = [row["image"] for row in rows]
        if reference is None:
            reference = images
        elif images != reference:
            raise SystemExit(f"{path.name}: image order differs from the first CSV")
        data[name] = {
            "pred": pred,
            "gt": gt,
            "err": np.abs(pred - gt),
            "paradigm": paradigm,
            "images": images,
        }
    return data


def compute_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """MAE / RMSE / NAE / SRE / Bias / R^2, matching CountingMetrics."""
    diff = pred - gt
    positive = gt > 0
    total = float(((gt - gt.mean()) ** 2).sum())
    return {
        "mae": float(np.abs(diff).mean()),
        "rmse": float(np.sqrt((diff**2).mean())),
        "nae": float((np.abs(diff[positive]) / gt[positive]).mean()),
        "sre": float(np.sqrt(((diff[positive] / gt[positive]) ** 2).mean())),
        "bias": float(diff.mean()),
        "r2": float(1.0 - (diff**2).sum() / total),
    }


def bootstrap_delta(err_a: np.ndarray, err_b: np.ndarray,
                    n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Paired bootstrap CI for MAE(A) - MAE(B), as in analyze_counting_preds."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, err_a.size, size=(n_boot, err_a.size))
    delta = (err_a[idx] - err_b[idx]).mean(axis=1)
    return (float((err_a - err_b).mean()),
            float(np.percentile(delta, 2.5)),
            float(np.percentile(delta, 97.5)))


def wilcoxon_p(err_a: np.ndarray, err_b: np.ndarray) -> float:
    from scipy.stats import wilcoxon

    try:
        return float(wilcoxon(err_a, err_b, zero_method="wilcox",
                              alternative="two-sided").pvalue)
    except ValueError:
        return float("nan")


def fig_main_mae(data: dict[str, dict], metrics: dict[str, dict], out: Path) -> None:
    names = list(data)
    mae = [metrics[n]["mae"] for n in names]
    r2 = [metrics[n]["r2"] for n in names]
    colors = [PARADIGM_COLOR[data[n]["paradigm"]] for n in names]
    ypos = np.arange(len(names))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0), width_ratios=[1.55, 1])

    bars = ax1.barh(ypos, mae, color=colors, edgecolor="black", linewidth=0.5)
    for i, name in enumerate(names):
        if name == "CSNet":
            bars[i].set_linewidth(1.8)
            bars[i].set_edgecolor("black")
        ax1.text(mae[i] + 0.25, i, f"{mae[i]:.2f}", va="center", fontsize=7)
    ax1.set_yticks(ypos, names)
    ax1.invert_yaxis()
    ax1.set_xlabel("Test MAE (lower is better)")
    ax1.set_title("(a) Counting error on the 652-image test split")
    ax1.set_xlim(0, max(mae) * 1.14)
    ax1.legend(
        handles=[Patch(facecolor=PARADIGM_COLOR[p], edgecolor="black", label=p)
                 for p in PARADIGM_COLOR],
        loc="lower right", frameon=False,
    )

    ax2.barh(ypos, r2, color=colors, edgecolor="black", linewidth=0.5)
    ax2.set_yticks(ypos, [])
    ax2.invert_yaxis()
    ax2.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax2.set_xlabel(r"$R^2$ (higher is better)")
    ax2.set_title(r"(b) $R^2$")
    ax2.set_xlim(min(min(r2), 0) - 0.12, 1.0)
    for i, value in enumerate(r2):
        ax2.text(value + (0.02 if value >= 0 else -0.02), i, f"{value:.2f}",
                 va="center", ha="left" if value >= 0 else "right", fontsize=6.5)

    # pad>1 keeps annotations and edge tick labels inside the canvas instead of
    # relying on savefig's tight bbox to rescue them.
    fig.tight_layout(pad=1.0)
    save(fig, out, "fig1_main_mae")


def fig_scatter_grid(data: dict[str, dict], metrics: dict[str, dict], out: Path) -> None:
    names = list(data)
    gt = data[names[0]]["gt"]
    limit = max(gt.max(), max(data[n]["pred"].max() for n in names)) * 1.04

    fig, axes = plt.subplots(3, 3, figsize=(7.2, 7.0))
    for ax, name in zip(axes.ravel(), names):
        entry = data[name]
        ax.scatter(entry["gt"], entry["pred"], s=4, alpha=0.35,
                   color=PARADIGM_COLOR[entry["paradigm"]], edgecolors="none")
        ax.plot([0, limit], [0, limit], "k--", linewidth=0.8)
        ax.set_xlim(0, limit)
        ax.set_ylim(0, limit)
        ax.set_aspect("equal")
        ax.set_title(f"{name}\nMAE={metrics[name]['mae']:.2f}  "
                     f"$R^2$={metrics[name]['r2']:.3f}", fontsize=8)
        ax.tick_params(labelsize=6)
    for ax in axes[-1]:
        ax.set_xlabel("Ground-truth count")
    for ax in axes[:, 0]:
        ax.set_ylabel("Predicted count")

    # pad>1 keeps annotations and edge tick labels inside the canvas instead of
    # relying on savefig's tight bbox to rescue them.
    fig.tight_layout(pad=1.0)
    save(fig, out, "fig2_scatter_grid")


def fig_error_violin(data: dict[str, dict], out: Path) -> None:
    names = list(data)
    errs = [data[n]["err"] for n in names]
    cap = float(np.percentile(np.concatenate(errs), 99))

    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    parts = ax.violinplot([np.clip(e, 0, cap) for e in errs], showextrema=False,
                          widths=0.85)
    for body, name in zip(parts["bodies"], names):
        body.set_facecolor(PARADIGM_COLOR[data[name]["paradigm"]])
        body.set_edgecolor("black")
        body.set_linewidth(0.4)
        body.set_alpha(0.75)
    ax.boxplot([np.clip(e, 0, cap) for e in errs], widths=0.18, showfliers=False,
               medianprops={"color": "black", "linewidth": 1.0},
               boxprops={"linewidth": 0.5}, whiskerprops={"linewidth": 0.5},
               capprops={"linewidth": 0.5})
    ax.set_xticks(np.arange(1, len(names) + 1), names, rotation=30, ha="right")
    ax.set_ylabel("Absolute error (clipped at 99th pct)")
    ax.set_title("Per-image absolute error distribution on the test split")
    # pad>1 keeps annotations and edge tick labels inside the canvas instead of
    # relying on savefig's tight bbox to rescue them.
    fig.tight_layout(pad=1.0)
    save(fig, out, "fig3_error_violin")


def fig_forest_delta(data: dict[str, dict], out: Path) -> None:
    """Paired dMAE of every baseline against CSNet (negative = CSNet better)."""
    reference = "CSNet"
    others = [n for n in data if n != reference]
    rows = []
    for name in others:
        delta, lo, hi = bootstrap_delta(data[reference]["err"], data[name]["err"])
        rows.append((name, delta, lo, hi, wilcoxon_p(data[reference]["err"],
                                                     data[name]["err"])))
    rows.sort(key=lambda r: r[1])

    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ypos = np.arange(len(rows))
    for y, (name, delta, lo, hi, p_value) in zip(ypos, rows):
        significant = p_value < 0.05
        color = "#C44E52" if significant else "#9A9A9A"
        ax.plot([lo, hi], [y, y], color=color, linewidth=1.6, solid_capstyle="round")
        ax.plot(delta, y, "o", color=color, markersize=4.5)
        ax.text(hi + 0.15, y, f"p={p_value:.1e}" if p_value < 1e-3 else f"p={p_value:.3f}",
                va="center", fontsize=6, color=color)
    ax.axvline(0, color="black", linewidth=0.9, linestyle="--")
    ax.set_yticks(ypos, [f"{name} ({delta:+.2f})" for name, delta, _, _, _ in rows])
    ax.invert_yaxis()
    ax.set_xlabel(r"Paired $\Delta$MAE vs. CSNet (negative = CSNet has lower error)")
    ax.set_title("Bootstrap 95% CI of the MAE gap, 10,000 resamples")
    ax.legend(handles=[Patch(color="#C44E52", label="significant (p<0.05)"),
                       Patch(color="#9A9A9A", label="not significant")],
              loc="lower right", frameon=False)
    # pad>1 keeps annotations and edge tick labels inside the canvas instead of
    # relying on savefig's tight bbox to rescue them.
    fig.tight_layout(pad=1.0)
    save(fig, out, "fig4_forest_delta")


def fig_error_by_count(data: dict[str, dict], out: Path) -> None:
    gt = data[list(data)[0]]["gt"]
    bin_ids = np.digitize(gt, COUNT_BINS[1:-1])
    counts = [int((bin_ids == i).sum()) for i in range(len(COUNT_LABELS))]

    names = [n for n in data if n != "FCOS-R50"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for name in names:
        err = data[name]["err"]
        ys = [err[bin_ids == i].mean() if counts[i] else np.nan
              for i in range(len(COUNT_LABELS))]
        ax.plot(np.arange(len(COUNT_LABELS)), ys, marker="o", markersize=3.5,
                linewidth=1.3, label=name,
                color=PARADIGM_COLOR[data[name]["paradigm"]],
                linestyle="-" if name in ("CSNet", "CSRNet", "TasselNetV2") else "--")
    ax.set_xticks(np.arange(len(COUNT_LABELS)),
                  [f"{lab}\n(n={n})" for lab, n in zip(COUNT_LABELS, counts)])
    ax.set_xlabel("Ground-truth count bin")
    ax.set_ylabel("MAE within bin")
    ax.set_title("Error growth with crowd density (FCOS omitted: off-scale)")
    ax.legend(frameon=False, ncol=2, fontsize=6.5)
    # pad>1 keeps annotations and edge tick labels inside the canvas instead of
    # relying on savefig's tight bbox to rescue them.
    fig.tight_layout(pad=1.0)
    save(fig, out, "fig5_error_by_count")


def fig_qualitative(data: dict[str, dict], out: Path) -> None:
    gt = data[list(data)[0]]["gt"]
    # Skip empty images: a GT=0 example says nothing about counting behaviour.
    valid = np.flatnonzero(gt >= 1)
    picks = [int(valid[np.argmin(gt[valid])])]
    for q in (0.35, 0.65, 0.98):
        target = float(np.quantile(gt, q))
        picks.append(int(np.argmin(np.abs(gt - target))))
    picks = list(dict.fromkeys(picks))[:4]

    names = list(data)
    fig = plt.figure(figsize=(7.2, 1.85 * len(picks)))
    grid = fig.add_gridspec(len(picks), 2, width_ratios=[1, 1.45])
    for row, index in enumerate(picks):
        ax_img = fig.add_subplot(grid[row, 0])
        with Image.open(data[names[0]]["images"][index]) as image:
            ax_img.imshow(image.convert("RGB"))
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        ax_img.set_title(f"GT = {gt[index]:.0f} wheat heads", fontsize=8)

        ax_bar = fig.add_subplot(grid[row, 1])
        values = [data[name]["pred"][index] for name in names]
        colors = [PARADIGM_COLOR[data[name]["paradigm"]] for name in names]
        ax_bar.barh(np.arange(len(names)), values, color=colors,
                    edgecolor="black", linewidth=0.4)
        ax_bar.axvline(gt[index], color="black", linestyle="--", linewidth=0.9,
                       label="ground truth")
        span = max(gt.max(), max(values))
        for i, value in enumerate(values):
            ax_bar.text(value + span * 0.01, i, f"{value:.0f}", va="center", fontsize=6)
        ax_bar.set_yticks(np.arange(len(names)), names, fontsize=6.5)
        ax_bar.invert_yaxis()
        ax_bar.set_xlim(0, span * 1.18)
        ax_bar.set_title("Predicted count", fontsize=7.5)
        ax_bar.tick_params(labelsize=6)
    # pad>1 keeps annotations and edge tick labels inside the canvas instead of
    # relying on savefig's tight bbox to rescue them.
    fig.tight_layout(pad=1.0)
    save(fig, out, "fig6_qualitative")


def fig_training_curves(out: Path) -> None:
    pattern = re.compile(r"\[eval\]\s+step\s+([\d,]+)\s+MAE=([0-9.]+)")
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    plotted = 0
    for name, (log_name, color) in TRAIN_LOGS.items():
        path = LOG_DIR / log_name
        if not path.exists():
            continue
        text = path.read_text(errors="ignore").replace("\r", "\n")
        curve = [(int(s.replace(",", "")), float(m))
                 for s, m in pattern.findall(text)]
        if not curve:
            continue
        steps, maes = zip(*curve)
        ax.plot(steps, maes, marker="o", markersize=2.5, linewidth=1.1,
                label=name, color=color)
        plotted += 1
    ax.set_yscale("log")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Validation MAE (log scale)")
    ax.set_title(f"Validation MAE during training ({plotted} models)")
    ax.legend(frameon=False, ncol=3, fontsize=6.5)
    ax.text(0.02, 0.03,
            "Curves use each config's default threshold; CSRNet's log was lost.",
            transform=ax.transAxes, fontsize=6, style="italic", color="#555555")
    # pad>1 keeps annotations and edge tick labels inside the canvas instead of
    # relying on savefig's tight bbox to rescue them.
    fig.tight_layout(pad=1.0)
    save(fig, out, "fig7_training_curves")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "outputs/figures/counting"))
    parser.add_argument("--only", nargs="+", default=None,
                        help="subset of figure names, e.g. fig1_main_mae")
    parser.add_argument("--with-training-curves", action="store_true",
                        help="also write fig7 (appendix material, off by default)")
    args = parser.parse_args()

    setup_style()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    data = load_predictions()
    metrics = {name: compute_metrics(entry["pred"], entry["gt"])
               for name, entry in data.items()}

    print(f"{'model':18s}{'MAE':>8s}{'RMSE':>8s}{'NAE':>8s}{'SRE':>8s}"
          f"{'Bias':>8s}{'R2':>8s}")
    for name in sorted(metrics, key=lambda n: metrics[n]["mae"]):
        m = metrics[name]
        print(f"{name:18s}{m['mae']:8.4f}{m['rmse']:8.4f}{m['nae']:8.4f}"
              f"{m['sre']:8.4f}{m['bias']:8.4f}{m['r2']:8.4f}")

    jobs = {
        "fig1_main_mae": lambda: fig_main_mae(data, metrics, out),
        "fig2_scatter_grid": lambda: fig_scatter_grid(data, metrics, out),
        "fig3_error_violin": lambda: fig_error_violin(data, out),
        "fig4_forest_delta": lambda: fig_forest_delta(data, out),
        "fig5_error_by_count": lambda: fig_error_by_count(data, out),
        "fig6_qualitative": lambda: fig_qualitative(data, out),
    }
    if args.with_training_curves or (args.only and "fig7_training_curves" in args.only):
        jobs["fig7_training_curves"] = lambda: fig_training_curves(out)

    for label, job in jobs.items():
        if args.only and label not in args.only:
            continue
        job()
        print(f"wrote {out / label}.png / .pdf")


if __name__ == "__main__":
    main()
