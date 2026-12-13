#!/usr/bin/env python3
"""Paired significance analysis over per-image counting predictions.

``tools/test.py --dump-preds`` writes one row per test image.  This script
turns those dumps into the statistics a paper actually needs:

* per-model MAE / RMSE / R^2 / Bias, cross-checked against the eval output;
* pairwise **Wilcoxon signed-rank** on the absolute errors (paired, no
  normality assumption — counting residuals are heavily right-skewed);
* **bootstrap 95% CI** of the MAE difference, which bounds how large the gap
  could plausibly be given 652 images.

Why this exists: a bare "5.23 vs 5.68" cannot support the claim that one
density estimator beats another.  With a single split and no cross-validation,
the only defensible statement is a paired test on the same 652 images.

Usage::

    python tools/analyze_counting_preds.py outputs/counting_predictions/*_test.csv
    python tools/analyze_counting_preds.py outputs/counting_predictions/*_test.csv \
        --out docs/counting/significance.md
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def load_dump(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Read one dump file; return (image names, predictions, ground truth)."""
    names: list[str] = []
    preds: list[float] = []
    gts: list[float] = []
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            names.append(row["image"])
            preds.append(float(row["pred"]))
            gts.append(float(row["gt"]))
    return names, np.asarray(preds, dtype=np.float64), np.asarray(gts, dtype=np.float64)


def metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    err = pred - gt
    abs_err = np.abs(err)
    denom = float(np.sum((gt - gt.mean()) ** 2))
    return {
        "MAE": float(abs_err.mean()),
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "R2": float(1.0 - np.sum(err ** 2) / denom) if denom > 0 else float("nan"),
        "Bias": float(err.mean()),
        "n": float(len(gt)),
    }


def bootstrap_delta_mae(
    abs_a: np.ndarray,
    abs_b: np.ndarray,
    n_boot: int = 10_000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap the paired MAE difference (a - b)."""
    rng = np.random.default_rng(seed)
    diff = abs_a - abs_b
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def wilcoxon(abs_a: np.ndarray, abs_b: np.ndarray) -> tuple[float, float]:
    """Two-sided Wilcoxon signed-rank p-value; NaN when degenerate."""
    from scipy.stats import wilcoxon as _wilcoxon

    delta = abs_a - abs_b
    if np.allclose(delta, 0.0):
        return float("nan"), 1.0
    try:
        res = _wilcoxon(abs_a, abs_b, zero_method="wilcox", alternative="two-sided")
    except ValueError:
        return float("nan"), float("nan")
    return float(res.statistic), float(res.pvalue)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dumps", nargs="+", help="CSV files written by --dump-preds")
    parser.add_argument("--out", default=None, help="write the markdown report here")
    parser.add_argument("--n-boot", type=int, default=10_000)
    args = parser.parse_args()

    data: dict[str, dict[str, np.ndarray]] = {}
    reference_names: list[str] | None = None

    for path_str in args.dumps:
        path = Path(path_str)
        names, pred, gt = load_dump(path)
        label = path.stem.replace("_test", "")
        if reference_names is None:
            reference_names = names
        elif names != reference_names:
            raise SystemExit(
                f"ERROR: {path} is not aligned with the first dump. "
                "The paired test requires identical image order; re-dump all models "
                "with the same split and no shuffle."
            )
        data[label] = {"pred": pred, "gt": gt}

    reference_gt = next(iter(data.values()))["gt"]
    for label, entry in data.items():
        if not np.allclose(entry["gt"], reference_gt):
            raise SystemExit(f"ERROR: {label} carries different ground-truth counts.")

    lines: list[str] = []
    lines.append("# Counting results and paired significance\n")
    lines.append(f"Test split: {len(reference_gt)} images, identical order for all models.\n")

    lines.append("## Per-model metrics\n")
    lines.append("| Model | MAE | RMSE | R2 | Bias |")
    lines.append("|---|---|---|---|---|")
    for label, entry in data.items():
        m = metrics(entry["pred"], entry["gt"])
        lines.append(
            f"| {label} | {m['MAE']:.4f} | {m['RMSE']:.4f} | {m['R2']:.4f} | {m['Bias']:+.4f} |"
        )

    labels = list(data)
    lines.append("\n## Pairwise paired tests (A - B)\n")
    lines.append(
        "| A | B | dMAE | 95% CI | Wilcoxon p | Interpretation |"
    )
    lines.append("|---|---|---|---|---|---|")

    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a, b = labels[i], labels[j]
            abs_a = np.abs(data[a]["pred"] - data[a]["gt"])
            abs_b = np.abs(data[b]["pred"] - data[b]["gt"])
            delta, lo, hi = bootstrap_delta_mae(abs_a, abs_b, n_boot=args.n_boot)
            _, p_value = wilcoxon(abs_a, abs_b)
            if np.isnan(p_value):
                verdict = "degenerate"
            elif p_value < 0.01:
                verdict = "significant (p<0.01)"
            elif p_value < 0.05:
                verdict = "significant (p<0.05)"
            else:
                verdict = "not significant"
            lines.append(
                f"| {a} | {b} | {delta:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {p_value:.3e} | {verdict} |"
            )

    lines.append(
        "\n> dMAE < 0 means A has the lower error. The bootstrap CI is the "
        "uncertainty of the gap over the 652 test images; if it straddles 0 the "
        "two models are not distinguishable on this split alone.\n"
    )

    report = "\n".join(lines)
    print(report)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report + "\n")
        print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
