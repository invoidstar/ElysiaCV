#!/usr/bin/env python
"""Calibrate a detector's counting threshold on val, then report test once.

Box-supervised baselines are converted into counters by counting the
detections whose score is above a threshold, so the threshold *is* a model
hyper-parameter.  Leaving it at the config default (0.25) can turn a working
detector into a MAE-55 counter that predicts twice as many boxes as there are
wheat heads -- a strawman rather than a baseline.

This script sweeps the threshold on the **validation** split, picks the MAE
minimum, and only then evaluates the **test** split once with that frozen
threshold.  Test data never influences the choice, so the reported test MAE
stays an honest held-out number.

Usage:
    python tools/sweep_score_thr.py configs/counting/fcos_r50_gwhd2021.yaml \
        --checkpoint outputs/checkpoints/counting/fcos_r50_gwhd2021/checkpoint_final.pt \
        --thr 0.10 0.20 0.30 0.40 0.50 --out outputs/counting_predictions/fcos_r50_test.csv
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

MAE_RE = re.compile(r"^\s*MAE\s*:\s*([-\d.]+)", re.MULTILINE)
RMSE_RE = re.compile(r"^\s*RMSE\s*:\s*([-\d.]+)", re.MULTILINE)
BIAS_RE = re.compile(r"^\s*Bias\s*:\s*([-\d.]+)", re.MULTILINE)
PY = sys.executable


def run_test(config: str, split: str, checkpoint: str | None, thr: float,
             dump: str | None, extra: list[str], key: str) -> dict:
    """Run one evaluation and parse the reported metrics."""
    cmd = [PY, "tools/test.py", config, "--split", split,
           "--set", f"{key}={thr}", *extra]
    if checkpoint:
        cmd += ["--checkpoint", checkpoint]
    if dump:
        cmd += ["--dump-preds", dump]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        tail = "\n".join(out.strip().splitlines()[-6:])
        raise RuntimeError(f"test.py failed for thr={thr}:\n{tail}")

    mae = MAE_RE.search(out)
    if mae is None:
        tail = "\n".join(out.strip().splitlines()[-8:])
        raise RuntimeError(f"could not parse MAE for thr={thr}:\n{tail}")

    def _grab(rx: re.Pattern) -> float:
        m = rx.search(out)
        return float(m.group(1)) if m else float("nan")

    return {"mae": float(mae.group(1)), "rmse": _grab(RMSE_RE), "bias": _grab(BIAS_RE)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--thr", nargs="+", type=float,
                    default=[0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60])
    ap.add_argument("--key", default="eval.metrics.0.score_thr",
                    help="config key holding the threshold (P2PNet uses "
                         "model.kwargs.score_threshold)")
    ap.add_argument("--val-split", default="val")
    ap.add_argument("--test-split", default="test", choices=["val", "test", "none"],
                    help="use 'none' to only sweep without touching test")
    ap.add_argument("--out", default=None, help="CSV path for the final test predictions")
    ap.add_argument("extra", nargs="*", help="extra args forwarded to tools/test.py")
    args = ap.parse_args()

    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    print(f"threshold sweep on {args.val_split} ({len(args.thr)} points)")
    print(f"  {'thr':>6s} {'MAE':>9s} {'RMSE':>9s} {'Bias':>9s}")
    rows = []
    for thr in args.thr:
        res = run_test(args.config, args.val_split, args.checkpoint, thr, None,
                       args.extra, args.key)
        rows.append((thr, res))
        print(f"  {thr:6.2f} {res['mae']:9.4f} {res['rmse']:9.4f} {res['bias']:9.4f}")

    best_thr, best = min(rows, key=lambda item: item[1]["mae"])
    print(f"\nselected thr={best_thr:.2f} (val MAE {best['mae']:.4f})")

    if args.test_split != "none":
        res = run_test(args.config, args.test_split, args.checkpoint, best_thr,
                       args.out, args.extra, args.key)
        print(f"{args.test_split} @ thr={best_thr:.2f}: "
              f"MAE={res['mae']:.4f} RMSE={res['rmse']:.4f} Bias={res['bias']:.4f}")


if __name__ == "__main__":
    main()
