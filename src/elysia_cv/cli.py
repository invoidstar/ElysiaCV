"""ElysiaCV CLI entry point — adapted from ElysiaRobot cli.py.

Provides the ``elysia`` command with sub-commands: train, test, infer, models.

The ``train`` command delegates to :class:`TrainingEngine`, which wires
distributed init, dataloaders, model, hooks, and the :class:`TrainerLoop`.

Task-specific logic (model building, dataset loading) is injected via
constructor callbacks so that the same engine works for any task.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

import torch


def main(argv: list[str] | None = None) -> None:
    """Main CLI dispatcher."""
    parser = argparse.ArgumentParser(
        prog="elysia",
        description="ElysiaCV — unified training framework for computer vision research.",
    )
    sub = parser.add_subparsers(dest="command", help="sub-command")

    # train
    train_parser = sub.add_parser("train", help="run training")
    train_parser.add_argument("config", help="path to YAML config file")
    train_parser.add_argument("--resume", "-r", nargs="?", const="auto", default=None,
                              metavar="PATH",
                              help="resume from checkpoint (auto-discover latest if no path given)")
    train_parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                              help="override config values (e.g. --set schedule.steps=100)")

    # test
    test_parser = sub.add_parser("test", help="run evaluation")
    test_parser.add_argument("config", help="path to YAML config file")
    test_parser.add_argument("--checkpoint", "-c", help="path to checkpoint")
    test_parser.add_argument(
        "--split", default="val", choices=["val", "test"],
        help="dataset split to evaluate on (default: val)",
    )
    test_parser.add_argument(
        "--dump-preds", default=None, metavar="PATH",
        help="write per-image pred/gt counts to a CSV file (for paired tests)",
    )
    test_parser.add_argument(
        "--set", nargs="*", default=[], metavar="KEY=VALUE",
        help="override config values (e.g. --set eval.metrics.0.score_thr=0.4)",
    )

    # infer
    infer_parser = sub.add_parser("infer", help="run inference on single image")
    infer_parser.add_argument("config", help="path to YAML config file")
    infer_parser.add_argument("--checkpoint", "-c", help="path to checkpoint")
    infer_parser.add_argument("--input", "-i", required=True, help="path to input image or directory")

    # config (dump resolved config)
    cfg_parser = sub.add_parser("config", help="dump resolved config")
    cfg_parser.add_argument("action", nargs="?", default="dump", choices=["dump"],
                            help="config sub-action (default: dump)")
    cfg_parser.add_argument("config", help="path to YAML config file")
    cfg_parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                            help="override config values before dumping")

    # models (list registered models)
    sub.add_parser("models", help="list available model plugins")

    args = parser.parse_args(argv)

    if args.command == "train":
        _cmd_train(args)
    elif args.command == "test":
        _cmd_test(args)
    elif args.command == "infer":
        _cmd_infer(args)
    elif args.command == "config":
        _cmd_config_dump(args)
    elif args.command == "models":
        _cmd_models(args)
    else:
        parser.print_help()
        sys.exit(1)


# ═══════════════════════════════════════════════════════════════════
#  Train command — delegates to TrainingEngine
# ═══════════════════════════════════════════════════════════════════

def _cmd_train(args: argparse.Namespace) -> None:
    """Train sub-command — load config, print header, run engine."""
    from elysia_cv.config import load_cv_config_with_object
    from elysia_cv.training.engine import TrainingEngine

    # 1. Load and validate config
    cfg = load_cv_config_with_object(args.config)
    if args.set:
        cfg = _apply_cli_overrides(cfg, args.set)

    # 1.5. Resolve resume checkpoint path
    resume_from = None
    if args.resume is not None:
        resume_from = _resolve_resume_path(args.resume, cfg.run.output_dir)

    # 2. Print training header (rank 0 only in DDP)
    _is_main = int(os.environ.get("LOCAL_RANK", "0")) == 0
    if _is_main:
        _print_training_header(cfg, resume_from=resume_from)

    # 3. Build task-specific model + dataloader functions
    build_model_fn = _make_build_model_fn(cfg)
    build_train_loader_fn = _make_build_loader_fn(cfg, split="train")
    build_val_loader_fn = _make_build_loader_fn(cfg, split="val")

    # 4. Run via TrainingEngine
    engine = TrainingEngine(
        cfg,
        build_model_fn=build_model_fn,
        build_train_loader_fn=build_train_loader_fn,
        build_val_loader_fn=build_val_loader_fn,
    )
    engine.run(resume_from=resume_from)


def _resolve_resume_path(path_or_auto: str | None, output_dir: str) -> str | None:
    """Resolve ``--resume`` to an actual checkpoint path.

    - ``"auto"`` (or empty): discover the latest checkpoint in output_dir.
    - explicit path: use as-is.
    """
    from elysia_cv.checkpoint_utils import find_checkpoint

    if path_or_auto == "auto" or not path_or_auto:
        found = find_checkpoint(output_dir, prefer_final=True)
        if found is None:
            print(f"[resume] WARNING: no checkpoint found in {output_dir}")
        return found

    if os.path.exists(path_or_auto):
        return path_or_auto
    print(f"[resume] WARNING: checkpoint not found: {path_or_auto}")
    return None


# ═══════════════════════════════════════════════════════════════════
#  CLI helpers
# ═══════════════════════════════════════════════════════════════════

def _apply_cli_overrides(cfg: Any, overrides: list[str]) -> Any:
    """Apply --set KEY=VALUE overrides to a frozen config object."""
    for ov in overrides:
        if "=" not in ov:
            print(f"  WARNING: ignoring malformed override: {ov}")
            continue
        key, value = ov.split("=", 1)
        value = _coerce_value(value)

        parts = key.split(".")
        obj = cfg
        for part in parts[:-1]:
            # ``eval.metrics.0.score_thr`` is a dict inside a list: a plain
            # ``getattr`` raised there and the override was dropped with only a
            # warning, so the sweep silently evaluated the default threshold.
            if isinstance(obj, dict):
                obj = obj[part]
            elif isinstance(obj, (list, tuple)):
                obj = obj[int(part)]
            else:
                obj = getattr(obj, part)
        attr = parts[-1]

        if isinstance(obj, dict):
            obj[attr] = value
            continue
        if isinstance(obj, list):
            obj[int(attr)] = value
            continue

        try:
            object.__setattr__(obj, attr, value)
        except Exception as exc:
            print(f"  WARNING: cannot override {key}={value}: {exc}")
    return cfg


def _coerce_value(raw: str) -> Any:
    """Coerce string to int/float/bool if possible."""
    if raw.lower() == "true":
        return True
    if raw.lower() == "false":
        return False
    if raw.lower() in ("null", "none"):
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


# ═══════════════════════════════════════════════════════════════════
#  Model & dataloader builders (task-specific, injected into engine)
# ═══════════════════════════════════════════════════════════════════

def _make_build_model_fn(cfg: Any):
    """Return a callable that builds the model via plugin discovery."""
    def _build():
        return _build_model_from_config(cfg)
    return _build


def _make_build_loader_fn(cfg: Any, split: str):
    """Return a callable that builds a DataLoader from config.

    Detection datasets (COCO, CropAndWeed) are routed to engine.py's
    ``_build_loader_from_config``.  Classification datasets use the
    ElysiaCV TRANSFORMS pipeline or a torchvision fallback.
    """
    from torch.utils.data import DataLoader

    data_cfg = cfg.data.train if split == "train" else (cfg.data.test if split == "test" else cfg.data.val)
    dataset_name = str(getattr(data_cfg, "dataset_name", "")).upper()

    # ── Detection / counting datasets → delegate to engine.py ──
    _ENGINE_DATASETS = (
        "COCO",
        "CROPANDWEED",
        "GWHD2021",
        "GWHD",
        "MTC",
        "MTC_MAIZE",
        "FSC147",
        "FSC-147",
    )
    if dataset_name in _ENGINE_DATASETS:
        def _build():
            from elysia_cv.training.engine import _build_loader_from_config
            return _build_loader_from_config(data_cfg, cfg)
        return _build

    # ── Video datasets ──
    if dataset_name.upper() == "VIDEO":
        def _build():
            from elysia_cv.data import VideoDataset
            from elysia_cv.data.dataloader import build_dataloader as bld

            transforms_cfg = list(getattr(data_cfg, "transforms", []))
            video_format = str(getattr(data_cfg, "format", "kinetics"))

            ds = VideoDataset(
                root=str(data_cfg.dataset_root or ""),
                split=str(data_cfg.split),
                format=video_format,
                transforms=transforms_cfg,
            )
            return bld(
                ds,
                batch_size=int(getattr(data_cfg, "batch_size", 16)),
                num_workers=int(getattr(data_cfg, "num_workers", 4)),
                pin_memory=bool(getattr(data_cfg, "pin_memory", True)),
                drop_last=bool(getattr(data_cfg, "drop_last", False)),
                shuffle=(split == "train"),
            )
        return _build

    # ── PlantVillage Apple → ImageFolderDataset ──
    if dataset_name.upper() == "PLANTVILLAGE_APPLE":
        from elysia_cv.data.dataset import ImageFolderDataset, TVTransformAdapter
        from elysia_cv.data.dataloader import build_dataloader
        import os

        def _build():
            from torchvision import transforms as T
            import torch

            # Determine image size from backbone type
            bb_cfg = dict(cfg.model.backbone)
            bb_type = bb_cfg.get("type", "ResNet")
            if bb_type == "MLP":
                img_size_raw = bb_cfg.get("input_size", [64, 64])
            else:
                img_size_raw = bb_cfg.get("input_size", [448, 448])
            if isinstance(img_size_raw, (list, tuple)):
                img_size_raw = img_size_raw[0] if img_size_raw[0] == img_size_raw[1] else 448

            if split == "train":
                tv_pipeline = T.Compose([
                    T.Resize(int(img_size_raw * 1.14)),
                    T.RandomResizedCrop(img_size_raw, scale=(0.8, 1.0)),
                    T.RandomHorizontalFlip(0.5),
                    T.ColorJitter(0.2, 0.2, 0.2, 0.1),
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])
            else:
                tv_pipeline = T.Compose([
                    T.Resize(img_size_raw),
                    T.CenterCrop(img_size_raw),
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])

            # ImageFolderDataset expects root/split/class/image.jpg layout
            root_with_split = os.path.join(str(data_cfg.dataset_root or ""), split)
            ds = ImageFolderDataset(
                root=root_with_split,
                split=split,
                transforms=TVTransformAdapter(tv_pipeline),
            )
            return build_dataloader(
                ds,
                batch_size=int(getattr(data_cfg, "batch_size", 32)),
                num_workers=int(getattr(data_cfg, "num_workers", 4)),
                pin_memory=bool(getattr(data_cfg, "pin_memory", True)),
                drop_last=bool(getattr(data_cfg, "drop_last", False)),
                shuffle=(split == "train"),
            )
        return _build

    # ── Classification ──
    from elysia_cv.data import CassavaDataset
    from elysia_cv.data.dataloader import build_dataloader

    def _build():
        # Determine image size from backbone type
        bb_cfg = dict(cfg.model.backbone)
        bb_type = bb_cfg.get("type", "ResNet")
        if bb_type == "MLP":
            img_size_raw = bb_cfg.get("input_size", [64, 64])
        else:
            img_size_raw = bb_cfg.get("input_size", [448, 448])
        if isinstance(img_size_raw, (list, tuple)):
            img_size_raw = img_size_raw[0] if img_size_raw[0] == img_size_raw[1] else 448

        # Build transform pipeline — prefer registry, fall back to torchvision
        transforms_cfg = getattr(data_cfg, "transforms", None)
        if transforms_cfg is not None and len(transforms_cfg) > 0:
            from elysia_cv.data.transforms import build_pipeline
            pipeline = build_pipeline(list(transforms_cfg))
        else:
            # Legacy fallback
            from torchvision import transforms as T
            import torch
            if split == "train":
                pipeline = T.Compose([
                    T.Resize(int(img_size_raw * 1.14)),
                    T.RandomResizedCrop(img_size_raw, scale=(0.8, 1.0)),
                    T.RandomHorizontalFlip(0.5),
                    T.ColorJitter(0.2, 0.2, 0.2, 0.1),
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])
            else:
                pipeline = T.Compose([
                    T.Resize(img_size_raw),
                    T.CenterCrop(img_size_raw),
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])

        ds = CassavaDataset(
            data_cfg.dataset_root,
            split=data_cfg.split,
            pipeline=pipeline,
        )
        return build_dataloader(
            ds,
            batch_size=data_cfg.batch_size,
            num_workers=data_cfg.num_workers,
            prefetch_factor=getattr(data_cfg, "prefetch_factor", 2),
            pin_memory=data_cfg.pin_memory,
            persistent_workers=data_cfg.persistent_workers if split == "train" else False,
            drop_last=getattr(data_cfg, "drop_last", True) if split == "train" else False,
            shuffle=(split == "train"),
        )

    return _build


# ═══════════════════════════════════════════════════════════════════
#  Training header (box-style, matches old inline-loop output)
# ═══════════════════════════════════════════════════════════════════

def _print_training_header(cfg: Any, resume_from: str | None = None) -> None:
    """Print a box-style training header with run metadata."""
    # Quick param count (CPU, no grad)
    try:
        model = _build_model_from_config(cfg)
        total_params = sum(p.numel() for p in model.parameters())
        del model
    except Exception:
        total_params = 0

    total_steps = cfg.schedule.steps
    grad_accum = getattr(cfg.engine.optimization, "gradient_accumulation_steps", 1)
    eff_batch = cfg.data.train.batch_size * grad_accum

    bb_cfg = dict(cfg.model.backbone) if hasattr(cfg.model, "backbone") and cfg.model.backbone is not None else {}
    img_size = bb_cfg.get("input_size", [640, 640])
    # Try to get actual image size from data transforms
    if hasattr(cfg.data, "train") and hasattr(cfg.data.train, "transforms"):
        for t in cfg.data.train.transforms:
            if isinstance(t, dict) and t.get("type") == "Resize" and "scale" in t:
                img_size = t["scale"]
                break
    if isinstance(img_size, (list, tuple)):
        img_size = img_size[0]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = ""
    if device.type == "cuda":
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            gpu_name = "unknown"

    W = 62

    def _row(prefix: str, val1: str, label2: str = "", val2: str = "") -> str:
        left = f"  {prefix} {val1}"
        if label2:
            right = f"{label2} {val2}"
            pad = W - len(left) - len(right)
            return left + " " * max(pad, 2) + right
        return left

    lines = [
        ("╔" + "═" * W + "╗"),
        ("║" + "  ElysiaCV Training".ljust(W) + "║"),
        ("║" + "".ljust(W) + "║"),
        ("║" + _row("Run:       ", cfg.run.name).ljust(W) + "║"),
        ("║" + _row("Model:     ", cfg.model.type, "Params:", f"{total_params:,}").ljust(W) + "║"),
        ("║" + _row("Optimizer: ", cfg.optim.type, "LR:", f"{cfg.schedule.base_lr:.2e}").ljust(W) + "║"),
        ("║" + _row("Scheduler: ", cfg.schedule.type, "Steps:", f"{total_steps:,}").ljust(W) + "║"),
        ("║" + _row("Batch:     ", str(eff_batch), "Img size:", f"{img_size}×{img_size}").ljust(W) + "║"),
    ]
    dev_str = f"{device} ({gpu_name})" if gpu_name else str(device)
    lines.append(("║" + _row("Device:    ", dev_str).ljust(W) + "║"))
    lines.append(("╚" + "═" * W + "╝"))

    for line in lines:
        print(line, flush=True)
    print("", flush=True)

    if resume_from:
        print(f"  [resume] Restoring from: {resume_from}\n", flush=True)


# ═══════════════════════════════════════════════════════════════════
#  test / infer commands
# ═══════════════════════════════════════════════════════════════════

def _cmd_test(args: argparse.Namespace) -> None:
    """Evaluate a trained model on the validation set."""
    import torch
    from elysia_cv.config import load_cv_config_with_object

    cfg = load_cv_config_with_object(args.config)
    # Box-supervised baselines count every detection above ``score_thr``, so the
    # threshold materially changes MAE.  Sweeping it on val (never on test) is
    # the only fair way to compare them against density-map counters.
    if getattr(args, "set", None):
        cfg = _apply_cli_overrides(cfg, args.set)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build model
    model = _build_model_from_config(cfg)
    model = model.to(device)
    model.eval()

    # Load checkpoint
    from elysia_cv.checkpoint_utils import find_checkpoint, load_checkpoint
    ckpt_path = args.checkpoint or find_checkpoint(cfg.run.output_dir)
    if not ckpt_path or not os.path.exists(ckpt_path):
        print(f"ERROR: checkpoint not found. Use --checkpoint PATH.")
        sys.exit(1)
    load_checkpoint(ckpt_path, model, device)
    print(f"Loaded checkpoint: {ckpt_path}")

    split = getattr(args, "split", "val") or "val"

    # Counting models predict one scalar per image — separate evaluation path
    dump_path = getattr(args, "dump_preds", None)

    if getattr(model, "_is_counting", False):
        _test_counting(model, cfg, device, split, dump_path=dump_path)
        return

    # Box-supervised baselines are evaluated as counters (MAE/RMSE on the
    # number of boxes above score_thr), same protocol as the training hook.
    if getattr(model, "_is_yolo", False) or getattr(model, "_is_detection", False):
        _test_detection(model, cfg, device, split, dump_path=dump_path)
        return

    # Build dataloader for the requested split
    val_loader = _make_build_loader_fn(cfg, split=split)()

    # Build metrics for evaluation
    metrics = _build_metrics_from_config(cfg)

    # Run evaluation
    with torch.no_grad():
        for batch in val_loader:
            _eval_step(batch, model, device, metrics, cfg)

    # Report results
    print("\n" + "=" * 50)
    print(f"  Evaluation Results ({split})")
    print("=" * 50)
    _report_metrics(metrics)
    print("=" * 50)


def _build_metrics_from_config(cfg: Any) -> list:
    """Instantiate the metric list declared under ``eval.metrics``."""
    from elysia_cv.core.registry import METRICS

    metric_cfgs = getattr(cfg.eval, "metrics", [{"type": "Accuracy"}])
    if not isinstance(metric_cfgs, (list, tuple)):
        return [METRICS.build({"type": "Accuracy"})]
    if metric_cfgs and isinstance(metric_cfgs[0], str):
        # Legacy: ["Accuracy", "Top5Accuracy"] format
        return [METRICS.build({"type": m}) for m in metric_cfgs]
    return [METRICS.build(m) for m in metric_cfgs]


def _dump_pred_rows(path: str, rows: list[tuple[str, float, float]]) -> None:
    """Write ``image,pred,gt`` rows so paired significance tests are possible.

    MAE alone cannot tell whether two models differ beyond noise; a paired
    test (Wilcoxon signed-rank / bootstrap over images) needs the per-image
    residuals, which are otherwise thrown away after each batch.
    """
    import csv

    out_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "pred", "gt"])
        writer.writerows(rows)
    print(f"  {'dump_preds':<20s}: {out_path} ({len(rows)} rows)")


def _test_counting(
    model: torch.nn.Module,
    cfg: Any,
    device: torch.device,
    split: str,
    dump_path: str | None = None,
) -> None:
    """Evaluate a counting model (one scalar prediction per image)."""
    count_forward_test = getattr(model, "_forward_test_fn", None)
    if count_forward_test is None:
        from elysia_cv.models.counting.csnet import forward_test as count_forward_test

    loader = _make_build_loader_fn(cfg, split=split)()
    metrics = _build_metrics_from_config(cfg)

    rows: list[tuple[str, float, float]] = []
    num_samples = 0
    with torch.no_grad():
        for batch in loader:
            outputs = count_forward_test(model, batch, device=device)
            preds = outputs["pred_counts"].reshape(-1).tolist()
            gts = outputs.get("gt_counts")
            gts = gts.reshape(-1).tolist() if gts is not None else [0.0] * len(preds)
            num_samples += len(preds)
            if dump_path:
                names = list(batch.get("img_path", []) or [])
                for idx, (pred, gt) in enumerate(zip(preds, gts)):
                    name = names[idx] if idx < len(names) else f"#{len(rows)}"
                    rows.append((str(name), float(pred), float(gt)))
            for m in metrics:
                try:
                    m.update(pred_count=preds, gt_count=gts)
                except Exception:
                    pass

    print("\n" + "=" * 50)
    print(f"  Evaluation Results ({split})")
    print("=" * 50)
    _report_metrics(metrics)
    print(f"  {'num_samples':<20s}: {num_samples}")
    if dump_path:
        _dump_pred_rows(dump_path, rows)
    print("=" * 50)


def _test_detection(
    model: torch.nn.Module,
    cfg: Any,
    device: torch.device,
    split: str,
    dump_path: str | None = None,
) -> None:
    """Evaluate a box-supervised detector as a counter (MAE/RMSE).

    Mirrors the training-time hook: every image contributes a prediction
    (including ``count = 0`` when the detector finds nothing), and the
    count is the number of boxes with ``score >= score_thr``.
    """
    from elysia_cv.metrics.counting import CountingMetrics
    from elysia_cv.models.detection.fcos.runtime import forward_test as fcos_forward_test
    from elysia_cv.models.detection.yolo.runtime import forward_test as yolo_forward_test

    is_yolo = bool(getattr(model, "_is_yolo", False))
    forward_test_fn = getattr(model, "_forward_test_fn", None)
    if forward_test_fn is None:
        forward_test_fn = yolo_forward_test if is_yolo else fcos_forward_test

    loader = _make_build_loader_fn(cfg, split=split)()
    metrics = _build_metrics_from_config(cfg)
    thr = max(
        [getattr(m, "score_thr", 0.25) for m in metrics
         if isinstance(m, CountingMetrics)] or [0.25]
    )

    rows: list[tuple[str, float, float]] = []
    num_samples = 0
    with torch.no_grad():
        for batch in loader:
            outputs = forward_test_fn(model, batch, device=device)
            preds = outputs.get("pred_instances", [])
            gt_bboxes = batch.get("gt_bboxes", [])
            gt_labels = batch.get("gt_labels", [])

            for i in range(len(preds)):
                if is_yolo:
                    det = preds[i]
                    n_pred = int((det[:, 4] >= thr).sum().item()) if det.numel() else 0
                else:
                    scores_i = preds[i]["scores"]
                    n_pred = int((scores_i >= thr).sum().item()) if scores_i.numel() else 0
                n_gt = len(gt_bboxes[i]) if i < len(gt_bboxes) else 0
                num_samples += 1
                if dump_path:
                    paths = list(batch.get("img_path", []) or [])
                    name = paths[i] if i < len(paths) else f"#{len(rows)}"
                    rows.append((str(name), float(n_pred), float(n_gt)))

                for m in metrics:
                    if isinstance(m, CountingMetrics):
                        try:
                            m.update(pred_count=[n_pred], gt_count=[n_gt])
                        except Exception:
                            pass
                        continue
                    try:
                        if is_yolo:
                            det = preds[i]
                            m.update(
                                pred_boxes=det[:, :4],
                                pred_scores=det[:, 4],
                                pred_labels=det[:, 5].long(),
                                gt_boxes=gt_bboxes[i],
                                gt_labels=gt_labels[i] if i < len(gt_labels) else None,
                            )
                        else:
                            m.update(
                                pred_boxes=preds[i]["bboxes"],
                                pred_scores=preds[i]["scores"],
                                pred_labels=preds[i]["labels"],
                                gt_boxes=gt_bboxes[i],
                                gt_labels=gt_labels[i] if i < len(gt_labels) else None,
                            )
                    except Exception:
                        pass

    print("\n" + "=" * 50)
    print(f"  Evaluation Results ({split})")
    print("=" * 50)
    _report_metrics(metrics)
    print(f"  {'num_samples':<20s}: {num_samples}")
    print(f"  {'score_thr':<20s}: {thr}")
    if dump_path:
        _dump_pred_rows(dump_path, rows)
    print("=" * 50)


def _eval_step(
    batch: dict,
    model: torch.nn.Module,
    device: torch.device,
    metrics: list,
    cfg: Any,
) -> None:
    """One evaluation step — routes to classification or detection path."""
    model_type = str(getattr(cfg.model, "type", ""))

    if "fcos" in model_type or "detection" in model_type:
        # Detection: use forward_test + decode + per-image update
        from elysia_cv.models.detection.fcos.runtime import forward_test

        outputs = forward_test(model, batch, device=device)
        preds = outputs.get("pred_instances", [])
        gt_bboxes = batch.get("gt_bboxes", [])
        gt_labels = batch.get("gt_labels", [])

        for i in range(len(preds)):
            for m in metrics:
                try:
                    m.update(
                        pred_boxes=preds[i]["bboxes"],
                        pred_scores=preds[i]["scores"],
                        pred_labels=preds[i]["labels"],
                        gt_boxes=gt_bboxes[i],
                        gt_labels=gt_labels[i],
                    )
                except Exception:
                    pass
        return

    # Classification (default)
    if isinstance(batch, dict) and "inputs" in batch:
        inputs = batch["inputs"].to(device, non_blocking=True)
        labels = batch.get("gt_label", batch.get("labels"))
        if labels is not None:
            labels = labels.to(device, non_blocking=True)
    else:
        inputs = batch.to(device)
        labels = None

    outputs = model(inputs)
    if isinstance(outputs, dict):
        logits = outputs.get("logits", outputs)
    else:
        logits = outputs

    for m in metrics:
        if labels is not None:
            m.update(logits, labels)
        else:
            m.update(logits)


def _report_metrics(metrics: list) -> None:
    """Print metric results."""
    for m in metrics:
        try:
            val = m.compute()
            name = m.__class__.__name__
            if isinstance(val, dict):
                for k, v in val.items():
                    print(f"  {k:<20s}: {float(v):.4f}")
            else:
                print(f"  {name:<20s}: {float(val):.4f}")
        except Exception as exc:
            print(f"  {m.__class__.__name__:<20s}: (error: {exc})")


def _cmd_infer(args: argparse.Namespace) -> None:
    """Run inference on image(s) or video(s).  Auto-detects model type.

    Classification → top‑5 predictions per image.
    Detection     → bbox + score per image.
    Video         → clip‑level top‑5 prediction.

    Uses the same config / model_builder as ``_cmd_train`` so that
    preprocessing parameters (resize, normalize, input format) are
    read from the config file — no hardcoded transforms.
    """
    import json
    from pathlib import Path
    import torch
    from PIL import Image
    from elysia_cv.config import load_cv_config_with_object
    from elysia_cv.model_builder import build_model_from_config
    from elysia_cv.checkpoint_utils import find_checkpoint, load_checkpoint

    cfg = load_cv_config_with_object(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_type = str(getattr(cfg.model, "type", "unknown"))

    # -- build model, load checkpoint --
    model = build_model_from_config(cfg.model)
    model = model.to(device)
    model.eval()

    ckpt_path = args.checkpoint or find_checkpoint(cfg.run.output_dir)
    if not ckpt_path or not os.path.exists(ckpt_path):
        print("ERROR: checkpoint not found. Use --checkpoint PATH.")
        sys.exit(1)
    load_checkpoint(ckpt_path, model, device)
    print(f"Model: {model_type}  |  Checkpoint: {ckpt_path}")

    # -- collect input paths --
    input_root = Path(args.input)
    ext_map = {".jpg", ".jpeg", ".png", ".bmp", ".webp",
               ".avi", ".mp4", ".mkv", ".mov"}
    if input_root.is_dir():
        files = sorted(p for p in input_root.iterdir()
                       if p.suffix.lower() in ext_map)
    else:
        files = [input_root]
    if not files:
        print("No supported files found.")
        sys.exit(1)

    # -- run inference --
    results = []
    for f in files:
        if f.suffix.lower() in {".avi", ".mp4", ".mkv", ".mov"}:
            entry = _infer_one_video(f, model, model_type, device)
        else:
            entry = _infer_one_image(f, model, model_type, device)
        results.append(entry)
        _print_prediction(entry)

    if len(results) > 1:
        out_json = "inference_results.json"
        with open(out_json, "w") as fh:
            json.dump(results, fh, indent=2, ensure_ascii=False)
        print(f"\nSaved: {out_json}")


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def _infer_one_image(filepath: Path, model, model_type: str,
                     device: torch.device) -> dict[str, Any]:
    """Single‑image inference (classification / detection)."""
    from PIL import Image
    from torchvision import transforms as T
    import torch

    img = Image.open(filepath).convert("RGB")
    img_size = _guess_img_size(model_type)
    tensor = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)

    entry: dict[str, Any] = {"file": str(filepath)}
    if isinstance(outputs, dict):
        if "logits" in outputs:
            probs = torch.softmax(outputs["logits"], dim=1)[0]
            top5 = probs.topk(min(5, probs.size(0)))
            entry["predictions"] = [
                {"class": int(idx), "conf": float(val)}
                for idx, val in zip(top5.indices, top5.values)
            ]
        elif "boxes" in outputs or "pred_boxes" in outputs:
            boxes = outputs.get("boxes", outputs.get("pred_boxes", []))
            scores = outputs.get("scores", outputs.get("pred_scores", []))
            labels = outputs.get("labels", outputs.get("pred_labels", []))
            entry["detections"] = [
                {"bbox": _tensor_to_list(b), "score": float(s), "label": int(l) if l is not None else -1}
                for b, s, l in zip(boxes, scores, labels)
            ] if len(boxes) else []
    else:
        probs = torch.softmax(outputs, dim=1)[0]
        top5 = probs.topk(min(5, probs.size(0)))
        entry["predictions"] = [
            {"class": int(idx), "conf": float(val)}
            for idx, val in zip(top5.indices, top5.values)
        ]
    return entry


def _infer_one_video(filepath: Path, model, model_type: str,
                     device: torch.device) -> dict[str, Any]:
    """Single‑clip video inference."""
    import torch
    import numpy as np
    try:
        import decord
    except ImportError:
        decord = None

    # Fallback: load frames via OpenCV
    import cv2
    cap = cv2.VideoCapture(str(filepath))
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()

    if not frames:
        raise RuntimeError(f"No frames read from {filepath}")

    # Sample 8 frames uniformly
    num_sample = 8
    indices = np.linspace(0, len(frames) - 1, num_sample, dtype=int)
    sampled = [frames[i] for i in indices]

    from torchvision import transforms as T
    import torch
    img_size = _guess_img_size(model_type)
    tensors = []
    for frm in sampled:
        t = T.Compose([
            T.ToPILImage(),
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.45, 0.45, 0.45], std=[0.225, 0.225, 0.225]),
        ])(frm)
        tensors.append(t)
    clip = torch.stack(tensors, dim=1).unsqueeze(0).to(device)  # [1, C, T, H, W]

    with torch.no_grad():
        outputs = model(clip)

    entry: dict[str, Any] = {"file": str(filepath), "num_frames": len(frames)}
    if isinstance(outputs, dict) and "logits" in outputs:
        probs = torch.softmax(outputs["logits"], dim=1)[0]
        top5 = probs.topk(min(5, probs.size(0)))
        entry["predictions"] = [
            {"class": int(idx), "conf": float(val)}
            for idx, val in zip(top5.indices, top5.values)
        ]
    return entry


def _guess_img_size(model_type: str) -> int:
    """Default input size per model family."""
    if model_type in ("videomae",):
        return 224
    if model_type in ("xclip", "st_adapter", "stadapter"):
        return 224
    if model_type in ("r3d", "mc3", "r2plus1d", "s3d"):
        return 112
    return 224


def _tensor_to_list(t) -> list[float]:
    """Convert a tensor/array to a JSON‑friendly list."""
    import torch, numpy as np
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().tolist()
    if isinstance(t, np.ndarray):
        return t.tolist()
    return list(t)


def _print_prediction(entry: dict[str, Any]) -> None:
    """Pretty‑print one inference result."""
    print(f"\n{Path(entry['file']).name}")
    if "predictions" in entry:
        for rank, p in enumerate(entry["predictions"]):
            marker = " *" if rank == 0 else "  "
            print(f"  {marker} class_{p['class']:>4d}  {p['conf']:.4f}")
    if "detections" in entry:
        print(f"  {len(entry['detections'])} detections")
        for d in entry["detections"][:5]:
            print(f"    bbox={[f'{x:.0f}' for x in d['bbox']]}  score={d['score']:.4f}  label={d['label']}")


# ═══════════════════════════════════════════════════════════════════
#  Generic model builder (decoupled from cassava)
# ═══════════════════════════════════════════════════════════════════

def _build_model_from_config(cfg: Any) -> torch.nn.Module:
    """Build a model from config using the shared model_builder.
    
    Delegates to ``elysia_cv.model_builder.build_model_from_config``
    which is the single source of truth for all model routing.
    """
    from elysia_cv.model_builder import build_model_from_config
    return build_model_from_config(cfg.model)


def _cmd_models(args: argparse.Namespace) -> None:
    """List all discovered model plugins."""
    print("Available model plugins:")
    print("=" * 60)
    try:
        from elysia_cv.models.registry import ModelRegistry
        registry = ModelRegistry.discover()
        for name in sorted(registry.entries.keys()):
            plugin = registry.entries[name].plugin
            task = getattr(plugin, "task_type", "?")
            print(f"  {name:<30s}  [{task}]")
        print(f"\nTotal: {len(registry)} model(s)")
    except Exception as exc:
        print(f"  (discovery failed: {exc})")


def _cmd_config_dump(args: argparse.Namespace) -> None:
    """Dump the fully-resolved config (with _base_ inheritance expanded)."""
    from elysia_cv.config import load_cv_config_with_object

    cfg = load_cv_config_with_object(args.config)
    if args.set:
        cfg = _apply_cli_overrides(cfg, args.set)

    d = cfg.dump()

    # Try YAML first for readability
    try:
        import yaml
        print(yaml.dump(d, default_flow_style=False, sort_keys=False, allow_unicode=True))
    except ImportError:
        import json
        print(json.dumps(d, indent=2, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()