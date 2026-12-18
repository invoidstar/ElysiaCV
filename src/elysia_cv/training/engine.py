"""TrainingEngine — wires config, model, data, and loop into a single entry point.

This is the equivalent of ElysiaRobot's native_engine.py. It takes a
:class:`CVConfig` and builds all components, then runs the training loop.
"""

from __future__ import annotations

from typing import Any, Callable

import torch

from elysia_cv.config.config import CVConfig
from elysia_cv.training.distributed import (
    DistributedContext,
    configure_cuda_backend,
    init_distributed_from_env,
    destroy_distributed,
    wrap_ddp,
)
from elysia_cv.training.strategy import ExecutionStrategy
from elysia_cv.training.cadence import CadenceController
from elysia_cv.training.loop import TrainerLoop
from elysia_cv.training.hooks.base import HookBus
from elysia_cv.training.hooks.logger import LoggerHook
from elysia_cv.training.hooks.checkpoint import CheckpointHook
from elysia_cv.training.hooks.lr_scheduler import LrSchedulerHook
from elysia_cv.training.hooks.evaluation import EvalHook
from elysia_cv.training.hooks.metric_history import MetricHistory
from elysia_cv.training.hooks.early_stopping import EarlyStoppingHook
from elysia_cv.training.ema import ModelEMA, EMAHook
from elysia_cv.training.swa import SWA, SWAHook
from elysia_cv.optim.optimizers import build_optimizer
from elysia_cv.optim.schedulers import build_scheduler


class TrainingEngine:
    """Top-level training entry point.

    Usage::

        config = load_cv_config_with_object("configs/experiments/resnet50_imagenet.yaml")
        engine = TrainingEngine(
            config,
            build_model_fn=_my_build_model,
            build_train_loader_fn=_my_build_train_loader,
            build_val_loader_fn=_my_build_val_loader,
        )
        engine.run()
    """

    def __init__(
        self,
        config: CVConfig,
        *,
        build_model_fn: Callable[[], torch.nn.Module] | None = None,
        build_train_loader_fn: Callable[[], Any] | None = None,
        build_val_loader_fn: Callable[[], Any | None] | None = None,
    ) -> None:
        self.config = config
        self._dist_ctx: DistributedContext | None = None
        self._build_model_fn = build_model_fn
        self._build_train_loader_fn = build_train_loader_fn
        self._build_val_loader_fn = build_val_loader_fn

    def run(self, resume_from: str | None = None) -> None:
        """Full training pipeline: init → build → loop → cleanup.

        Args:
            resume_from: Path to a checkpoint to resume from.
        """
        # 1. Distributed init + CUDA
        self._dist_ctx = init_distributed_from_env()
        configure_cuda_backend()
        device = torch.device(f"cuda:{self._dist_ctx.local_rank}" if torch.cuda.is_available() else "cpu")

        # 2. Build dataloaders
        train_loader = self._build_train_loader()
        val_loader = self._build_val_loader()

        # 3. Build model
        model = self._build_model()
        model = model.to(device)

        # Wrap with distributed strategy (DDP or FSDP)
        strategy = self.config.engine.strategy
        if strategy == "fsdp":
            from elysia_cv.training.distributed import wrap_fsdp
            model = wrap_fsdp(model, self._dist_ctx)
        else:
            model = wrap_ddp(
                model, self._dist_ctx,
                find_unused_parameters=self.config.engine.distributed.ddp_find_unused_parameters,
                broadcast_buffers=self.config.engine.distributed.ddp_broadcast_buffers,
                bucket_cap_mb=self.config.engine.distributed.ddp_bucket_cap_mb,
                gradient_as_bucket_view=self.config.engine.distributed.ddp_gradient_as_bucket_view,
                static_graph=self.config.engine.distributed.ddp_static_graph,
            )

        # 4. Build optimizer + scheduler
        optimizer = build_optimizer(model, {"type": self.config.optim.type, **self.config.optim.params})
        scheduler = build_scheduler(optimizer, {
            "type": self.config.schedule.type,
            "steps": self.config.schedule.steps,
            "base_lr": self.config.schedule.base_lr,
            "min_lr": self.config.schedule.min_lr,
            "warmup_steps": self.config.schedule.warmup_steps,
            "params": dict(self.config.schedule.params),
        })

        # 5. Build AMP / precision context
        precision = self.config.engine.precision
        autocast_ctx, grad_scaler = _build_autocast(precision, device)

        # 6. Build strategy
        strategy = ExecutionStrategy(
            grad_accum_steps=self.config.engine.optimization.gradient_accumulation_steps,
            grad_clip_norm=self.config.engine.optimization.grad_clip_norm,
        )

        # 7. Build hooks (order matters: Checkpoint → Logger for final summary)
        ckpt_hook = CheckpointHook(
            output_dir=self.config.run.output_dir,
            save_freq=self.config.eval.eval_freq,
            save_best_metric=self.config.eval.save_best,
            save_final=self.config.eval.save_final,
        )
        hooks = HookBus()
        hooks.register(ckpt_hook)
        hooks.register(LrSchedulerHook())
        hooks.register(LoggerHook(
            log_freq=self.config.tracking.log_freq,
            total_steps=self.config.schedule.steps,
        ))
        # 8. MetricHistory + EvalHook
        metric_history = MetricHistory(output_dir=self.config.run.output_dir)
        hooks.register(metric_history)

        # 7.5. Model EMA + SWA (optional, built before EvalHook so we can pass them)
        ema: ModelEMA | None = None
        swa: SWA | None = None

        if self.config.engine.optimization.ema_enable:
            ema = ModelEMA(
                model,
                decay=self.config.engine.optimization.ema_decay,
            )
            hooks.register(EMAHook(ema))

        if self.config.engine.optimization.swa_enable:
            swa = SWA(
                model,
                start_step=getattr(self.config.engine.optimization, "swa_start_step", 9000),
                interval=getattr(self.config.engine.optimization, "swa_interval", 500),
            )
            hooks.register(SWAHook(swa))

        if val_loader is not None:
            hooks.register(EvalHook(
                dataloader=val_loader,
                eval_freq=self.config.eval.eval_freq,
                metrics=self.config.eval.metrics,
                save_best_metric=self.config.eval.save_best,
                ema=ema,
                swa=swa,
                metric_history=metric_history,
            ))

            # 7.7. Early Stopping (optional)
            if self.config.eval.early_stop_enable:
                hooks.register(EarlyStoppingHook(
                    metric=self.config.eval.early_stop_metric,
                    mode=self.config.eval.early_stop_mode,
                    patience=self.config.eval.early_stop_patience,
                    min_delta=self.config.eval.early_stop_min_delta,
                ))

        # 7.6. Batch transforms (MixUp etc.) — built from data config
        batch_transforms = self._build_batch_transforms()

        # 8. Build cadence
        cadence = CadenceController(
            log_freq=self.config.tracking.log_freq,
            eval_freq=self.config.eval.eval_freq,
        )

        # 9. Loop
        loop = TrainerLoop(
            model=model,
            optimizer=optimizer,
            dataloader=train_loader,
            device=device,
            max_steps=self.config.schedule.steps,
            strategy=strategy,
            callback=hooks,
            scheduler=scheduler,
            distributed=self._dist_ctx,
            cadence=cadence,
            autocast_ctx=autocast_ctx,
            grad_scaler=grad_scaler,
            batch_transforms=batch_transforms,
        )

        # 9.5. Resume from checkpoint if requested
        if resume_from:
            restored_step = _resume_from_checkpoint(resume_from, model, optimizer, scheduler, loop)
            if self._dist_ctx.is_main_process:
                print(f"  [resume] Restored step {restored_step}, starting from {loop.state.global_step}",
                      flush=True)

        # 10. Run
        if self._dist_ctx.is_main_process:
            ddp_info = f" (DDP, world_size={self._dist_ctx.world_size})" if self._dist_ctx.enabled else ""
            print(f"  Engine: TrainerLoop{ddp_info}, device={device}", flush=True)

        try:
            loop.run()
        finally:
            destroy_distributed(self._dist_ctx)

    # ------------------------------------------------------------------
    # Build helpers — override via constructor functions or subclass
    # ------------------------------------------------------------------

    def _build_train_loader(self) -> Any:
        """Build training DataLoader from config, or use injected function."""
        if self._build_train_loader_fn is not None:
            return self._build_train_loader_fn()
        return _build_loader_from_config(self.config.data.train, self.config)

    def _build_batch_transforms(self) -> list:
        """Build batch-level transforms (MixUp etc.) from data config."""
        train_cfg = self.config.data.train
        batch_cfg = getattr(train_cfg, "batch_transforms", None)
        if batch_cfg is None:
            return []
        from elysia_cv.data.transforms import build_batch_pipeline
        return build_batch_pipeline(list(batch_cfg))

    def _build_val_loader(self) -> Any | None:
        """Build validation DataLoader from config, or use injected function."""
        if self._build_val_loader_fn is not None:
            return self._build_val_loader_fn()
        val_cfg = self.config.data.val
        if not val_cfg.dataset_root:
            return None
        return _build_loader_from_config(val_cfg, self.config)

    def _build_model(self) -> torch.nn.Module:
        """Build model from config, or use injected function.

        Priority: injected function > shared model_builder.
        """
        if self._build_model_fn is not None:
            return self._build_model_fn()

        from elysia_cv.model_builder import build_model_from_config
        return build_model_from_config(self.config.model)


def _build_loader_from_config(data_cfg: Any, full_config: Any = None) -> Any:
    """Build a DataLoader from a DataSubSection, routing to the right dataset."""
    from elysia_cv.data.dataloader import build_dataloader

    dataset = _build_dataset(data_cfg)

    # Detection tasks need custom collate for variable-size images
    collate_fn = None
    dataset_name = getattr(data_cfg, "dataset_name", "")

    transform_types = {
        t.get("type") for t in (getattr(data_cfg, "transforms", None) or []) if isinstance(t, dict)
    }
    if "PackCountInputs" in transform_types:
        from elysia_cv.models.counting.csnet.runtime import collate_count_batch
        collate_fn = collate_count_batch
    elif "PackDensityInputs" in transform_types:
        from elysia_cv.models.counting.density.runtime import collate_density_batch
        collate_fn = collate_density_batch
    elif "PackPointInputs" in transform_types:
        from elysia_cv.models.counting.p2pnet.runtime import collate_point_batch
        collate_fn = collate_point_batch
    elif "PackLocalCountInputs" in transform_types:
        from elysia_cv.models.counting.tasselnet.runtime import collate_local_count_batch
        collate_fn = collate_local_count_batch
    elif dataset_name.upper() == "COCO":
        from elysia_cv.models.detection.fcos.runtime import (
            _collate_detection_batch,
        )
        collate_fn = _collate_detection_batch
    elif dataset_name.upper() == "CROPANDWEED":
        from elysia_cv.models.detection.fcos.runtime import (
            _collate_detection_batch,
        )
        collate_fn = _collate_detection_batch
    elif dataset_name.upper() in ("GWHD2021", "GWHD", "MTC", "MTC_MAIZE", "FSC147", "FSC-147"):
        from elysia_cv.models.detection.fcos.runtime import (
            _collate_detection_batch,
        )
        collate_fn = _collate_detection_batch

    return build_dataloader(
        dataset,
        batch_size=data_cfg.batch_size,
        num_workers=data_cfg.num_workers,
        prefetch_factor=getattr(data_cfg, "prefetch_factor", 2),
        pin_memory=data_cfg.pin_memory,
        persistent_workers=data_cfg.persistent_workers,
        drop_last=data_cfg.drop_last,
        shuffle=(data_cfg.split == "train" or "train" in data_cfg.split),
        collate_fn=collate_fn,
    )


def _build_dataset(data_cfg: Any) -> Any:
    """Route to the correct dataset class based on ``dataset_name``."""
    dataset_name = getattr(data_cfg, "dataset_name", "")
    transforms = list(getattr(data_cfg, "transforms", []))

    if dataset_name.upper() == "COCO":
        from elysia_cv.data import CocoDetectionDataset
        return CocoDetectionDataset(
            root=str(data_cfg.dataset_root or ""),
            split=str(data_cfg.split),
            transforms=transforms,
        )

    if dataset_name.upper() == "CROPANDWEED":
        from elysia_cv.data import CropAndWeedDataset
        label_mode = str(getattr(data_cfg, "label_mode", "full"))
        return CropAndWeedDataset(
            root=str(data_cfg.dataset_root or ""),
            split=str(data_cfg.split),
            transforms=transforms,
            label_mode=label_mode,
        )

    if dataset_name.upper() in ("GWHD2021", "GWHD"):
        from elysia_cv.data import GWHD2021Dataset
        return GWHD2021Dataset(
            root=str(data_cfg.dataset_root or ""),
            split=str(data_cfg.split),
            transforms=transforms,
            split_file=str(getattr(data_cfg, "split_file", "") or ""),
        )

    if dataset_name.upper() in ("MTC", "MTC_MAIZE"):
        from elysia_cv.data import MTCDataset
        kwargs = {}
        if float(getattr(data_cfg, "point_radius", 0.0)) > 0:
            kwargs["point_radius"] = float(data_cfg.point_radius)
        return MTCDataset(
            root=str(data_cfg.dataset_root or ""),
            split=str(data_cfg.split),
            transforms=transforms,
            **kwargs,
        )

    if dataset_name.upper() in ("FSC147", "FSC-147"):
        from elysia_cv.data import FSC147Dataset
        kwargs = {}
        if float(getattr(data_cfg, "point_radius", 0.0)) > 0:
            kwargs["point_radius"] = float(data_cfg.point_radius)
        return FSC147Dataset(
            root=str(data_cfg.dataset_root or ""),
            split=str(data_cfg.split),
            transforms=transforms,
            **kwargs,
        )

    if dataset_name.upper() == "VIDEO":
        from elysia_cv.data import VideoDataset
        video_format = str(getattr(data_cfg, "format", "kinetics"))
        return VideoDataset(
            root=str(data_cfg.dataset_root or ""),
            split=str(data_cfg.split),
            format=video_format,
            transforms=transforms,
        )

    # Default: ImageFolderDataset
    from elysia_cv.data.dataset import ImageFolderDataset
    return ImageFolderDataset(
        root=str(data_cfg.dataset_root or ""),
        split=str(data_cfg.split),
        transforms=transforms,
    )


# ═══════════════════════════════════════════════════════════════
# Precision helpers
# ═══════════════════════════════════════════════════════════════

def _resume_from_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    loop: Any,
) -> int:
    """Restore model/optimizer/scheduler/step from a checkpoint.

    Returns the restored step number.
    """
    from elysia_cv.training.distributed import unwrap_model

    ckpt = torch.load(path, map_location="cpu")
    raw_model = unwrap_model(model)
    raw_model.load_state_dict(ckpt["model_state_dict"])

    if "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if "scheduler_state_dict" in ckpt and scheduler is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    step = int(ckpt.get("step", 0))
    epoch = int(ckpt.get("epoch", 0))
    loop.state.global_step = step
    loop.state.epoch = epoch

    return step


def _build_autocast(precision: Any, device: torch.device) -> tuple[Any, Any]:
    """Build autocast context and optional GradScaler from config.

    Returns (autocast_ctx_or_null, grad_scaler_or_None).
    """
    if not precision.mixed_precision or device.type != "cuda" or not torch.cuda.is_available():
        from contextlib import nullcontext
        return nullcontext(), None

    try:
        if precision.dtype == "float16":
            ctx = torch.cuda.amp.autocast(dtype=torch.float16)
            scaler = torch.cuda.amp.GradScaler()
            return ctx, scaler
        elif precision.dtype == "bfloat16":
            if torch.cuda.is_bf16_supported():
                ctx = torch.cuda.amp.autocast(dtype=torch.bfloat16)
                return ctx, None
            else:
                # bf16 not supported on this GPU → fall back
                from contextlib import nullcontext
                return nullcontext(), None
        else:
            from contextlib import nullcontext
            return nullcontext(), None
    except Exception:
        from contextlib import nullcontext
        return nullcontext(), None