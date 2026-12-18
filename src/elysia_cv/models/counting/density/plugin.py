"""Density-map counting plugin — MCNN / CSRNet model specs."""

from __future__ import annotations

from elysia_cv.core.api_version import CORE_API_VERSION
from elysia_cv.core.capabilities import MODEL_PLUGIN_CAPABILITIES
from elysia_cv.core.plugin import SimpleModelPlugin
from elysia_cv.core.readiness import PluginReadinessLevel
from elysia_cv.models.contract import ModelSpec


def get_model_plugin() -> SimpleModelPlugin:
    """Return the density-map counting plugin (point / box-centre supervision)."""
    return SimpleModelPlugin(
        name="density_counting",
        task_type="counting",
        api_version=CORE_API_VERSION,
        capabilities=MODEL_PLUGIN_CAPABILITIES,
        readiness_level=PluginReadinessLevel.trainable,
        model_specs=[
            ModelSpec(
                name="mcnn",
                task_type="counting",
                backbone="3-column CNN",
                head="DensityMap",
                input_size=(512, 512),
                num_params=130_000,
                extra={"output_stride": 4, "kernel_sizes": [9, 7, 5]},
            ),
            ModelSpec(
                name="csrnet",
                task_type="counting",
                backbone="VGG16_truncated",
                head="DilatedDensityMap",
                input_size=(512, 512),
                num_params=16_300_000,
                extra={"output_stride": 8},
            ),
        ],
    )


MODEL_PLUGIN = get_model_plugin()
