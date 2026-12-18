"""P2PNet plugin — point-set counting model spec."""

from __future__ import annotations

from elysia_cv.core.api_version import CORE_API_VERSION
from elysia_cv.core.capabilities import MODEL_PLUGIN_CAPABILITIES
from elysia_cv.core.plugin import SimpleModelPlugin
from elysia_cv.core.readiness import PluginReadinessLevel
from elysia_cv.models.contract import ModelSpec


def get_model_plugin() -> SimpleModelPlugin:
    """Return the point-set counting plugin (point supervision)."""
    return SimpleModelPlugin(
        name="p2pnet_counting",
        task_type="counting",
        api_version=CORE_API_VERSION,
        capabilities=MODEL_PLUGIN_CAPABILITIES,
        readiness_level=PluginReadinessLevel.trainable,
        model_specs=[
            ModelSpec(
                name="p2pnet",
                task_type="counting",
                backbone="VGG16_truncated",
                head="PointSetRefine",
                input_size=(512, 512),
                num_params=16_500_000,
                extra={"num_points": 256, "score_threshold": 0.5},
            ),
        ],
    )


MODEL_PLUGIN = get_model_plugin()
