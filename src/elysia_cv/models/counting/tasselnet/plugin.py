"""TasselNetV2 plugin — local-count regression model spec."""

from __future__ import annotations

from elysia_cv.core.api_version import CORE_API_VERSION
from elysia_cv.core.capabilities import MODEL_PLUGIN_CAPABILITIES
from elysia_cv.core.plugin import SimpleModelPlugin
from elysia_cv.core.readiness import PluginReadinessLevel
from elysia_cv.models.contract import ModelSpec


def get_model_plugin() -> SimpleModelPlugin:
    """Return the local-count counting plugin (point supervision)."""
    return SimpleModelPlugin(
        name="tasselnetv2_counting",
        task_type="counting",
        api_version=CORE_API_VERSION,
        capabilities=MODEL_PLUGIN_CAPABILITIES,
        readiness_level=PluginReadinessLevel.trainable,
        model_specs=[
            ModelSpec(
                name="tasselnetv2",
                task_type="counting",
                backbone="VGG16_truncated",
                head="LocalCountRegression",
                input_size=(224, 224),
                num_params=15_300_000,
                extra={"output_stride": 8, "patch_grid": 28},
            ),
        ],
    )


MODEL_PLUGIN = get_model_plugin()
