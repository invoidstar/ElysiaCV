"""CSNet model plugin — exposes MODEL_PLUGIN for auto-discovery."""

from __future__ import annotations

from elysia_cv.core.api_version import CORE_API_VERSION
from elysia_cv.core.capabilities import MODEL_PLUGIN_CAPABILITIES
from elysia_cv.core.plugin import SimpleModelPlugin
from elysia_cv.core.readiness import PluginReadinessLevel
from elysia_cv.models.contract import ModelSpec


def get_model_plugin() -> SimpleModelPlugin:
    """Return the CSNet plugin (wheat head / generic object counting)."""
    return SimpleModelPlugin(
        name="csnet",
        task_type="counting",
        api_version=CORE_API_VERSION,
        capabilities=MODEL_PLUGIN_CAPABILITIES,
        readiness_level=PluginReadinessLevel.trainable,
        model_specs=[
            ModelSpec(
                name="csnet_vgg16",
                task_type="counting",
                backbone="VGG16_truncated",
                head="MultiGranularityMixer",
                input_size=(512, 512),
                num_params=101_000_000,
                extra={"patch_sizes": [16, 8, 4], "hidden_size": 256},
            ),
        ],
    )


MODEL_PLUGIN = get_model_plugin()
