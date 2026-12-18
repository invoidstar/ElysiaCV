"""TransCrowd model plugin — exposes MODEL_PLUGIN for auto-discovery."""

from __future__ import annotations

from elysia_cv.core.api_version import CORE_API_VERSION
from elysia_cv.core.capabilities import MODEL_PLUGIN_CAPABILITIES
from elysia_cv.core.plugin import SimpleModelPlugin
from elysia_cv.core.readiness import PluginReadinessLevel
from elysia_cv.models.contract import ModelSpec


def get_model_plugin() -> SimpleModelPlugin:
    """Return the TransCrowd plugin (count-supervised counting baseline)."""
    return SimpleModelPlugin(
        name="transcrowd",
        task_type="counting",
        api_version=CORE_API_VERSION,
        capabilities=MODEL_PLUGIN_CAPABILITIES,
        readiness_level=PluginReadinessLevel.trainable,
        model_specs=[
            ModelSpec(
                name="transcrowd_gap",
                task_type="counting",
                backbone="DeiT-B/16",
                head="GAPRegression",
                input_size=(384, 384),
                num_params=86_000_000,
                extra={"variant": "gap", "pool_size": 48},
            ),
            ModelSpec(
                name="transcrowd_token",
                task_type="counting",
                backbone="DeiT-B/16",
                head="TokenRegression",
                input_size=(384, 384),
                num_params=86_000_000,
                extra={"variant": "token"},
            ),
        ],
    )


MODEL_PLUGIN = get_model_plugin()
