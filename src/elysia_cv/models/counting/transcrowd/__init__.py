"""TransCrowd — weakly-supervised (count-supervised) crowd counting with ViT."""

from elysia_cv.models.counting.transcrowd.model import TransCrowd
from elysia_cv.models.counting.transcrowd.runtime import build_model, forward_test, forward_train

__all__ = ["TransCrowd", "build_model", "forward_train", "forward_test"]
