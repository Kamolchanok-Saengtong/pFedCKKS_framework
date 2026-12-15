"""Dataset specs: partitioning, models, data loaders and batch unpacking for FEMNIST, CelebA, Sentiment140."""
from .base import DatasetSpec  # noqa: F401
from .celeba import CelebASpec
from .femnist import FemnistSpec
from .sentiment import SentimentSpec

_REGISTRY = {"femnist": FemnistSpec, "celebA": CelebASpec, "sentiment": SentimentSpec}


def get_dataset(name: str) -> DatasetSpec:
    return _REGISTRY[name]()
