from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn
from flwr_datasets import FederatedDataset


class DatasetSpec:
    """Everything that differs between datasets. Algorithms and the runner only talk to this interface."""

    name: str = ""
    num_classes: int = 2
    num_partitions: int = 100

    def federated_dataset(self) -> FederatedDataset:
        raise NotImplementedError

    def make_model(self, cfg, split: bool = False) -> nn.Module:
        """``split=True`` returns the FedPer variant with ``backbone`` / ``head`` sub-modules."""
        raise NotImplementedError

    def make_loaders(self, partition, cfg, test_size: float, reseed_global_rng: bool = False):
        """Split one client partition into train/test and return ``(trainloader, testloader)``."""
        raise NotImplementedError

    def batch_to_xy(self, batch, device, cfg):
        """Turn a raw batch into ``(inputs, labels)`` on ``device`` (applies float16 if enabled)."""
        raise NotImplementedError


def seed_worker_zero(worker_id):
    np.random.seed(0)
    random.seed(0)


def seed_worker_from_torch(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
