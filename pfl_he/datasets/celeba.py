import random

import numpy
import torch
import torch.nn as nn
import torch.nn.functional as F
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

from .base import DatasetSpec, seed_worker_zero


class Net(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.flatten_dim = 32 * 5 * 5
        self.fc = nn.Linear(self.flatten_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = self.pool(F.relu(self.conv4(x)))
        x = x.view(-1, self.flatten_dim)
        return self.fc(x)


class FedPerNet(nn.Module):
    """Same architecture; conv stack is the shared backbone, the linear layer is the personalised head."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
        )
        self.flatten_dim = 32 * 5 * 5
        self.head = nn.Linear(self.flatten_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = x.view(-1, self.flatten_dim)
        return self.head(x)


class CelebASpec(DatasetSpec):
    name = "celebA"
    num_classes = 2  # task: "Smiling"

    def federated_dataset(self):
        return FederatedDataset(dataset="flwrlabs/celeba",
                                partitioners={"train": IidPartitioner(num_partitions=self.num_partitions)})

    def make_model(self, cfg, split=False):
        return (FedPerNet if split else Net)(num_classes=self.num_classes)

    def make_loaders(self, partition, cfg, test_size, reseed_global_rng=False):
        split = partition.train_test_split(test_size=test_size, seed=cfg.seed)
        print(f"{len(split['train'])} training examples and {len(split['test'])} test examples")
        tf = Compose([Resize((84, 84)), ToTensor(), Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])])

        def apply_transforms(batch):
            batch["image"] = [tf(img) for img in batch["image"]]
            return batch

        if reseed_global_rng:
            # Ditto/FedPer scripts re-seeded numpy/random from torch's seed on every loader build.
            worker_seed = torch.initial_seed() % 2**32
            numpy.random.seed(worker_seed)
            random.seed(worker_seed)
        g = torch.Generator()
        g.manual_seed(0)
        train = DataLoader(split["train"].with_transform(apply_transforms), batch_size=32,
                           worker_init_fn=seed_worker_zero, generator=g)
        test = DataLoader(split["test"].with_transform(apply_transforms), batch_size=32,
                          worker_init_fn=seed_worker_zero, generator=g)
        return train, test

    def batch_to_xy(self, batch, device, cfg):
        images = batch["image"].to(device)
        if cfg.float_16:
            images = images.half()
        return images, batch["Smiling"].to(device).long()
