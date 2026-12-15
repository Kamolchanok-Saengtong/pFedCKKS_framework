import torch
import torch.nn as nn
import torch.nn.functional as F
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import DirichletPartitioner
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor

from .base import DatasetSpec, seed_worker_zero


class Net(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, padding=2)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)
        self.flatten_dim = 7 * 7 * 64
        self.fc1 = nn.Linear(self.flatten_dim, 2048)
        self.fc2 = nn.Linear(2048, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))   # -> [batch, 32, 14, 14]
        x = self.pool(F.relu(self.conv2(x)))   # -> [batch, 64, 7, 7]
        x = x.view(-1, self.flatten_dim)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class FedPerNet(nn.Module):
    """Same architecture; conv layers are the shared backbone, the MLP is the personalised head."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool2d(2, 2),
        )
        self.flatten_dim = 7 * 7 * 64
        self.head = nn.Sequential(nn.Linear(self.flatten_dim, 2048), nn.ReLU(), nn.Linear(2048, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = x.view(-1, self.flatten_dim)
        return self.head(x)


class FemnistSpec(DatasetSpec):
    name = "femnist"
    num_classes = 62

    def federated_dataset(self):
        partitioner = DirichletPartitioner(num_partitions=self.num_partitions, alpha=0.1, partition_by="writer_id")
        return FederatedDataset(dataset="flwrlabs/femnist", partitioners={"train": partitioner})

    def make_model(self, cfg, split=False):
        return (FedPerNet if split else Net)(num_classes=self.num_classes)

    def make_loaders(self, partition, cfg, test_size, reseed_global_rng=False):
        split = partition.train_test_split(test_size=test_size, seed=cfg.seed)
        print(f"{len(split['train'])} training examples and {len(split['test'])} test examples")
        tf = Compose([ToTensor(), Normalize((0.1307,), (0.3081,))])

        def apply_transforms(batch):
            batch["image"] = [tf(img) for img in batch["image"]]
            return batch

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
        return images, batch["character"].to(device)
