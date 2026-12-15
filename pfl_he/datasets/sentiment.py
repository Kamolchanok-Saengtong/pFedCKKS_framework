import json
import re
from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
from torch.utils.data import DataLoader

from .base import DatasetSpec, seed_worker_from_torch

EMBED_DIM = 20
MAX_LENGTH = 100


@lru_cache(maxsize=None)
def load_embeddings(path: str):
    """Returns ``(word_emb_arr, vocab)`` where ``vocab`` maps word -> index. Cached per process."""
    with open(path, "r") as f:
        embs = json.load(f)
    word_emb_arr = np.array(embs["emba"], dtype=np.float32)
    vocab = {word: i for i, word in enumerate(embs["vocab"])}
    return word_emb_arr, vocab


def split_line(line):
    return re.findall(r"[\w']+|[.,!?;]", line)


def tokenize_text(text, vocab, max_length=MAX_LENGTH):
    tokens = [vocab.get(w, 0) for w in split_line(text.lower())]
    if len(tokens) < max_length:
        tokens += [0] * (max_length - len(tokens))
    else:
        tokens = tokens[:max_length]
    return tokens


def preprocess_batch(batch, vocab):
    features = torch.tensor([tokenize_text(t, vocab) for t in batch["text"]], dtype=torch.long)
    labels = torch.tensor((np.array(batch["sentiment"]) == 4).astype(int), dtype=torch.long)
    return features, labels


class Net(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size + 1, embed_dim)
        self.conv1 = nn.Conv1d(embed_dim, 32, kernel_size=3)
        self.pool1 = nn.MaxPool1d(3)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3)
        self.pool2 = nn.MaxPool1d(3)
        self.conv3 = nn.Conv1d(64, 128, kernel_size=3)
        self.global_pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.embedding(x)          # (B, T, D)
        x = x.permute(0, 2, 1)         # (B, D, T) required for Conv1d
        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = F.relu(self.conv3(x))
        x = self.global_pool(x).squeeze(-1)
        return self.fc(x)


class FedPerNet(nn.Module):
    """Embedding + conv stack is the shared backbone; the final linear layer is the personalised head."""

    def __init__(self, vocab_size, embed_dim, num_classes):
        super().__init__()
        self.backbone = nn.ModuleDict({
            "embedding": nn.Embedding(vocab_size + 1, embed_dim),
            "conv1": nn.Conv1d(embed_dim, 32, kernel_size=3),
            "pool1": nn.MaxPool1d(3),
            "conv2": nn.Conv1d(32, 64, kernel_size=3),
            "pool2": nn.MaxPool1d(3),
            "conv3": nn.Conv1d(64, 128, kernel_size=3),
            "global_pool": nn.AdaptiveMaxPool1d(1),
        })
        self.head = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.backbone["embedding"](x)
        x = x.permute(0, 2, 1)
        x = F.relu(self.backbone["conv1"](x))
        x = self.backbone["pool1"](x)
        x = F.relu(self.backbone["conv2"](x))
        x = self.backbone["pool2"](x)
        x = F.relu(self.backbone["conv3"](x))
        x = self.backbone["global_pool"](x).squeeze(-1)
        return self.head(x)


class SentimentSpec(DatasetSpec):
    name = "sentiment"
    num_classes = 2

    def federated_dataset(self):
        return FederatedDataset(dataset="sentiment140",
                                partitioners={"train": IidPartitioner(num_partitions=self.num_partitions)})

    def vocab(self, cfg):
        return load_embeddings(cfg.embs_path)[1]

    def make_model(self, cfg, split=False):
        vocab_size = len(self.vocab(cfg))
        return (FedPerNet if split else Net)(vocab_size=vocab_size, embed_dim=EMBED_DIM, num_classes=self.num_classes)

    def make_loaders(self, partition, cfg, test_size, reseed_global_rng=False):
        # NOTE: the sentiment scripts always split with seed=42 (not cfg.seed).
        split = partition.train_test_split(test_size=test_size, seed=42)
        print(f"Partition with number of all samples: {len(partition)}, "
              f"train: {len(split['train'])}, test: {len(split['test'])}")
        g = torch.Generator()
        g.manual_seed(0)
        train = DataLoader(split["train"], batch_size=32, worker_init_fn=seed_worker_from_torch, generator=g)
        test = DataLoader(split["test"], batch_size=32, worker_init_fn=seed_worker_from_torch, generator=g)
        return train, test

    def batch_to_xy(self, batch, device, cfg):
        features, labels = preprocess_batch(batch, self.vocab(cfg))
        features = features.to(device)
        if cfg.float_16:
            features = features.half()
        return features, labels.to(device)
