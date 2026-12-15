"""Dataset-agnostic local training / evaluation loops."""
from __future__ import annotations

import torch


def train(net, trainloader, optimizer, device, spec, cfg):
    """One local epoch of cross-entropy training."""
    criterion = torch.nn.CrossEntropyLoss()
    net.to(device)
    if cfg.float_16:
        net.half()
    net.train()
    for batch in trainloader:
        x, y = spec.batch_to_xy(batch, device, cfg)
        optimizer.zero_grad()
        loss = criterion(net(x), y)
        loss.backward()
        optimizer.step()


def test(net, testloader, device, spec, cfg):
    """Returns ``(average_loss, accuracy)`` over the whole test loader."""
    criterion = torch.nn.CrossEntropyLoss()
    correct, total_loss = 0, 0.0
    net.to(device)
    if cfg.float_16:
        net.half()
    net.eval()
    with torch.no_grad():
        for batch in testloader:
            x, y = spec.batch_to_xy(batch, device, cfg)
            outputs = net(x)
            total_loss += criterion(outputs, y).item() * y.size(0)
            correct += (torch.max(outputs, 1)[1] == y).sum().item()
    n = len(testloader.dataset)
    return total_loss / n, correct / n
