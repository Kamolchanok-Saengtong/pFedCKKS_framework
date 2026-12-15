"""Ditto: the global model is trained as in FedAvg; each client additionally keeps a personal model
trained with a proximal term pulling it towards the global model."""
import copy

import torch

from ..training import test, train
from .base import PFLClient


def p_train(model_global, model_personal, trainloader, optimizer, mu, device, spec, cfg):
    """Loss = CE + (mu / 2) * ||theta_personal - theta_global||^2"""
    criterion = torch.nn.CrossEntropyLoss()
    model_personal.to(device)
    model_global.to(device)
    model_personal.train()
    for batch in trainloader:
        x, y = spec.batch_to_xy(batch, device, cfg)
        optimizer.zero_grad()
        ce_loss = criterion(model_personal(x), y)
        reg_loss = 0.0
        for p_per, p_glob in zip(model_personal.parameters(), model_global.parameters()):
            reg_loss += torch.norm(p_per - p_glob) ** 2.0
        (ce_loss + (mu / 2) * reg_loss).backward()
        optimizer.step()


class DittoClient(PFLClient):
    eval_reports_fit_time = True

    def _init_algorithm(self):
        self.personal_model = copy.deepcopy(self.model)
        if self.cfg.float_16:
            self.personal_model = self.personal_model.half()

    def _train_and_personalize(self, config, optim):
        mu = config.get("mu", 0.1)
        train(self.model, self.trainloader, optim, self.device, self.spec, self.cfg)
        optimizer_per = torch.optim.SGD(self.personal_model.parameters(), lr=0.01, momentum=0.9)
        p_train(self.model, self.personal_model, self.trainloader, optimizer_per, mu,
                self.device, self.spec, self.cfg)
        return test(self.personal_model, self.valloader, self.device, self.spec, self.cfg)
