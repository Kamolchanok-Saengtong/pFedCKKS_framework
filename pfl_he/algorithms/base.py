"""Federated client shared by all algorithms.

The training round (``fit``) is written once; the algorithms only override the small
hooks that make them different (how parameters are received/sent, how the local model is
personalised, what is returned).
"""
from __future__ import annotations

import time
from typing import Dict

import flwr as fl
import numpy as np
import torch
from flwr.common import NDArrays, Scalar

from ..common import get_params, save_model_as_json, set_params, set_seed
from ..he import decrypt_params, encrypt_params
from ..training import test, train


def _layer_stats(params):
    return {f"layer_{i}": {"min": float(w.min()), "max": float(w.max()), "mean": float(w.mean())}
            for i, w in enumerate(params)}


class PFLClient(fl.client.NumPyClient):
    split_model = False        # True -> model has backbone/head (FedPer)
    backbone_only = False      # True -> only the backbone is exchanged with the server
    eval_reports_fit_time = False

    def __init__(self, trainloader, valloader, context, partition_id, cfg, spec, quirks=None, cid=None):
        quirks = quirks or {}
        if quirks.get("reseed_client_init"):
            set_seed(cfg.seed, quirks.get("cudnn_deterministic", True))
        super().__init__()
        self.cfg, self.spec, self.quirks = cfg, spec, quirks
        self.partition = partition_id
        self.cid = cid
        self.trainloader, self.valloader = trainloader, valloader
        self.context = context
        self.last_fit_total_time = 0
        if cfg.device.lower() == "cpu":
            self.device = torch.device("cpu")
        else:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = spec.make_model(cfg, split=self.split_model)
        if cfg.float_16:
            self.model = self.model.to(self.device).half()
        self._init_algorithm()

    # ---- hooks (override per algorithm) ---------------------------------------------
    def _init_algorithm(self): ...
    def _begin_round(self, server_round): ...
    def _end_round(self): ...
    def _before_eval(self): ...

    def _apply_received(self, params):
        """Load the (decrypted) global parameters into ``self.model``."""
        if self.cfg.he:
            for p, new in zip(self.model.parameters(), params):
                p.data = torch.from_numpy(new).to(self.device)
        else:
            set_params(self.model, params)

    def _make_optimizer(self):
        return torch.optim.SGD(self.model.parameters(), lr=0.01, momentum=0.9)

    def _train_and_personalize(self, config, optim):
        """Local training. Returns ``(loss, accuracy)`` of the personalised model."""
        train(self.model, self.trainloader, optim, self.device, self.spec, self.cfg)
        return test(self.model, self.valloader, self.device, self.spec, self.cfg)

    def _updated_params(self, initial_params, server_round):
        return get_params(self.model)

    def _params_to_send_plain(self):
        return get_params(self.model)

    # ---- federated round ----------------------------------------------------------------
    def fit(self, parameters, config):
        cfg, spec = self.cfg, self.spec
        print("==This is fit method==")
        start_total = time.time()
        server_round = config.get("server_round", -1)
        self._begin_round(server_round)

        if cfg.he:
            start_decrypt = time.time()
            enc_param_list = [bytes(nd) for nd in parameters]
            decrypted = decrypt_params(enc_param_list, self.context, self.model, cfg.float_16,
                                       backbone_only=self.backbone_only)
            end_decrypt = time.time()
            self._apply_received(decrypted)
        else:
            self._apply_received(parameters)

        initial_params = [p.detach().cpu().numpy() for p in self.model.parameters()]
        pretrain_stats = _layer_stats(initial_params)

        # accuracy of the global model before local training
        loss_global, acc_global = test(self.model, self.valloader, self.device, spec, cfg)
        start_train = time.time()
        optim = self._make_optimizer()
        loss_personalized, acc_personalized = self._train_and_personalize(config, optim)
        end_train = time.time()

        updated_params = self._updated_params(initial_params, server_round)
        weight_stats = _layer_stats(updated_params)

        round_folder = cfg.run_folder / "model_in_each_round" / f"round{server_round}"
        round_folder.mkdir(parents=True, exist_ok=True)
        for kind, stats in (("global", pretrain_stats), ("local", weight_stats)):
            save_model_as_json(
                file_path=round_folder / f"{kind} stat" / f"client{self.partition}.json",
                client_id=self.partition,
                history=None,
                extra_results={"model_type": kind, "round": server_round, "weight_stats": stats},
            )
        if server_round <= 10 or server_round % 10 == 0:
            torch.save(self.model.state_dict(), round_folder / f"global_client{self.partition}.pt")
            torch.save(self.model.state_dict(), round_folder / f"local_client{self.partition}.pt")

        metrics = {
            "loss on local model": loss_personalized,
            "accuracy on personalized model": acc_personalized,
            "loss on global model before traning": loss_global,
            "accuracy on global model": acc_global,
        }
        if cfg.he:
            start_encrypt = time.time()
            encrypted = encrypt_params(updated_params, self.context, cfg.poly)
            end_encrypt = time.time()
            sent_bytes = sum(len(chunk) for chunk in encrypted)
            end_total = time.time()
            print(f"Bandwidth with HE: {sent_bytes} | decrypt {end_decrypt - start_decrypt:.3f}s, "
                  f"train {end_train - start_train:.3f}s, encrypt {end_encrypt - start_encrypt:.3f}s, "
                  f"total {end_total - start_total:.3f}s")
            self.last_fit_total_time = end_total - start_total
            self._end_round()
            return encrypted, len(self.trainloader), {
                "fit_total_time": self.last_fit_total_time,
                "training time": end_train - start_train,
                "encryption time": end_encrypt - start_encrypt,
                "decryption time": end_decrypt - start_decrypt,
                "sent_bytes": sent_bytes,
                **metrics,
            }

        sent_bytes = sum(p.nbytes for p in updated_params)
        end_total = time.time()
        print(f"Bandwidth without HE: {sent_bytes} | train {end_train - start_train:.3f}s, "
              f"total {end_total - start_total:.3f}s")
        self.last_fit_total_time = end_total - start_total
        self._end_round()
        return self._params_to_send_plain(), len(self.trainloader), {
            "fit_total_time": self.last_fit_total_time,
            "training time": end_train - start_train,
            "sent_bytes": sent_bytes,
            **metrics,
        }

    def evaluate(self, parameters: NDArrays, config: Dict[str, Scalar]):
        cfg = self.cfg
        print("==This is evaluate method==")
        server_round = config.get("server_round", -1)
        start_eval = time.time()
        if cfg.he:
            flat_enc = [bytes(nd) for nd in parameters]
            decrypted = decrypt_params(flat_enc, self.context, self.model, cfg.float_16,
                                       backbone_only=self.backbone_only)
            self._apply_received(decrypted)
        else:
            self._apply_received(parameters)
        self._before_eval()
        loss, accuracy = test(self.model, self.valloader, self.device, self.spec, cfg)
        end_eval = time.time()
        print(f"Round {server_round}: total evaluate() time: {end_eval - start_eval:.3f} s")
        metrics = {"accuracy": float(accuracy), "eval_total_time": end_eval - start_eval}
        if self.eval_reports_fit_time:
            metrics["fit_total_time"] = self.last_fit_total_time
        return float(loss), len(self.valloader), metrics
