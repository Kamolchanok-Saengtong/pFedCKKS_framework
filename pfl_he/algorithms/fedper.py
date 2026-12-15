"""FedPer: only the backbone is shared/aggregated; every client keeps its own head between rounds."""
import os
from collections import OrderedDict

import torch

from .base import PFLClient


def get_backbone_params(model):
    return [val.cpu().numpy() for name, val in model.state_dict().items() if name.startswith("backbone.")]


def set_backbone_params(model, parameters):
    backbone_keys = [k for k in model.state_dict().keys() if k.startswith("backbone.")]
    state = OrderedDict((k, torch.from_numpy(v)) for k, v in zip(backbone_keys, parameters))
    model.load_state_dict(state, strict=False)  # strict=False: head keys are absent


class FedPerClient(PFLClient):
    split_model = True
    backbone_only = True

    def _init_algorithm(self):
        self.backbone = self.model.backbone   # shared
        self.head = self.model.head           # personalised

    def _head_path(self):
        folder = str(self.cfg.run_folder / "client_states")
        os.makedirs(folder, exist_ok=True)
        return os.path.join(folder, f"client{self.cid}_head_weights.pt")

    def _begin_round(self, server_round):
        self._fit_head_path = self._head_path()
        if os.path.exists(self._fit_head_path):
            self.head.load_state_dict(torch.load(self._fit_head_path))
            print(f"[Client {self.cid}] 🔁 Loaded personalized head from {self._fit_head_path}")
        else:
            print(f"[Client {self.cid}] ⚠️ No head file found, starting fresh")

    def _end_round(self):
        torch.save(self.head.state_dict(), self._fit_head_path)
        print(f"[Client {self.cid}] 💾 Saved personalized head to {self._fit_head_path}")

    def _apply_received(self, params):
        set_backbone_params(self.model, params)

    def _make_optimizer(self):
        return torch.optim.SGD(list(self.backbone.parameters()) + list(self.head.parameters()),
                               lr=0.01, momentum=0.9, nesterov=True)

    def _updated_params(self, initial_params, server_round):
        return get_backbone_params(self.model)

    def _params_to_send_plain(self):
        return get_backbone_params(self.model)

    def _before_eval(self):
        # NOTE (kept from the original scripts): during evaluation the head is read from a *relative*
        # ``client_states/`` folder, whereas ``fit`` saves it under ``<run_folder>/client_states``.
        # So evaluation only sees a head if an older run left one in the current directory.
        folder = self.quirks.get("eval_head_dir", "client_states")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"client{self.cid}_head_weights.pt")
        if os.path.exists(path):
            self.head.load_state_dict(torch.load(path))
            print(f"[Client {self.cid}] 🔁 Loaded personalized head from {path} for evaluation")
        else:
            print(f"[Client {self.cid}] ⚠️ No head file found for evaluation")
