"""FedFinetune: FedAvg on the whole model; each client's 'personalised' model is the locally fine-tuned global model."""
import numpy as np

from .base import PFLClient


class FineTuningClient(PFLClient):
    def _updated_params(self, initial_params, server_round):
        updated = super()._updated_params(initial_params, server_round)
        if any(np.isnan(p).any() or np.isinf(p).any() for p in updated):
            print(f"⚠️ NaN detected at round {server_round} client {self.partition} — falling back to pre-train params")
            updated = initial_params
        return updated
