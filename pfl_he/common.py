"""Small helpers that every experiment used to re-define: seeding, JSON/pickle result writers, metrics."""
from __future__ import annotations

import json
import pickle
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from flwr.common import Metrics


def set_seed(seed: int, cudnn_deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if cudnn_deterministic:
        # makes the cudnn backend deterministic
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _make_serializable(obj):
    if hasattr(obj, "__dict__"):
        return obj.__dict__
    elif isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_make_serializable(i) for i in obj]
    return obj


def save_model_as_json(
    file_path: Union[str, Path],
    client_id: str,
    history: Optional[Dict] = None,
    extra_results: Optional[Dict] = None,
    default_filename: str = "results.json",
) -> None:
    """Merge this client's stats into a JSON file shared by all clients (key: ``client_<id>``)."""
    path = Path(file_path)
    if path.is_dir():
        path = path / default_filename
    path.parent.mkdir(parents=True, exist_ok=True)

    existing_data = {}
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
        except json.JSONDecodeError:
            print("⚠️ model_dump.json is broken. Starting fresh.")

    data = {}
    if history is not None:
        data["history"] = history
    if extra_results is not None:
        data.update(extra_results)

    existing_data[f"client_{client_id}"] = _make_serializable(data)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(existing_data, f, indent=2)
    print(f"✅ JSON updated with client {client_id} data at: {path}")


def save_results_as_pickle(
    history,
    file_path: Union[str, Path],
    extra_results: Optional[Dict] = None,
    default_filename: str = "results.pkl",
) -> None:
    """Write ``history`` as a pickle and a ``.json`` twin next to it."""
    path = Path(file_path)
    if path.is_dir():
        path = path / default_filename
    print(f"✅ Saving results to: {path}")
    path.parent.mkdir(exist_ok=True, parents=True)

    data = {"history": history}
    if extra_results is not None:
        data.update(extra_results)
    with open(path, "wb") as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)

    try:
        json_path = path.with_suffix(".json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(_make_serializable(data), f, indent=2)
        print(f"✅ JSON version saved to: {json_path}")
    except Exception as e:
        print(f"⚠️ Failed to save JSON: {e}")


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """Average client accuracies weighted by number of examples."""
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    examples = [num_examples for num_examples, _ in metrics]
    return {"accuracy": sum(accuracies) / sum(examples)}


# ---- plain (non-HE) parameter exchange --------------------------------------
def get_params(model):
    return [p.detach().cpu().numpy() for p in model.parameters()]


def set_params(model, parameters):
    """Set model weights from a list of numpy arrays (ordered like ``model.parameters()``)."""
    for param, new_val in zip(model.parameters(), parameters):
        param.data = torch.from_numpy(new_val).to(param.device)
