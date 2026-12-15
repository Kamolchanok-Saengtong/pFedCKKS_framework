import os
RESULTS_BASE = os.environ.get("PFL_RESULTS_BASE", "./results")
import torch
import numpy as np
from pathlib import Path

def flatten_model(file_path):
    """Load model state_dict from file and flatten all params into 1D numpy array"""
    state_dict = torch.load(file_path, map_location="cpu")
    flat_params = []
    for key, value in state_dict.items():
        flat_params.append(value.cpu().numpy().ravel())
    return np.concatenate(flat_params)

def compare_models(he_model_file, nonhe_model_file, rtol=1e-05, atol=1e-08):
    """Compare HE vs non-HE models"""
    he_flat = flatten_model(he_model_file)
    nonhe_flat = flatten_model(nonhe_model_file)

    # Compute average absolute difference
    avg_diff = np.mean(np.abs(he_flat - nonhe_flat))

    # Check np.allclose
    are_close = np.allclose(he_flat, nonhe_flat, rtol=rtol, atol=atol)

    return avg_diff, are_close

if __name__ == "__main__":
    server_round = 4
    coeff_mod_bit_sizes = "[40, 30, 40]"  
    client_id = 0

    # Paths
    nonhe_model = Path(f"{RESULTS_BASE}/fine_tuning/results_FMNIST/NO_HE_MODE_NO_FLOAT16/model_in_each_round/round-1/round-1/local_client2.pt")
    he_model = Path(f"{RESULTS_BASE}/fine_tuning/results_FMNIST/run_[40, 30, 40]/model_in_each_round/round4/round4/local_client2.pt")

    avg_diff, are_close = compare_models(he_model, nonhe_model)
    print(f"Round {server_round}, Client {client_id}")
    print(f"Average Difference: {avg_diff:.6e}")
    # print(f"Allclose: {are_close}")