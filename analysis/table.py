import os
RESULTS_BASE = os.environ.get("PFL_RESULTS_BASE", "./results")

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# class Net(nn.Module):
#     def __init__(self, num_classes: int) -> None:
#         super(Net, self).__init__()
#         self.conv1 = nn.Conv2d(1, 32, kernel_size=5, padding=2)  # same padding
#         self.pool = nn.MaxPool2d(2, 2)
#         self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)  # same padding

       
#         self.flatten_dim = 7 * 7 * 64
#         self.fc1 = nn.Linear(self.flatten_dim, 2048)
#         self.fc2 = nn.Linear(2048, num_classes)

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         x = self.pool(F.relu(self.conv1(x)))  # -> [batch, 32, 14, 14]
#         x = self.pool(F.relu(self.conv2(x)))  # -> [batch, 64, 7, 7]
#         x = x.view(-1, self.flatten_dim)
#         x = F.relu(self.fc1(x))
#         x = self.fc2(x)
#         return x
# import torch

# model = Net(num_classes=62)

# # Load your saved file

# # Extract the local weights (or global weights)
# # local_weights = saved["weight for local model"]

# # # Convert your dictionary of layers to an OrderedDict of tensors
# # from collections import OrderedDict
# # state_dict = OrderedDict()
# # for name, w in local_weights.items():
# #     state_dict[name] = torch.tensor(w)  # Convert list/array to tensor

# # # Now load into your model
# # model.load_state_dict(state_dict)


# import torch
# from collections import OrderedDict

# import torch
# from pathlib import Path
# import json

# dump_path = Path("results/fine_tuning/results_FMNIST/run_[20, 18, 20]/model_weights_round1.pt")

# # Load the dictionary
# saved = torch.load(dump_path)

# # Print the top-level keys
# print("Top-level keys:", saved.keys())

# # Optionally, inspect each key's content
# for key, value in saved.items():
#     print(f"\nKey: {key}")
#     if isinstance(value, dict):
#         print(f"Contains {len(value)} items. Sample:")
#         for i, (k, v) in enumerate(value.items()):
#             if i >= 3:
#                 break
#             # Compute shape manually
#             if isinstance(v, list):
#                 shape = (len(v),) if all(not isinstance(i, list) for i in v) else (len(v), len(v[0]))
#                 print(f"  {k}: shape {shape}")
#             else:
#                 print(f"  {k}: {type(v)}")
#     else:
#         print(value)
import json
from pathlib import Path
from tabulate import tabulate
import csv

# Path where all your runs are stored
runs_folder = Path(RESULTS_BASE) / Path("fine_tuning/results_FMNIST")

# Table header based on your metrics
headers = [
    "Run",
    "Round",
    "Training Time (s)",
    "Fit Total Time (s)",
    "Loss (Personalized)",
    "Encryption Avg Time",
    "Decryption Avg Time",
    "Aggregated Model Bytes",
    "Accuracy (Personalized)",
    "Avg Bandwidth (bytes)",
    "Loss Before Training",
    "Accuracy Global Before Training"
]

table_data = []

def normalize_rounds(raw):
    """Normalize JSON into a list of dicts."""
    # Case 1: Already list of dicts
    if isinstance(raw, list) and all(isinstance(x, dict) for x in raw):
        return raw
    # Case 2: Dict with "history" key
    if isinstance(raw, dict) and "history" in raw:
        return raw["history"]
    # Case 3: List of strings (each string is JSON)
    if isinstance(raw, list) and all(isinstance(x, str) for x in raw):
        try:
            return [json.loads(x) for x in raw]
        except Exception:
            return []
    # Unknown structure
    return []

# Loop through all run folders
for run_dir in sorted(runs_folder.iterdir()):
    if not run_dir.is_dir():
        continue
    json_file = run_dir / "all_rounds_history.json"
    if not json_file.exists():
        continue

    with open(json_file, "r", encoding="utf-8") as f:
        try:
            raw = json.load(f)
        except json.JSONDecodeError:
            continue

    rounds = normalize_rounds(raw)
    if not rounds:
        continue  # skip empty or unsupported

    for round_data in rounds:
        table_data.append([
            run_dir.name,
            round_data.get("round", "-"),
            round_data.get("training time", "-"),
            round_data.get("fit_total_time", "-"),
            round_data.get("loss value on personalized model", "-"),
            round_data.get("encryption avg time", "-"),
            round_data.get("decryption avg time", "-"),
            round_data.get("aggregated_global_model_bytes", "-"),
            round_data.get("avg_accuracy on personalized model", "-"),
            round_data.get("avg_bandwidth from client", "-"),
            round_data.get("loss value before local training", "-"),
            round_data.get("accuracy on global model before training", "-"),
        ])

# Print table in console
print(tabulate(table_data, headers=headers, tablefmt="grid"))

# Optional: save as CSV
csv_file = runs_folder / "all_runs_summary.csv"
with open(csv_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(headers)
    writer.writerows(table_data)

print(f"\n✅ Table saved as CSV: {csv_file}")