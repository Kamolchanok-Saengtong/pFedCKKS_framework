import os
RESULTS_BASE = os.environ.get("PFL_RESULTS_BASE", "./results")
import os
import json
import pandas as pd
from pathlib import Path

# Base directory where all runs are saved
root_dir = Path(RESULTS_BASE) / Path("results_FMNIST")

# Loop through all run folders
for run_dir in root_dir.iterdir():
    if not run_dir.is_dir() or not run_dir.name.startswith("run_"):
        continue

    json_path = run_dir / "all_rounds_history.json"
    if not json_path.exists():
        print(f"❌ No history file in {run_dir}")
        continue

    # Load the history JSON
    with open(json_path, "r") as f:
        try:
            history = json.load(f)
        except Exception as e:
            print(f"⚠️ Could not parse {json_path}: {e}")
            continue

    if not isinstance(history, list) or not history:
        #print(history)
        print(f"⚠️ Empty or invalid history in {json_path}")
        #exit()
        #continue

    df = pd.DataFrame(history)

    selected_cols = [
        "round",
        "avg_bandwidth from client",
        "avg_accuracy on personalized model",
        "loss value on personalized model",
        "training time",
        "fit_total_time",
        "encryption avg time",
        "decryption avg time",
        "loss value before local training",
        "accuracy on global model before training",
    ]
    selected_cols = [col for col in selected_cols if col in df.columns]

    table = df[selected_cols]

    # Save CSV
    out_path = run_dir / "bandwidth_table.csv"
    table.to_csv(out_path, index=False)
    print(f"✅ Saved table at {out_path}")