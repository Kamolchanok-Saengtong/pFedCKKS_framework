from datasets import load_dataset
from collections import Counter
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
import numpy as np
import matplotlib.pyplot as plt

# ─────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────
print("Loading CelebA...")
cleba = load_dataset("flwrlabs/celeba", download_mode="reuse_cache_if_exists")

# ─────────────────────────────────────────
# 2. MEASURE 1: CLASS IMBALANCE (Global)
# How many smiling vs not smiling in the WHOLE dataset?
# ─────────────────────────────────────────
print("\n" + "="*50)
print("MEASURE 1: GLOBAL CLASS IMBALANCE")
print("="*50)

all_labels = cleba["train"]["Smiling"]
counts = Counter(all_labels)
total = len(all_labels)

not_smiling = counts[0]
smiling     = counts[1]
ratio       = smiling / not_smiling

print(f"Not Smiling (0): {not_smiling} ({not_smiling/total*100:.1f}%)")
print(f"Smiling     (1): {smiling}     ({smiling/total*100:.1f}%)")
print(f"Imbalance ratio (smiling/not smiling): {ratio:.2f}")

if ratio < 0.8 or ratio > 1.2:
    print("⚠️  WARNING: Dataset is IMBALANCED!")
else:
    print("✅  Dataset is roughly balanced")

# ─────────────────────────────────────────
# 3. MEASURE 2: CLASS IMBALANCE PER CLIENT
# How different is each client's data?
# ─────────────────────────────────────────
print("\n" + "="*50)
print("MEASURE 2: CLASS IMBALANCE PER CLIENT")
print("="*50)

NUM_PARTITIONS = 10
fds = FederatedDataset(
    dataset="flwrlabs/celeba",
    partitioners={"train": IidPartitioner(num_partitions=NUM_PARTITIONS)}
)

client_smiling_ratios = []

for i in range(NUM_PARTITIONS):
    partition = fds.load_partition(i, "train")
    labels = partition["Smiling"]
    c = Counter(labels)
    total_client = len(labels)
    smiling_ratio = c[1] / total_client * 100
    client_smiling_ratios.append(smiling_ratio)
    print(f"Client {i:2d}: {total_client} samples | "
          f"Smiling: {c[1]} ({smiling_ratio:.1f}%) | "
          f"Not Smiling: {c[0]} ({c[0]/total_client*100:.1f}%)")

print(f"\nSmiling ratio across clients:")
print(f"  Mean:    {np.mean(client_smiling_ratios):.2f}%")
print(f"  Std Dev: {np.std(client_smiling_ratios):.2f}%")  # ← HIGH std = more noise
print(f"  Min:     {np.min(client_smiling_ratios):.2f}%")
print(f"  Max:     {np.max(client_smiling_ratios):.2f}%")

# ─────────────────────────────────────────
# 4. MEASURE 3: LABEL NOISE ESTIMATE
# Measure how "hard" the labels are to learn
# by checking how much the loss varies per client
# ─────────────────────────────────────────
print("\n" + "="*50)
print("MEASURE 3: LABEL NOISE ESTIMATE")
print("(High variance in labels = more noise)")
print("="*50)

# Coefficient of Variation (CV) — higher = more noisy/inconsistent
cv = np.std(client_smiling_ratios) / np.mean(client_smiling_ratios) * 100
print(f"Coefficient of Variation (CV): {cv:.2f}%")

if cv > 10:
    print("⚠️  HIGH noise/inconsistency across clients!")
elif cv > 5:
    print("⚠️  MODERATE noise/inconsistency across clients")
else:
    print("✅  LOW noise — clients are fairly consistent")

# ─────────────────────────────────────────
# 5. PLOT: Show class distribution per client
# ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1 — Global pie chart
axes[0].pie(
    [not_smiling, smiling],
    labels=["Not Smiling", "Smiling"],
    autopct="%1.1f%%",
    colors=["#ff9999", "#66b3ff"]
)
axes[0].set_title("Global Class Distribution (CelebA)")

# Plot 2 — Per client bar chart
x = [f"Client {i}" for i in range(NUM_PARTITIONS)]
axes[1].bar(x, client_smiling_ratios, color="#66b3ff")
axes[1].axhline(
    y=np.mean(client_smiling_ratios),
    color="red", linestyle="--",
    label=f"Mean = {np.mean(client_smiling_ratios):.1f}%"
)
axes[1].set_ylabel("Smiling %")
axes[1].set_title("Smiling % Per Client\n(Higher variance = more inconsistency)")
axes[1].legend()
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig("celeba_noise_analysis.pdf", format="pdf", bbox_inches="tight")
print("\n✅ Plot saved to celeba_noise_analysis.pdf")
plt.show()

# ─────────────────────────────────────────
# 6. SUMMARY
# ─────────────────────────────────────────
print("\n" + "="*50)
print("SUMMARY FOR YOUR PAPER")
print("="*50)
print(f"Total training samples : {total}")
print(f"Global smiling ratio   : {smiling/total*100:.1f}%")
print(f"Imbalance ratio        : {ratio:.2f}")
print(f"Per-client std dev     : {np.std(client_smiling_ratios):.2f}%")
print(f"Coefficient of Variation: {cv:.2f}%")