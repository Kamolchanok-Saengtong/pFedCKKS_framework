import tenseal as ts
import numpy as np
import time
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict

# ─────────────────────────────────────────
# REAL MODEL DEFINITIONS
# ─────────────────────────────────────────

# Flat model — used by Fine-tuning and Ditto (sends full model)
class NetFlat(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super(NetFlat, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.pool  = nn.MaxPool2d(2, 2)
        self.flatten_dim = 32 * 5 * 5
        self.fc = nn.Linear(self.flatten_dim, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = self.pool(F.relu(self.conv4(x)))
        x = x.view(-1, self.flatten_dim)
        return self.fc(x)

# FedPer model — backbone/head split (sends backbone only)
class NetFedPer(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super(NetFedPer, self).__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(), nn.MaxPool2d(2, 2),
        )
        self.flatten_dim = 32 * 5 * 5
        self.head = nn.Linear(self.flatten_dim, num_classes)

    def forward(self, x):
        x = self.backbone(x)
        x = x.view(-1, self.flatten_dim)
        return self.head(x)

# ── Extract params as numpy arrays ───────────────────────────────────────────
def get_full_params(model):
    """All parameters — used by Fine-tuning and Ditto."""
    return [p.detach().cpu().numpy() for p in model.parameters()]

def get_backbone_params(model):
    """Backbone only — used by FedPer."""
    return [v.cpu().numpy() for k, v in model.state_dict().items()
            if k.startswith("backbone.")]

# ── Instantiate models and extract param arrays ───────────────────────────────
flat_model   = NetFlat(num_classes=2)
fedper_model = NetFedPer(num_classes=2)

full_params     = get_full_params(flat_model)
backbone_params = get_backbone_params(fedper_model)

full_array     = np.concatenate([p.flatten() for p in full_params]).astype(np.float32)
backbone_array = np.concatenate([p.flatten() for p in backbone_params]).astype(np.float32)

print(f"Fine-tuning / Ditto — total params: {len(full_array):,}")
print(f"FedPer backbone     — total params: {len(backbone_array):,}")

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
poly_modulus_degree = 8192
NUM_REPEATS = 10

all_outer_primes = list(range(20, 41, 4))
all_inner_primes = list(range(18, 39, 4))

# Now use real extracted arrays instead of hardcoded sizes
model_sizes = {
    "CelebA FedPer backbone":    backbone_array,
    "CelebA Fine-tuning (full)": full_array,
    "CelebA Ditto (full)":       full_array,   # identical to fine-tuning
}

OUTPUT_DIR = Path("./microbenchmark_results")
OUTPUT_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────
def get_context(outer, inner, poly):
    coeff_mod_bit_sizes = [outer, inner, outer]
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=poly,
        coeff_mod_bit_sizes=coeff_mod_bit_sizes
    )
    context.generate_galois_keys()
    context.global_scale = 2 ** inner
    return context

def encrypt_array(arr, context, poly):
    """Encrypt a flat numpy array in chunks, return list of serialized bytes."""
    chunk_size = poly // 2
    chunks = [arr[i:i+chunk_size] for i in range(0, len(arr), chunk_size)]
    encrypted = []
    for chunk in chunks:
        vec = ts.ckks_vector(context, chunk.tolist())
        encrypted.append(vec.serialize())
    return encrypted

def decrypt_array(encrypted_chunks, context):
    """Decrypt list of serialized chunks back to flat list."""
    result = []
    for serialized in encrypted_chunks:
        vec = ts.ckks_vector_from(context, serialized)
        result.extend(vec.decrypt())
    return result

def benchmark_config(outer, inner, poly, param_array, n_repeats):
    """Run encrypt+decrypt n_repeats times, return mean/std times."""
    try:
        context = get_context(outer, inner, poly)
    except Exception as e:
        print(f"  ⚠ Context creation failed for [{outer},{inner},{outer}]: {e}")
        return None

    enc_times, dec_times, total_times = [], [], []

    for _ in range(n_repeats):
        # --- Encrypt ---
        t0 = time.perf_counter()
        encrypted = encrypt_array(param_array, context, poly)
        enc_times.append(time.perf_counter() - t0)

        # --- Decrypt ---
        t0 = time.perf_counter()
        _ = decrypt_array(encrypted, context)
        dec_times.append(time.perf_counter() - t0)

        total_times.append(enc_times[-1] + dec_times[-1])

    num_chunks = len(encrypted)
    encrypted_size_bytes = sum(len(c) for c in encrypted)
    plain_size_bytes = param_array.nbytes

    return {
        "encrypt_mean": np.mean(enc_times),
        "encrypt_std":  np.std(enc_times),
        "decrypt_mean": np.mean(dec_times),
        "decrypt_std":  np.std(dec_times),
        "total_mean":   np.mean(total_times),
        "total_std":    np.std(total_times),
        "num_chunks":   num_chunks,
        "encrypted_MB": encrypted_size_bytes / 1e6,
        "plain_MB":     plain_size_bytes / 1e6,
        "overhead_x":   encrypted_size_bytes / plain_size_bytes,
    }

# ─────────────────────────────────────────
# RUN BENCHMARK FOR EACH MODEL SIZE
# ─────────────────────────────────────────
print("=" * 70)
print(f"CKKS MICROBENCHMARK  |  poly={poly_modulus_degree}  |  repeats={NUM_REPEATS}")
print("=" * 70)

all_results = {}  # model_name -> DataFrame

for model_name, param_array in model_sizes.items():
    print(f"\n{'='*70}")
    print(f"MODEL: {model_name}  ({len(param_array):,} params)")
    print(f"{'='*70}")

    enc_df   = pd.DataFrame(index=all_outer_primes, columns=all_inner_primes, dtype=float)
    dec_df   = pd.DataFrame(index=all_outer_primes, columns=all_inner_primes, dtype=float)
    total_df = pd.DataFrame(index=all_outer_primes, columns=all_inner_primes, dtype=float)

    for outer in all_outer_primes:
        for inner in all_inner_primes:
            if inner >= outer:
                continue

            print(f"  [{outer}, {inner}, {outer}] ... ", end="", flush=True)
            result = benchmark_config(outer, inner, poly_modulus_degree, param_array, NUM_REPEATS)

            if result is None:
                print("FAILED")
                continue

            enc_df.loc[outer, inner]   = result["encrypt_mean"]
            dec_df.loc[outer, inner]   = result["decrypt_mean"]
            total_df.loc[outer, inner] = result["total_mean"]

            print(f"enc={result['encrypt_mean']*1000:.1f}ms  "
                  f"dec={result['decrypt_mean']*1000:.1f}ms  "
                  f"total={result['total_mean']*1000:.1f}ms  "
                  f"chunks={result['num_chunks']}  "
                  f"overhead={result['overhead_x']:.1f}x")

    all_results[model_name] = {
        "encrypt": enc_df,
        "decrypt": dec_df,
        "total":   total_df,
    }

    # Print summary tables
    print(f"\n--- Encrypt Time (ms) ---")
    print((enc_df * 1000).round(2))
    print(f"\n--- Decrypt Time (ms) ---")
    print((dec_df * 1000).round(2))
    print(f"\n--- Total CKKS Time (ms) ---")
    print((total_df * 1000).round(2))

# ─────────────────────────────────────────
# PLOT 1: CKKS total time per model × prime config
# ─────────────────────────────────────────
colors  = sns.color_palette("husl", len(all_outer_primes))
markers = ['o', 's', '^', 'D', 'v', 'p']

for model_name, dfs in all_results.items():
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f'CKKS Microbenchmark — {model_name}', fontsize=13, fontweight='bold')

    for ax, (metric_key, ylabel) in zip(axes, [
        ("encrypt", "Encrypt Time (ms)"),
        ("decrypt", "Decrypt Time (ms)"),
        ("total",   "Total CKKS Time (ms)"),
    ]):
        df = dfs[metric_key] * 1000  # convert to ms

        for idx, outer in enumerate(all_outer_primes):
            xs, ys = [], []
            for inner in all_inner_primes:
                v = df.loc[outer, inner]
                if inner < outer and not pd.isna(v):
                    xs.append(inner)
                    ys.append(v)
            if ys:
                ax.plot(xs, ys,
                        marker=markers[idx % len(markers)],
                        linestyle='--', linewidth=2, markersize=7,
                        label=f'Outer={outer}',
                        color=colors[idx])

        ax.set_xlabel('Inner Prime', fontsize=12, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        ax.set_xticks(all_inner_primes)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(fontsize=9, ncol=2)

    plt.tight_layout()
    safe_name = model_name.replace(" ", "_").replace("/", "_")
    out = OUTPUT_DIR / f"microbenchmark_{safe_name}.pdf"
    plt.savefig(out, format='pdf', dpi=300, bbox_inches='tight')
    print(f"\n✅ Saved: {out}")
    plt.close()

# ─────────────────────────────────────────
# PLOT 2: Full grid — one subplot per outer prime
#         each subplot: inner prime on x-axis
#         all 3 models overlaid on each subplot
# ─────────────────────────────────────────
colors2  = sns.color_palette("tab10", len(all_results))
n_outer  = len(all_outer_primes)
ncols    = 3
nrows    = int(np.ceil(n_outer / ncols))   # 2 rows × 3 cols = 6 subplots

fig, axes = plt.subplots(nrows, ncols, figsize=(18, nrows * 5), sharey=False)
fig.suptitle('CKKS Total Time — CelebA (FedPer vs Fine-tuning vs Ditto)\nOne subplot per Outer Prime',
             fontsize=14, fontweight='bold')
axes_flat = axes.flat

for ax_idx, outer in enumerate(all_outer_primes):
    ax = axes_flat[ax_idx]

    for m_idx, (model_name, dfs) in enumerate(all_results.items()):
        df = dfs["total"] * 1000   # → ms
        xs, ys = [], []
        for inner in all_inner_primes:
            v = df.loc[outer, inner]
            if inner < outer and not pd.isna(v):
                xs.append(inner)
                ys.append(v)
        if ys:
            ax.plot(xs, ys,
                    marker=markers[m_idx % len(markers)],
                    linestyle='--', linewidth=2, markersize=8,
                    label=model_name,
                    color=colors2[m_idx])

    ax.set_title(f'Outer Prime = {outer}', fontsize=12, fontweight='bold')
    ax.set_xlabel('Inner Prime', fontsize=11)
    ax.set_ylabel('Total CKKS Time (ms)', fontsize=11)
    valid_inners = [ip for ip in all_inner_primes if ip < outer]
    ax.set_xticks(valid_inners)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(fontsize=9, framealpha=0.9)

# Hide any unused subplots
for ax_idx in range(len(all_outer_primes), nrows * ncols):
    axes_flat[ax_idx].set_visible(False)

plt.tight_layout()
out = OUTPUT_DIR / "microbenchmark_comparison_all_outer_primes.pdf"
plt.savefig(out, format='pdf', dpi=300, bbox_inches='tight')
print(f"✅ Saved: {out}")
plt.close()

# ─────────────────────────────────────────
# PLOT 3: Full grid — one subplot per inner prime
#         each subplot: outer prime on x-axis
# ─────────────────────────────────────────
n_inner = len(all_inner_primes)
nrows2  = int(np.ceil(n_inner / ncols))

fig, axes = plt.subplots(nrows2, ncols, figsize=(18, nrows2 * 5), sharey=False)
fig.suptitle('CKKS Total Time — CelebA (FedPer vs Fine-tuning vs Ditto)\nOne subplot per Inner Prime',
             fontsize=14, fontweight='bold')
axes_flat2 = axes.flat

for ax_idx, inner in enumerate(all_inner_primes):
    ax = axes_flat2[ax_idx]

    for m_idx, (model_name, dfs) in enumerate(all_results.items()):
        df = dfs["total"] * 1000
        xs, ys = [], []
        for outer in all_outer_primes:
            v = df.loc[outer, inner]
            if inner < outer and not pd.isna(v):
                xs.append(outer)
                ys.append(v)
        if ys:
            ax.plot(xs, ys,
                    marker=markers[m_idx % len(markers)],
                    linestyle='--', linewidth=2, markersize=8,
                    label=model_name,
                    color=colors2[m_idx])

    ax.set_title(f'Inner Prime = {inner}', fontsize=12, fontweight='bold')
    ax.set_xlabel('Outer Prime', fontsize=11)
    ax.set_ylabel('Total CKKS Time (ms)', fontsize=11)
    valid_outers = [op for op in all_outer_primes if op > inner]
    ax.set_xticks(valid_outers)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(fontsize=9, framealpha=0.9)

# Hide unused subplots
for ax_idx in range(len(all_inner_primes), nrows2 * ncols):
    axes_flat2[ax_idx].set_visible(False)

plt.tight_layout()
out = OUTPUT_DIR / "microbenchmark_comparison_all_inner_primes.pdf"
plt.savefig(out, format='pdf', dpi=300, bbox_inches='tight')
print(f"✅ Saved: {out}")
plt.close()

# ─────────────────────────────────────────
# PLOT 3: Number of chunks vs inner prime
# ─────────────────────────────────────────
print("\n" + "="*70)
print("CHUNK COUNT ANALYSIS")
print("="*70)
chunk_size = poly_modulus_degree // 2
for model_name, param_array in model_sizes.items():
    num_chunks = int(np.ceil(len(param_array) / chunk_size))
    print(f"  {model_name}: {len(param_array):>10,} params → {num_chunks:>5} chunks")

print(f"\n  (chunk_size = poly/2 = {chunk_size})")
print("\n✅ Microbenchmark complete!")
print(f"📁 Results saved to: {OUTPUT_DIR}")



# import tenseal as ts
# import numpy as np
# import time
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from pathlib import Path
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from collections import OrderedDict

# # ─────────────────────────────────────────
# # REAL MODEL DEFINITIONS
# # ─────────────────────────────────────────

# # Flat model — used by Fine-tuning and Ditto (sends full model)
# class NetFlat(nn.Module):
#     def __init__(self, num_classes: int) -> None:
#         super(NetFlat, self).__init__()
#         self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
#         self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
#         self.conv3 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
#         self.conv4 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
#         self.pool  = nn.MaxPool2d(2, 2)
#         self.flatten_dim = 32 * 5 * 5
#         self.fc = nn.Linear(self.flatten_dim, num_classes)

#     def forward(self, x):
#         x = self.pool(F.relu(self.conv1(x)))
#         x = self.pool(F.relu(self.conv2(x)))
#         x = self.pool(F.relu(self.conv3(x)))
#         x = self.pool(F.relu(self.conv4(x)))
#         x = x.view(-1, self.flatten_dim)
#         return self.fc(x)

# # FedPer model — backbone/head split (sends backbone only)
# class NetFedPer(nn.Module):
#     def __init__(self, num_classes: int) -> None:
#         super(NetFedPer, self).__init__()
#         self.backbone = nn.Sequential(
#             nn.Conv2d(3, 32, kernel_size=3, padding=1),
#             nn.ReLU(), nn.MaxPool2d(2, 2),
#             nn.Conv2d(32, 32, kernel_size=3, padding=1),
#             nn.ReLU(), nn.MaxPool2d(2, 2),
#             nn.Conv2d(32, 32, kernel_size=3, padding=1),
#             nn.ReLU(), nn.MaxPool2d(2, 2),
#             nn.Conv2d(32, 32, kernel_size=3, padding=1),
#             nn.ReLU(), nn.MaxPool2d(2, 2),
#         )
#         self.flatten_dim = 32 * 5 * 5
#         self.head = nn.Linear(self.flatten_dim, num_classes)

#     def forward(self, x):
#         x = self.backbone(x)
#         x = x.view(-1, self.flatten_dim)
#         return self.head(x)

# # ── Extract params as numpy arrays ───────────────────────────────────────────
# def get_full_params(model):
#     """All parameters — used by Fine-tuning and Ditto."""
#     return [p.detach().cpu().numpy() for p in model.parameters()]

# def get_backbone_params(model):
#     """Backbone only — used by FedPer."""
#     return [v.cpu().numpy() for k, v in model.state_dict().items()
#             if k.startswith("backbone.")]

# # ── Instantiate models and extract param arrays ───────────────────────────────
# flat_model   = NetFlat(num_classes=2)
# fedper_model = NetFedPer(num_classes=2)

# full_params     = get_full_params(flat_model)
# backbone_params = get_backbone_params(fedper_model)

# full_array     = np.concatenate([p.flatten() for p in full_params]).astype(np.float32)
# backbone_array = np.concatenate([p.flatten() for p in backbone_params]).astype(np.float32)

# print(f"Fine-tuning / Ditto — total params: {len(full_array):,}")
# print(f"FedPer backbone     — total params: {len(backbone_array):,}")

# # ─────────────────────────────────────────
# # CONFIG
# # ─────────────────────────────────────────
# poly_modulus_degree = 8192
# NUM_REPEATS = 10

# all_outer_primes = list(range(20, 41, 4))
# all_inner_primes = list(range(18, 39, 4))

# # Now use real extracted arrays instead of hardcoded sizes
# model_sizes = {
#     "CelebA FedPer backbone":    backbone_array,
#     "CelebA Fine-tuning (full)": full_array,
#     "CelebA Ditto (full)":       full_array,   # identical to fine-tuning
# }

# OUTPUT_DIR = Path("./microbenchmark_results")
# OUTPUT_DIR.mkdir(exist_ok=True)

# # ─────────────────────────────────────────
# # HELPERS
# # ─────────────────────────────────────────
# def get_context(outer, inner, poly):
#     coeff_mod_bit_sizes = [outer, inner, outer]
#     context = ts.context(
#         ts.SCHEME_TYPE.CKKS,
#         poly_modulus_degree=poly,
#         coeff_mod_bit_sizes=coeff_mod_bit_sizes
#     )
#     context.generate_galois_keys()
#     context.global_scale = 2 ** inner
#     return context

# def encrypt_array(arr, context, poly):
#     """Encrypt a flat numpy array in chunks, return list of serialized bytes."""
#     chunk_size = poly // 2
#     chunks = [arr[i:i+chunk_size] for i in range(0, len(arr), chunk_size)]
#     encrypted = []
#     for chunk in chunks:
#         vec = ts.ckks_vector(context, chunk.tolist())
#         encrypted.append(vec.serialize())
#     return encrypted

# def decrypt_array(encrypted_chunks, context):
#     """Decrypt list of serialized chunks back to flat list."""
#     result = []
#     for serialized in encrypted_chunks:
#         vec = ts.ckks_vector_from(context, serialized)
#         result.extend(vec.decrypt())
#     return result

# def benchmark_config(outer, inner, poly, param_array, n_repeats):
#     """Run encrypt+decrypt n_repeats times, return mean/std times."""
#     try:
#         context = get_context(outer, inner, poly)
#     except Exception as e:
#         print(f"  ⚠ Context creation failed for [{outer},{inner},{outer}]: {e}")
#         return None

#     enc_times, dec_times, total_times = [], [], []

#     for _ in range(n_repeats):
#         # --- Encrypt ---
#         t0 = time.perf_counter()
#         encrypted = encrypt_array(param_array, context, poly)
#         enc_times.append(time.perf_counter() - t0)

#         # --- Decrypt ---
#         t0 = time.perf_counter()
#         _ = decrypt_array(encrypted, context)
#         dec_times.append(time.perf_counter() - t0)

#         total_times.append(enc_times[-1] + dec_times[-1])

#     num_chunks = len(encrypted)
#     encrypted_size_bytes = sum(len(c) for c in encrypted)
#     plain_size_bytes = param_array.nbytes

#     return {
#         "encrypt_mean": np.mean(enc_times),
#         "encrypt_std":  np.std(enc_times),
#         "decrypt_mean": np.mean(dec_times),
#         "decrypt_std":  np.std(dec_times),
#         "total_mean":   np.mean(total_times),
#         "total_std":    np.std(total_times),
#         "num_chunks":   num_chunks,
#         "encrypted_MB": encrypted_size_bytes / 1e6,
#         "plain_MB":     plain_size_bytes / 1e6,
#         "overhead_x":   encrypted_size_bytes / plain_size_bytes,
#     }

# # ─────────────────────────────────────────
# # RUN BENCHMARK FOR EACH MODEL SIZE
# # ─────────────────────────────────────────
# print("=" * 70)
# print(f"CKKS MICROBENCHMARK  |  poly={poly_modulus_degree}  |  repeats={NUM_REPEATS}")
# print("=" * 70)

# all_results = {}  # model_name -> DataFrame

# for model_name, param_array in model_sizes.items():
#     print(f"\n{'='*70}")
#     print(f"MODEL: {model_name}  ({len(param_array):,} params)")
#     print(f"{'='*70}")

#     enc_df   = pd.DataFrame(index=all_outer_primes, columns=all_inner_primes, dtype=float)
#     dec_df   = pd.DataFrame(index=all_outer_primes, columns=all_inner_primes, dtype=float)
#     total_df = pd.DataFrame(index=all_outer_primes, columns=all_inner_primes, dtype=float)

#     for outer in all_outer_primes:
#         for inner in all_inner_primes:
#             if inner >= outer:
#                 continue

#             print(f"  [{outer}, {inner}, {outer}] ... ", end="", flush=True)
#             result = benchmark_config(outer, inner, poly_modulus_degree, param_array, NUM_REPEATS)

#             if result is None:
#                 print("FAILED")
#                 continue

#             enc_df.loc[outer, inner]   = result["encrypt_mean"]
#             dec_df.loc[outer, inner]   = result["decrypt_mean"]
#             total_df.loc[outer, inner] = result["total_mean"]

#             print(f"enc={result['encrypt_mean']*1000:.1f}ms  "
#                   f"dec={result['decrypt_mean']*1000:.1f}ms  "
#                   f"total={result['total_mean']*1000:.1f}ms  "
#                   f"chunks={result['num_chunks']}  "
#                   f"overhead={result['overhead_x']:.1f}x")

#     all_results[model_name] = {
#         "encrypt": enc_df,
#         "decrypt": dec_df,
#         "total":   total_df,
#     }

#     # Print summary tables
#     print(f"\n--- Encrypt Time (ms) ---")
#     print((enc_df * 1000).round(2))
#     print(f"\n--- Decrypt Time (ms) ---")
#     print((dec_df * 1000).round(2))
#     print(f"\n--- Total CKKS Time (ms) ---")
#     print((total_df * 1000).round(2))

# # ─────────────────────────────────────────
# # PLOT 1: CKKS total time per model × prime config
# # ─────────────────────────────────────────
# colors  = sns.color_palette("husl", len(all_outer_primes))
# markers = ['o', 's', '^', 'D', 'v', 'p']

# for model_name, dfs in all_results.items():
#     fig, axes = plt.subplots(1, 3, figsize=(18, 5))
#     fig.suptitle(f'CKKS Microbenchmark — {model_name}', fontsize=13, fontweight='bold')

#     for ax, (metric_key, ylabel) in zip(axes, [
#         ("encrypt", "Encrypt Time (ms)"),
#         ("decrypt", "Decrypt Time (ms)"),
#         ("total",   "Total CKKS Time (ms)"),
#     ]):
#         df = dfs[metric_key] * 1000  # convert to ms

#         for idx, outer in enumerate(all_outer_primes):
#             xs, ys = [], []
#             for inner in all_inner_primes:
#                 v = df.loc[outer, inner]
#                 if inner < outer and not pd.isna(v):
#                     xs.append(inner)
#                     ys.append(v)
#             if ys:
#                 ax.plot(xs, ys,
#                         marker=markers[idx % len(markers)],
#                         linestyle='--', linewidth=2, markersize=7,
#                         label=f'Outer={outer}',
#                         color=colors[idx])

#         ax.set_xlabel('Inner Prime', fontsize=12, fontweight='bold')
#         ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
#         ax.set_xticks(all_inner_primes)
#         ax.grid(True, alpha=0.3, linestyle='--')
#         ax.legend(fontsize=9, ncol=2)

#     plt.tight_layout()
#     safe_name = model_name.replace(" ", "_").replace("/", "_")
#     out = OUTPUT_DIR / f"microbenchmark_{safe_name}.pdf"
#     plt.savefig(out, format='pdf', dpi=300, bbox_inches='tight')
#     print(f"\n✅ Saved: {out}")
#     plt.close()

# # ─────────────────────────────────────────
# # PLOT 2: Single graph — x=inner prime, one line
# #         per (model × outer prime) combination
# # ─────────────────────────────────────────
# colors2       = sns.color_palette("tab10", len(all_results))
# outer_linestyles = ['-', '--', '-.', ':', (0,(3,1,1,1)), (0,(5,2))]
# model_markers    = ['o', 's', '^']

# fig, ax = plt.subplots(figsize=(14, 7))

# for m_idx, (model_name, dfs) in enumerate(all_results.items()):
#     df = dfs["total"] * 1000
#     for o_idx, outer in enumerate(all_outer_primes):
#         xs, ys = [], []
#         for inner in all_inner_primes:
#             v = df.loc[outer, inner]
#             if inner < outer and not pd.isna(v):
#                 xs.append(inner)
#                 ys.append(v)
#         if ys:
#             # only add label on first outer to avoid legend explosion
#             label = f'{model_name} | Outer={outer}'
#             ax.plot(xs, ys,
#                     marker=model_markers[m_idx],
#                     linestyle=outer_linestyles[o_idx % len(outer_linestyles)],
#                     linewidth=1.8, markersize=6,
#                     label=label,
#                     color=colors2[m_idx],
#                     alpha=0.5 + 0.1 * o_idx)  # darker = larger outer prime

# ax.set_xlabel('Inner Prime', fontsize=13, fontweight='bold')
# ax.set_ylabel('Total CKKS Time (ms)', fontsize=13, fontweight='bold')
# ax.set_title('CKKS Total Time — CelebA\n(All Outer Primes × All Models)',
#              fontsize=13, fontweight='bold')
# ax.set_xticks(all_inner_primes)
# ax.grid(True, alpha=0.3, linestyle='--')
# ax.legend(fontsize=8, framealpha=0.9, ncol=3,
#           loc='upper left', bbox_to_anchor=(0, 1))
# plt.tight_layout()
# out = OUTPUT_DIR / "microbenchmark_all_in_one_inner.pdf"
# plt.savefig(out, format='pdf', dpi=300, bbox_inches='tight')
# print(f"✅ Saved: {out}")
# plt.close()

# # ─────────────────────────────────────────
# # PLOT 3: Single graph — x=outer prime, one line
# #         per (model × inner prime) combination
# # ─────────────────────────────────────────
# inner_linestyles = ['-', '--', '-.', ':', (0,(3,1,1,1)), (0,(5,2))]

# fig, ax = plt.subplots(figsize=(14, 7))

# for m_idx, (model_name, dfs) in enumerate(all_results.items()):
#     df = dfs["total"] * 1000
#     for i_idx, inner in enumerate(all_inner_primes):
#         xs, ys = [], []
#         for outer in all_outer_primes:
#             v = df.loc[outer, inner]
#             if inner < outer and not pd.isna(v):
#                 xs.append(outer)
#                 ys.append(v)
#         if ys:
#             label = f'{model_name} | Inner={inner}'
#             ax.plot(xs, ys,
#                     marker=model_markers[m_idx],
#                     linestyle=inner_linestyles[i_idx % len(inner_linestyles)],
#                     linewidth=1.8, markersize=6,
#                     label=label,
#                     color=colors2[m_idx],
#                     alpha=0.5 + 0.08 * i_idx)

# ax.set_xlabel('Outer Prime', fontsize=13, fontweight='bold')
# ax.set_ylabel('Total CKKS Time (ms)', fontsize=13, fontweight='bold')
# ax.set_title('CKKS Total Time — CelebA\n(All Inner Primes × All Models)',
#              fontsize=13, fontweight='bold')
# ax.set_xticks(all_outer_primes)
# ax.grid(True, alpha=0.3, linestyle='--')
# ax.legend(fontsize=8, framealpha=0.9, ncol=3,
#           loc='upper left', bbox_to_anchor=(0, 1))
# plt.tight_layout()
# out = OUTPUT_DIR / "microbenchmark_all_in_one_outer.pdf"
# plt.savefig(out, format='pdf', dpi=300, bbox_inches='tight')
# print(f"✅ Saved: {out}")
# plt.close()

# # ─────────────────────────────────────────
# # PLOT 3: Number of chunks vs inner prime
# # ─────────────────────────────────────────
# print("\n" + "="*70)
# print("CHUNK COUNT ANALYSIS")
# print("="*70)
# chunk_size = poly_modulus_degree // 2
# for model_name, param_array in model_sizes.items():
#     num_chunks = int(np.ceil(len(param_array) / chunk_size))
#     print(f"  {model_name}: {len(param_array):>10,} params → {num_chunks:>5} chunks")

# print(f"\n  (chunk_size = poly/2 = {chunk_size})")
# print("\n✅ Microbenchmark complete!")
# print(f"📁 Results saved to: {OUTPUT_DIR}")