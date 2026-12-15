import os
RESULTS_BASE = os.environ.get("PFL_RESULTS_BASE", "./results")

import json
import torch
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

pd.set_option("display.precision", 8)

def average_l1_error(m1, m2):
    # If full models are passed, get their state_dicts
    if hasattr(m1, "state_dict"):
        m1 = m1.state_dict()
    if hasattr(m2, "state_dict"):
        m2 = m2.state_dict()
    
    # Ensure keys match
    assert m1.keys() == m2.keys(), "State dicts have different keys!"
    
    total_error = 0.0
    total_params = 0
    
    for k in m1.keys():
        t1, t2 = m1[k], m2[k]
        error = torch.sum(torch.abs(t1 - t2))   # L1 error for this tensor
        total_error += error.item()
        total_params += t1.numel()
    
    return total_error / total_params

def compute_accuracy_error(reference_path, path):

    out = []
    for client in range(0,num_clients):
        model_path = path + f"global_client{client}.pt"
        reference_model_path = reference_path + f"global_client{client}.pt"

        model = torch.load(model_path, weights_only=True)
        reference_model = torch.load(reference_model_path, weights_only=True)
        error = average_l1_error(reference_model, model)
        out.append(error)

    return out


def torch_allclose(m1, m2, rtol=1e-5, atol=1e-8):

    if m1.keys() != m2.keys():
        return False

    for k in m1.keys():
        t1, t2 = m1[k], m2[k]
        if not torch.allclose(t1, t2, rtol=rtol, atol=atol):
            print(f"Mismatch at {k}")
            return False
    return True

def check_allclose(reference_path, path):

    out = []

    client = 0
    reference_model_path = reference_path + f"local_client{client}.pt"
    for client in range(0,5):
        model_path = path + f"local_client{client}.pt"


        model = torch.load(model_path, weights_only=True)
        reference_model = torch.load(reference_model_path, weights_only=True)

        out.append(torch_allclose(reference_model, model))  

    return out



dataset = "FMNIST"
# dataset = "celebA"
# dataset = "sentiment"
# TODO: select the right algorithm
pfl_alg = "fine_tuning"
# pfl_alg = "ditto"
# pfl_alg = "fedper"

base_dir = f"{RESULTS_BASE}/{pfl_alg}/results_{dataset}_full_experiment/"
history_filename = "all_rounds_history.json"

baseline = base_dir + "NO_HE_MODE_NO_FLOAT16/"

round = 3
num_clients = 3
model_folder = f"model_in_each_round/round{round}/"

min_outer_prime = 20
max_outer_prime = 40
prime_incr = 4

min_inner_prime = 18
max_inner_prime = 38

all_outer_primes = list(range(min_outer_prime, max_outer_prime+1, prime_incr))
all_inner_primes = list(range(min_inner_prime, max_inner_prime+1, prime_incr))

#all_inner_primes = range(min_inner_prime, max(outer_primes), prime_incr)

bandwith_df = pd.DataFrame(index=all_outer_primes, columns=all_inner_primes)
avg_accuracy_df = pd.DataFrame(index=all_outer_primes, columns=all_inner_primes)
avg_loss_df = pd.DataFrame(index=all_outer_primes, columns=all_inner_primes)
avg_runtime_df = pd.DataFrame(index=all_outer_primes, columns=all_inner_primes)
avg_l1_model_error_df = pd.DataFrame(index=all_outer_primes, columns=all_inner_primes)

# Load non-HE baseline data
reference_path = base_dir + f'NO_HE_MODE_NO_FLOAT16/' + history_filename
with open(reference_path, 'r') as f:
    d = json.load(f)
    results_local = d['history'][(round-1)*2]
    results_global = d['history'][(round-1)*2 + 1]
    
    baseline_accuracy = results_local['avg_accuracy on personalized model']
    baseline_loss = results_local['loss value on personalized model']
    baseline_bandwidth = results_local['avg_bandwidth'] + results_local['global_model_bytes']
    baseline_runtime_training = results_local['fit_total_time']
    baseline_runtime_ckks = 0
    baseline_runtime = baseline_runtime_training + baseline_runtime_ckks

print(f"Baseline (Non-HE) values:")
print(f"  Bandwidth: {baseline_bandwidth/1e6:.2f} MB")
print(f"  Runtime: {baseline_runtime:.2f} s")
print(f"  Accuracy: {baseline_accuracy*100:.2f} %")
print()

for outer_prime in all_outer_primes:
    for inner_prime in all_inner_primes:
        
        if inner_prime >= outer_prime:
            continue
        
        # path = base_dir + f'run_[{outer_prime}, {inner_prime}, {outer_prime}]/'
        coeff_mod_bit_sizes = [outer_prime, inner_prime, outer_prime]
        run_name = f"run_{coeff_mod_bit_sizes}"
        path = base_dir + run_name + "/"

        history = path + history_filename

        try:
            with open(history, 'r') as f:
                d = json.load(f)
                print(history)
                #results = d['history'][round-1]
                results_local = d['history'][(round-1)*2]
                results_global = d['history'][(round-1)*2 + 1]
                
                #if results_global['round'] != 5 and results_local['round'] != 5:
                #    print("Skipping incomplete run", history)
                #    continue
                assert (results_local['round'] == round) and (results_global['round'] == round), "fail here "+ history

                avg_accuracy = results_local['avg_accuracy on personalized model']
                avg_loss = results_local['loss value on personalized model']
                #avg_loss = results_local['aggregated_loss']
                bandwidth = results_local['aggregated_global_model_bytes'] + results_local['avg_bandwidth from client']
                runtime_training = results_local['training time']
                runtime_ckks = results_local['encryption avg time'] + results_local['decryption avg time']

                bandwith_df.loc[outer_prime, inner_prime] = bandwidth/1e6
                avg_accuracy_df.loc[outer_prime, inner_prime] = avg_accuracy*100
                avg_loss_df.loc[outer_prime, inner_prime] = avg_loss
                avg_runtime_df.loc[outer_prime, inner_prime] = runtime_training + runtime_ckks


                #print(d['history'][-2:])
                #print(f" [{outer_prime}, {inner_prime}, {outer_prime}]: {bandwidth/1e6:.2f}MB, {avg_accuracy*100:.2f}%, {avg_loss:.4f}, {runtime_training:.2f}s, {runtime_ckks:.2f}s")

                # TODO: fix this later: path must be non-HE version
                #reference_path = f"{RESULTS_BASE}/fine_tuning/results_CelebA/" + f'run_[20, 18, 20]/' + f"model_in_each_round/round5/round5/" # model_folder
                #reference_path = base_dir + f'run_[40, 38, 40]/' + f"model_in_each_round/round3/" # model_folder
                reference_path_model = base_dir + f'NO_HE_MODE_NO_FLOAT16/' + f"model_in_each_round/round3/" # model_folder
                #reference_path = path + model_folder

                #all_close = check_allclose(reference_path, path + model_folder)
                #print("All close:", all_close)
                #exit(1)

                acc_error = compute_accuracy_error(reference_path_model, path + model_folder)
                #print("Acc error:",  sum(acc_error)/len(acc_error))
                avg_l1_model_error_df.loc[outer_prime, inner_prime] = sum(acc_error)/len(acc_error)
                #exit(1)

        except FileNotFoundError as f:
            print(f"File not found: {f}")
            continue

print("Bandwidth (MB):")
print(bandwith_df)
print()
print("Avg Runtime (s):")
print(avg_runtime_df)
print()

if False:
    print("Avg Test Accuracy (%):")
    print(avg_accuracy_df)
    print()
    print("Avg Loss:")
    print(avg_loss_df)
    print()

print("Avg l1 per-parameter error (s):")
print(avg_l1_model_error_df)
print()

# Calculate percentage change compared to non-HE baseline
# Formula: ((HE - non_HE) / non_HE) * 100
bandwidth_pct_change = ((bandwith_df.astype(float) * 1e6 - baseline_bandwidth) / baseline_bandwidth) * 100
runtime_pct_change = ((avg_runtime_df.astype(float) - baseline_runtime) / baseline_runtime) * 100
accuracy_pct_change = ((avg_accuracy_df.astype(float) - baseline_accuracy * 100) / (baseline_accuracy * 100)) * 100

# Define colors and markers for each outer prime
colors = sns.color_palette("husl", len(all_outer_primes))
markers = ['o', 's', '^', 'D', 'v', 'p']

# ===== FIGURE 1: Bandwidth Overhead =====
fig1, ax1 = plt.subplots(figsize=(8, 6))

for idx, outer_prime in enumerate(all_outer_primes):
    values = []
    inner_primes_available = []
    for inner_prime in all_inner_primes:
        if inner_prime < outer_prime and not pd.isna(bandwidth_pct_change.loc[outer_prime, inner_prime]):
            values.append(bandwidth_pct_change.loc[outer_prime, inner_prime])
            inner_primes_available.append(inner_prime)
    
    if values:
        ax1.plot(inner_primes_available, values, marker=markers[idx % len(markers)], 
                linestyle='--', linewidth=2, markersize=8, 
                label=f'Outer Prime = {outer_prime}', color=colors[idx])

ax1.set_xlabel('Inner Prime', fontsize=12)
ax1.set_ylabel('Overhead (%)', fontsize=12)
ax1.legend(loc='best', fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.set_xticks(all_inner_primes)

plt.tight_layout()
plt.savefig(f'{base_dir}bandwidth_overhead.pdf', format='pdf', dpi=300, bbox_inches='tight')
print(f"\nBandwidth graph saved to: {base_dir}bandwidth_overhead.svg")
plt.close()

# ===== FIGURE 2: Runtime Overhead =====
fig2, ax2 = plt.subplots(figsize=(8, 6))

for idx, outer_prime in enumerate(all_outer_primes):
    values = []
    inner_primes_available = []
    for inner_prime in all_inner_primes:
        if inner_prime < outer_prime and not pd.isna(runtime_pct_change.loc[outer_prime, inner_prime]):
            values.append(runtime_pct_change.loc[outer_prime, inner_prime])
            inner_primes_available.append(inner_prime)
    
    if values:
        ax2.plot(inner_primes_available, values, marker=markers[idx % len(markers)], 
                linestyle='--', linewidth=2, markersize=8, 
                label=f'Outer Prime = {outer_prime}', color=colors[idx])

ax2.set_xlabel('Inner Prime', fontsize=12)
ax2.set_ylabel('Overhead (%)', fontsize=12)
ax2.legend(loc='best', fontsize=10)
ax2.grid(True, alpha=0.3)
ax2.set_xticks(all_inner_primes)

plt.tight_layout()
plt.savefig(f'{base_dir}runtime_overhead.pdf', format='pdf', dpi=300, bbox_inches='tight')
print(f"Runtime graph saved to: {base_dir}runtime_overhead.svg")
plt.close()

# ===== FIGURE 3: L1 Model Error (Log Scale) =====
fig3, ax3 = plt.subplots(figsize=(8, 6))

for idx, outer_prime in enumerate(all_outer_primes):
    values = []
    inner_primes_available = []
    for inner_prime in all_inner_primes:
        if inner_prime < outer_prime and not pd.isna(avg_l1_model_error_df.loc[outer_prime, inner_prime]):
            values.append(avg_l1_model_error_df.loc[outer_prime, inner_prime])
            inner_primes_available.append(inner_prime)
    
    if values:
        ax3.plot(inner_primes_available, values, marker=markers[idx % len(markers)], 
                linestyle='--', linewidth=2, markersize=8, 
                label=f'Outer Prime = {outer_prime}', color=colors[idx])

ax3.set_xlabel('Inner Prime', fontsize=12)
ax3.set_ylabel('L1 Error (per parameter)', fontsize=12)
ax3.set_yscale('log')  # Log scale on y-axis
ax3.legend(loc='best', fontsize=10)
ax3.grid(True, alpha=0.3, which='both')  # Show grid for both major and minor ticks
ax3.set_xticks(all_inner_primes)

plt.tight_layout()
# plt.savefig(f'{base_dir}l1_model_error.pdf', format='pdf', dpi=300, bbox_inches='tight')
# print(f"L1 Model Error graph saved to: {base_dir}l1_model_error.svg")
plt.close()

print("\n=== Percentage Change Summary ===")
print("\nBandwidth Overhead (%):")
print(bandwidth_pct_change)
print("\nRuntime Overhead (%):")
print(runtime_pct_change)
print("\nL1 Model Error:")
print(avg_l1_model_error_df)
