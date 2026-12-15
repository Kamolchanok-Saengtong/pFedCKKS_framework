import os
RESULTS_BASE = os.environ.get("PFL_RESULTS_BASE", "./results")
import json
import numpy as np

round_num = 5

configs = [
    ("fine_tuning", "FMNIST"),
    ("fine_tuning", "celebA"),
    ("fine_tuning", "sentiment"),
    ("ditto",       "FMNIST"),
    ("ditto",       "celebA"),
    ("ditto",       "sentiment"),
    ("fedper",      "FMNIST"),
    ("fedper",      "celebA"),
    ("fedper",      "sentiment"),
]

seeds = [10, 11, 12]

def find_round_results(history, round_num):
    results_local, results_global = None, None
    for item in history:
        if item.get('round') != round_num:
            continue
        if 'aggregated_accuracy' in item:
            results_global = item
        elif 'aggregated_global_model_bytes' in item or 'global_model_bytes' in item:
            results_local = item
    return results_local, results_global

print("=" * 130)
print(f"{'Model':<30} {'Training':>20} {'Encrypt':>20} {'Decrypt':>20} {'CKKS Total':>20} {'Total fit':>20}")
print("=" * 130)

for pfl_alg, dataset in configs:
    train_times, enc_times, dec_times, ckks_times, fit_times = [], [], [], [], []

    for seed in seeds:
        base_dir = f"{RESULTS_BASE}/{pfl_alg}/results_{dataset}_full_experiment_{seed}/"
        candidate_paths = [
            base_dir + f'run_[40, 38, 40]/all_rounds_history.json',
        ]

        loaded = False
        for history_path in candidate_paths:
            try:
                with open(history_path, 'r') as f:
                    d = json.load(f)
                results_local, results_global = find_round_results(d['history'], round_num)
                if results_local is None:
                    continue

                train_times.append(results_local['training time'])
                enc_times.append(results_local['encryption avg time'] * 1000)
                dec_times.append(results_local['decryption avg time'] * 1000)
                ckks_total = (results_local['encryption avg time'] + results_local['decryption avg time']) * 1000
                ckks_times.append(ckks_total)
                fit_times.append(results_local['fit_total_time'])
                loaded = True
                break
            except (FileNotFoundError, KeyError):
                continue

        if not loaded:
            train_times.append(np.nan)
            enc_times.append(np.nan)
            dec_times.append(np.nan)
            ckks_times.append(np.nan)
            fit_times.append(np.nan)

    def fmt(vals):
        mean = np.nanmean(vals) * 1000  # convert s to ms
        std  = np.nanstd(vals) * 1000
        return f"{mean:.1f}±{std:.1f}"

    def fmt_ms(vals):
        mean = np.nanmean(vals)
        std  = np.nanstd(vals)
        return f"{mean:.1f}±{std:.1f}"

    def fmt_fit(vals):
        mean = np.nanmean(vals) * 1000
        std  = np.nanstd(vals) * 1000
        return f"{mean:.1f}±{std:.1f}"

    row_label = f"{pfl_alg}/{dataset}"
    print(f"{row_label:<30} "
          f"{fmt(train_times):>20} "
          f"{fmt_ms(enc_times):>20} "
          f"{fmt_ms(dec_times):>20} "
          f"{fmt_ms(ckks_times):>20} "
          f"{fmt_fit(fit_times):>20}")

print("=" * 130)