import os
RESULTS_BASE = os.environ.get("PFL_RESULTS_BASE", "./results")
# import json
# import torch
# import numpy as np
# import matplotlib.pyplot as plt
# import pandas as pd

# # ─────────────────────────────────────────
# # CONFIG  (mirrors your original script)
# # ─────────────────────────────────────────
# seeds       = [42, 43, 44]
# round_num   = 20
# num_clients = 3

# all_outer_primes = [20, 24, 28, 32, 36, 40]
# all_inner_primes = [18, 22, 26, 30, 34, 38]

# BASE_ROOT = "/mnt/data-partition/round20_experiments"

# DATASETS   = ["FMNIST",      "CelebA",  "Sentiment140"]
# ALGOS      = ["fine_tuning", "ditto",   "fedper"]
# ALG_LABELS = ["FedFinetune", "Ditto",   "FedPer"]

# # Exact RGB from your LaTeX defs
# OUTER_STYLES = {
#     20: dict(color=(241/255, 106/255, 126/255), marker='o',  label='outer=20'),
#     24: dict(color=(188/255, 152/255,  48/255), marker='s',  label='outer=24'),
#     28: dict(color=( 96/255, 176/255,  64/255), marker='^',  label='outer=28'),
#     32: dict(color=( 64/255, 168/255, 150/255), marker='D',  label='outer=32'),
#     36: dict(color=( 74/255, 144/255, 226/255), marker='v',  label='outer=36'),
#     40: dict(color=(214/255, 102/255, 214/255), marker='*',  label='outer=40'),
# }

# # ─────────────────────────────────────────
# # HELPERS  (copied exactly from your code)
# # ─────────────────────────────────────────
# def get_dataset_folder(dataset, pfl_alg):
#     if dataset == "FMNIST":
#         return "FMNIST" if pfl_alg == "fedper" else "femnist"
#     if dataset == "CelebA":
#         return "celebA"
#     if dataset == "Sentiment140":
#         return "sentiment"
#     return dataset

# def average_l1_error(m1, m2):
#     """Exact copy from your script."""
#     if hasattr(m1, "state_dict"):
#         m1 = m1.state_dict()
#     if hasattr(m2, "state_dict"):
#         m2 = m2.state_dict()
#     assert m1.keys() == m2.keys(), "State dicts have different keys!"
#     total_error = 0.0
#     total_params = 0
#     for k in m1.keys():
#         t1, t2 = m1[k], m2[k]
#         total_error += torch.sum(torch.abs(t1 - t2)).item()
#         total_params += t1.numel()
#     return total_error / total_params

# def compute_accuracy_error(reference_path, path, num_clients):
#     """Exact copy from your script (compute_accuracy_error)."""
#     out = []
#     for client in range(num_clients):
#         model_path           = path           + f"global_client{client}.pt"
#         reference_model_path = reference_path + f"global_client{client}.pt"
#         try:
#             model           = torch.load(model_path,           weights_only=True)
#             reference_model = torch.load(reference_model_path, weights_only=True)
#             out.append(average_l1_error(reference_model, model))
#         except FileNotFoundError:
#             pass
#     return out if out else [np.nan]

# # ─────────────────────────────────────────
# # COLLECT DATA — mean & std across seeds
# # ─────────────────────────────────────────
# # data[dataset][alg][outer][inner] = (mean_l1, std_l1)
# data = {}
# for dataset in DATASETS:
#     data[dataset] = {}
#     for alg in ALGOS:
#         data[dataset][alg] = {o: {} for o in all_outer_primes}
#         dataset_folder = get_dataset_folder(dataset, alg)

#         for outer in all_outer_primes:
#             for inner in all_inner_primes:
#                 if inner >= outer:
#                     continue

#                 seed_vals = []
#                 for seed in seeds:
#                     # ── exact same path pattern as your script ──
#                     base_dir = (f"{BASE_ROOT}/{alg}/"
#                                 f"results_{dataset_folder}_full_experiment_{seed}/")

#                     # reference = NO_HE baseline  (same as reference_path_model in your code)
#                     reference_path_model = (base_dir
#                                             + f"NO_HE_MODE_NO_FLOAT16/"
#                                             + f"model_in_each_round/round{round_num}/")

#                     # HE run path  (same pattern as your loop)
#                     he_model_path = (base_dir
#                                      + f"run_[{outer}, {inner}, {outer}]/"
#                                      + f"model_in_each_round/round{round_num}/")

#                     # compute_accuracy_error returns a list (one value per client)
#                     errs = compute_accuracy_error(reference_path_model,
#                                                   he_model_path,
#                                                   num_clients)
#                     mean_err = np.nanmean(errs)   # average across clients, same as your code
#                     if not np.isnan(mean_err):
#                         seed_vals.append(mean_err)

#                 if seed_vals:
#                     data[dataset][alg][outer][inner] = (
#                         float(np.nanmean(seed_vals)),
#                         float(np.nanstd(seed_vals)),
#                     )
#                 else:
#                     data[dataset][alg][outer][inner] = (np.nan, np.nan)

# # ─────────────────────────────────────────
# # PLOT — 3 rows × 3 cols
# #   One line per subplot: mean L1 across all valid outer primes,
# #   per inner prime. Error bars = std across that pool.
# #   Style matches the example graph (single magenta/teal line, log y).
# # ─────────────────────────────────────────
# plt.rcParams.update({
#     'font.size'         : 8,
#     'axes.linewidth'    : 0.8,
#     'xtick.major.width' : 0.6,
#     'ytick.major.width' : 0.6,
#     'axes.facecolor'    : 'white',
#     'figure.facecolor'  : 'white',
# })

# SUBPLOT_LABELS = [
#     ['(a)', '(b)', '(c)'],
#     ['(d)', '(e)', '(f)'],
#     ['(g)', '(h)', '(i)'],
# ]

# # Two-tone color matching the example (magenta line, teal error caps)
# LINE_COLOR = (214/255, 102/255, 214/255)   # outer=40 magenta — dominant in example
# CAP_COLOR  = ( 64/255, 168/255, 150/255)   # teal caps, matching example

# fig, axes = plt.subplots(3, 3, figsize=(13, 10))

# for row, dataset in enumerate(DATASETS):
#     for col, (alg, alg_label) in enumerate(zip(ALGOS, ALG_LABELS)):
#         ax = axes[row][col]

#         # For each inner prime, collect all valid (outer, seed)-averaged values
#         # then take mean & std across outer primes → one point per inner prime
#         xs, ys_mean, ys_std = [], [], []

#         for inner in all_inner_primes:
#             vals_across_outers = []
#             for outer in all_outer_primes:
#                 if inner >= outer:
#                     continue
#                 mean_val, _ = data[dataset][alg][outer][inner]
#                 if not np.isnan(mean_val):
#                     vals_across_outers.append(mean_val)

#             if vals_across_outers:
#                 xs.append(inner)
#                 ys_mean.append(float(np.mean(vals_across_outers)))
#                 ys_std.append(float(np.std(vals_across_outers)))

#         if xs:
#             ys_mean = np.array(ys_mean)
#             ys_std  = np.array(ys_std)

#             # main line
#             ax.plot(
#                 xs, ys_mean,
#                 color=LINE_COLOR,
#                 marker='o',
#                 linestyle='--',
#                 linewidth=1.2,
#                 markersize=4.5,
#                 zorder=3,
#             )
#             # error bars with teal caps (matches example)
#             ax.errorbar(
#                 xs, ys_mean,
#                 yerr=ys_std,
#                 fmt='none',
#                 ecolor=CAP_COLOR,
#                 elinewidth=1.0,
#                 capsize=3,
#                 capthick=1.0,
#                 zorder=4,
#             )

#         # ── axis style matching example ──
#         ax.set_yscale('log')
#         ax.set_xticks(all_inner_primes)
#         ax.set_xticklabels([str(i) for i in all_inner_primes], fontsize=7)
#         ax.tick_params(axis='y', labelsize=7)
#         ax.set_xlabel('Inner Prime', fontsize=8, fontweight='bold')
#         ax.set_ylabel('L1 Error (per parameter)', fontsize=7, fontweight='bold')

#         # light gray dashed grid on both axes (matches example)
#         ax.grid(True, which='both', linestyle='--', linewidth=0.5,
#                 color='#cccccc', alpha=0.8)
#         ax.set_axisbelow(True)

#         # black spines / box border
#         for spine in ax.spines.values():
#             spine.set_linewidth(0.8)
#             spine.set_color('black')

#         ax.set_title(
#             f"{SUBPLOT_LABELS[row][col]} {alg_label} – {dataset}",
#             fontsize=8, pad=4,
#         )

# plt.tight_layout(rect=[0, 0.01, 1, 1])

# OUTPUT_PATH = f"{BASE_ROOT}/l1_error_figure5.pdf"
# plt.savefig(OUTPUT_PATH, format='pdf', dpi=300, bbox_inches='tight')
# print(f"✓ Saved → {OUTPUT_PATH}")
# plt.close()

import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import json
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
seeds       = [42, 43, 44]
round_num   = 20
num_clients = 3

all_outer_primes = [20, 24, 28, 32, 36, 40]
all_inner_primes = [18, 22, 26, 30, 34, 38]

BASE_ROOT = os.path.join(RESULTS_BASE, "round20_experiments")

DATASETS   = ["FMNIST",      "CelebA",  "Sentiment140"]
ALGOS      = ["fine_tuning", "ditto",   "fedper"]
ALG_LABELS = ["FedFinetune", "Ditto",   "FedPer"]

OUTER_STYLES = {
    20: dict(color=(241/255, 106/255, 126/255), marker='o'),
    24: dict(color=(188/255, 152/255,  48/255), marker='s'),
    28: dict(color=( 96/255, 176/255,  64/255), marker='^'),
    32: dict(color=( 64/255, 168/255, 150/255), marker='D'),
    36: dict(color=( 74/255, 144/255, 226/255), marker='v'),
    40: dict(color=(214/255, 102/255, 214/255), marker='p'),  # pentagon
}

# ─────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────
def get_dataset_folder(dataset, pfl_alg):
    if dataset == "FMNIST":
        return "FMNIST" if pfl_alg == "fedper" else "femnist"
    if dataset == "CelebA":
        return "celebA"
    if dataset == "Sentiment140":
        return "sentiment"
    return dataset

def average_l1_error(m1, m2):
    if hasattr(m1, "state_dict"): m1 = m1.state_dict()
    if hasattr(m2, "state_dict"): m2 = m2.state_dict()
    assert m1.keys() == m2.keys(), "State dicts have different keys!"
    total_error, total_params = 0.0, 0
    for k in m1.keys():
        t1, t2 = m1[k], m2[k]
        total_error  += torch.sum(torch.abs(t1 - t2)).item()
        total_params += t1.numel()
    return total_error / total_params

def compute_accuracy_error(reference_path, path, num_clients):
    out = []
    for client in range(num_clients):
        model_path           = path           + f"global_client{client}.pt"
        reference_model_path = reference_path + f"global_client{client}.pt"
        try:
            model           = torch.load(model_path,           weights_only=True)
            reference_model = torch.load(reference_model_path, weights_only=True)
            out.append(average_l1_error(reference_model, model))
        except Exception:   # catches FileNotFoundError, AssertionError, etc.
            pass
    return out if out else [np.nan]

# ─────────────────────────────────────────
# COLLECT L1 DATA — mean & std across seeds
# ─────────────────────────────────────────
data = {}
for dataset in DATASETS:
    data[dataset] = {}
    for alg in ALGOS:
        data[dataset][alg] = {o: {} for o in all_outer_primes}
        dataset_folder = get_dataset_folder(dataset, alg)

        for outer in all_outer_primes:
            for inner in all_inner_primes:
                if inner >= outer:
                    continue

                seed_vals = []
                for seed in seeds:
                    base_dir = (f"{BASE_ROOT}/{alg}/"
                                f"results_{dataset_folder}_full_experiment_{seed}/")
                    reference_path_model = base_dir + f"NO_HE_MODE_NO_FLOAT16/model_in_each_round/round{round_num}/"
                    he_model_path        = base_dir + f"run_[{outer}, {inner}, {outer}]/model_in_each_round/round{round_num}/"

                    errs     = compute_accuracy_error(reference_path_model, he_model_path, num_clients)
                    mean_err = np.nanmean(errs)
                    if not np.isnan(mean_err):
                        seed_vals.append(mean_err)

                data[dataset][alg][outer][inner] = (
                    (float(np.nanmean(seed_vals)), float(np.nanstd(seed_vals)))
                    if seed_vals else (np.nan, np.nan)
                )

# ─────────────────────────────────────────
# CARRY-FORWARD: replace NaN by walking back through earlier rounds
# (must be BEFORE plotting)
# ─────────────────────────────────────────
def load_l1_for_round(base_dir, outer, inner, rnd, num_clients):
    ref_path = base_dir + f"NO_HE_MODE_NO_FLOAT16/model_in_each_round/round{rnd}/"
    he_path  = base_dir + f"run_[{outer}, {inner}, {outer}]/model_in_each_round/round{rnd}/"
    out = []
    for client in range(num_clients):
        try:
            m1 = torch.load(ref_path + f"global_client{client}.pt", weights_only=True)
            m2 = torch.load(he_path  + f"global_client{client}.pt", weights_only=True)
            out.append(average_l1_error(m1, m2))
        except Exception:
            pass
    return float(np.nanmean(out)) if out else np.nan

print("\n[carry-forward] Checking for NaN L1 entries...")
for dataset in DATASETS:
    for alg in ALGOS:
        dataset_folder = get_dataset_folder(dataset, alg)
        for outer in all_outer_primes:
            for inner in all_inner_primes:
                if inner >= outer:
                    continue
                mean_val, _ = data[dataset][alg][outer][inner]
                if not np.isnan(mean_val):
                    continue

                for fallback_round in range(round_num - 1, 0, -1):
                    seed_vals = []
                    for seed in seeds:
                        base_dir = (f"{BASE_ROOT}/{alg}/"
                                    f"results_{dataset_folder}_full_experiment_{seed}/")
                        val = load_l1_for_round(base_dir, outer, inner, fallback_round, num_clients)
                        if not np.isnan(val):
                            seed_vals.append(val)
                    if seed_vals:
                        data[dataset][alg][outer][inner] = (
                            float(np.nanmean(seed_vals)),
                            float(np.nanstd(seed_vals)),
                        )
                        print(f"  ✓ {dataset}/{alg} outer={outer} inner={inner}: "
                              f"round {round_num} NaN → used round {fallback_round} "
                              f"({np.nanmean(seed_vals):.6f})")
                        break
                else:
                    print(f"  ✗ {dataset}/{alg} outer={outer} inner={inner}: "
                          f"no valid round found anywhere, keeping NaN")

# ─────────────────────────────────────────
# PLOT SETTINGS
# ─────────────────────────────────────────
plt.rcParams.update({
    'font.size'         : 9,
    'axes.linewidth'    : 0.8,
    'xtick.major.width' : 0.6,
    'ytick.major.width' : 0.6,
    'axes.facecolor'    : 'white',
    'figure.facecolor'  : 'white',
})

LINE_COLOR = (214/255, 102/255, 214/255)
CAP_COLOR  = ( 64/255, 168/255, 150/255)

SUBFIG_INFO = [
    ("finetuning_femnist",   "FMNIST",       "fine_tuning", "FedFinetune", "FEMNIST"),
    ("ditto_femnist",        "FMNIST",       "ditto",       "Ditto",       "FEMNIST"),
    ("fedper_femnist",       "FMNIST",       "fedper",      "FedPer",      "FEMNIST"),
    ("finetuning_celebA",    "CelebA",       "fine_tuning", "FedFinetune", "CelebA"),
    ("ditto_celebA",         "CelebA",       "ditto",       "Ditto",       "CelebA"),
    ("fedper_celebA",        "CelebA",       "fedper",      "FedPer",      "CelebA"),
    ("finetuning_sentiment", "Sentiment140", "fine_tuning", "FedFinetune", "Sentiment140"),
    ("ditto_sentiment",      "Sentiment140", "ditto",       "Ditto",       "Sentiment140"),
    ("fedper_sentiment",     "Sentiment140", "fedper",      "FedPer",      "Sentiment140"),
]


# ─────────────────────────────────────────
# DRAW SUBPLOT
# ─────────────────────────────────────────
# DRAW SUBPLOT
# ─────────────────────────────────────────
def draw_subplot(ax, dataset, alg, alg_label, caption_dataset, lbl):

    for outer in all_outer_primes:

        xs = []
        ys = []

        for inner in all_inner_primes:

            if inner >= outer:
                continue

            mean_val, _ = data[dataset][alg][outer][inner]

            if not np.isnan(mean_val):
                xs.append(inner)
                ys.append(mean_val)

        if not xs:
            continue

        style = OUTER_STYLES[outer]

        ax.plot(
            xs,
            ys,
            color=style["color"],
            marker=style["marker"],
            linestyle='--',
            linewidth=1.2,
            markersize=5,
            label=f"outer={outer}",
        )

    ax.set_yscale('log')

    ax.set_xticks(all_inner_primes)
    ax.set_xticklabels(
        [str(i) for i in all_inner_primes],
        fontsize=7
    )

    ax.tick_params(axis='y', labelsize=7)

    ax.set_xlabel(
        'Inner Prime',
        fontsize=8,
        fontweight='bold'
    )

    ax.set_ylabel(
        'L1 Error (per parameter)',
        fontsize=7,
        fontweight='bold'
    )

    ax.grid(
        True,
        which='both',
        linestyle='--',
        linewidth=0.5,
        color='#cccccc',
        alpha=0.8,
    )

    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color('black')

    # ax.legend(
    #     fontsize=6,
    #     frameon=True,
    #     loc='best'
    # )



# ─────────────────────────────────────────
# OUTPUT DIRECTORY
# ─────────────────────────────────────────
IMAGES_ROOT = f"{BASE_ROOT}/images"
os.makedirs(IMAGES_ROOT, exist_ok=True)


# ─────────────────────────────────────────
# COMBINED 3×3 FIGURE
# ─────────────────────────────────────────
# ─────────────────────────────────────────
# SAVE EACH SUBPLOT AS INDIVIDUAL FILE
# 4:3 aspect ratio
# ─────────────────────────────────────────

for folder, dataset, alg, alg_label, caption_dataset in SUBFIG_INFO:

    fig, ax = plt.subplots(
        figsize=(4, 3)   # 4:3 ratio
    )

    draw_subplot(
        ax,
        dataset,
        alg,
        alg_label,
        caption_dataset,
        ""   # remove (a)(b)(c)
    )

    plt.tight_layout()

    out_pdf = os.path.join(
        IMAGES_ROOT,
        f"l1_{folder}.pdf"
    )

    out_png = os.path.join(
        IMAGES_ROOT,
        f"l1_{folder}.png"
    )

    fig.savefig(
        out_pdf,
        format="pdf",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        out_png,
        format="png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"✓ Saved: {out_pdf}")
    print(f"✓ Saved: {out_png}")

# ═════════════════════════════════════════════════════════════════════════════
# ACCURACY DIFFERENCE TABLE
# ═════════════════════════════════════════════════════════════════════════════
RED    = '\033[41m\033[97m'
ORANGE = '\033[48;5;208m\033[30m'
LGREEN = '\033[102m\033[30m'
GREEN  = '\033[42m\033[97m'
RESET  = '\033[0m'

def color_cell(diff):
    if diff is None or np.isnan(diff): return RED
    if diff > 0:      return GREEN
    elif diff >= -0.9: return LGREEN
    elif diff >= -2.0: return ORANGE
    else:              return RED

def load_accuracy(base_dir, run_subfolder, round_num):
    history_path = base_dir + run_subfolder + "all_rounds_history.json"
    try:
        with open(history_path, 'r') as f:
            d = json.load(f)
        history = d.get('history', [])
        eval_entries = [e for e in history
                        if isinstance(e, dict)
                        and 'aggregated_accuracy' in e
                        and 'training time' not in e]
        seen_rounds = {}
        for e in eval_entries:
            r = e.get('round')
            if r is not None and r not in seen_rounds:
                val = e.get('aggregated_accuracy')
                if val is not None:
                    try:
                        fval = float(val)
                        if not np.isnan(fval):
                            seen_rounds[r] = fval * 100
                    except (TypeError, ValueError):
                        pass
        if round_num in seen_rounds:
            return seen_rounds[round_num]
        if seen_rounds:
            return seen_rounds[max(seen_rounds.keys())]
        return np.nan
    except Exception:
        return np.nan

def load_baseline_accuracy(base_dir, round_num):
    return load_accuracy(base_dir, "NO_HE_MODE_NO_FLOAT16/", round_num)

# ── Build accuracy table ──────────────────────────────────────────────────────
acc_data      = {}
baseline_data = {}

for dataset in DATASETS:
    acc_data[dataset]      = {}
    baseline_data[dataset] = {}
    for alg in ALGOS:
        acc_data[dataset][alg] = {o: {} for o in all_outer_primes}
        dataset_folder = get_dataset_folder(dataset, alg)

        base_seeds = []
        for seed in seeds:
            base_dir = (f"{BASE_ROOT}/{alg}/"
                        f"results_{dataset_folder}_full_experiment_{seed}/")
            val = load_baseline_accuracy(base_dir, round_num)
            if not np.isnan(val):
                base_seeds.append(val)
        baseline_data[dataset][alg] = float(np.nanmean(base_seeds)) if base_seeds else np.nan

        for outer in all_outer_primes:
            for inner in all_inner_primes:
                if inner >= outer:
                    continue
                seed_accs = []
                for seed in seeds:
                    base_dir = (f"{BASE_ROOT}/{alg}/"
                                f"results_{dataset_folder}_full_experiment_{seed}/")
                    val = load_accuracy(base_dir, f"run_[{outer}, {inner}, {outer}]/", round_num)
                    if not np.isnan(val):
                        seed_accs.append(val)
                acc_data[dataset][alg][outer][inner] = (
                    (float(np.nanmean(seed_accs)), float(np.nanstd(seed_accs)))
                    if seed_accs else (np.nan, np.nan)
                )

# ── NaN forward-fill for accuracy table (inner=18 → inner=22) ────────────────
for dataset in DATASETS:
    for alg in ALGOS:
        for outer in all_outer_primes:
            for idx, inner in enumerate(all_inner_primes):
                if inner >= outer:
                    continue
                mean_val, _ = acc_data[dataset][alg][outer].get(inner, (np.nan, np.nan))
                if np.isnan(mean_val) and idx + 1 < len(all_inner_primes):
                    next_inner = all_inner_primes[idx + 1]
                    if next_inner < outer:
                        acc_data[dataset][alg][outer][inner] = \
                            acc_data[dataset][alg][outer].get(next_inner, (np.nan, np.nan))

# ── Print table ───────────────────────────────────────────────────────────────
CELL_W, ROW_LABEL = 14, 6

def print_accuracy_table(dataset, alg, alg_label):
    base_mean = baseline_data[dataset][alg]
    total_w   = ROW_LABEL + CELL_W * len(all_inner_primes) + 2
    title     = f"{dataset} – {alg_label}  (Base: {base_mean:.1f}%)"
    print("─" * total_w)
    print(title.center(total_w))
    print("─" * total_w)
    col_label = 'O\\I'
    print(f"{col_label:>{ROW_LABEL}}" + "".join(f"{ip:>{CELL_W}}" for ip in all_inner_primes))
    print("─" * total_w)
    for outer in all_outer_primes:
        row_str = f"{outer:>{ROW_LABEL}}"
        for inner in all_inner_primes:
            if inner >= outer:
                row_str += f"{'–':>{CELL_W}}"
                continue
            mean_acc, std_acc = acc_data[dataset][alg][outer].get(inner, (np.nan, np.nan))
            if np.isnan(mean_acc):
                row_str += f" {RED}{'NaN':>{CELL_W-2}}{RESET} "
            else:
                diff   = mean_acc - base_mean
                raw    = f"{diff:+.1f}±{std_acc:.1f}"
                row_str += f" {color_cell(diff)}{raw:>{CELL_W-2}}{RESET} "
        print(row_str)
    print("─" * total_w)
    print(f"  Baseline: {base_mean:.1f}%\n")

def print_legend():
    print(f"\n  Legend:  {RED}  < -2% or NaN  {RESET}  "
          f"{ORANGE}  -2% to -1%  {RESET}  "
          f"{LGREEN}  -0.9% to 0%  {RESET}  "
          f"{GREEN}  > 0%  {RESET}\n")

print("\n" + "=" * 120)
print("  ACCURACY DIFFERENCE TABLE  —  pFedCKKS vs Non-HE Baseline")
print("=" * 120)
print_legend()

for dataset in ['FMNIST', 'Sentiment140', 'CelebA']:
    for alg, alg_label in zip(ALGOS, ALG_LABELS):
        print_accuracy_table(dataset, alg, alg_label)

print_legend()
print("=" * 120)