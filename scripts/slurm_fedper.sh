#!/bin/bash -l
#SBATCH -p gpu-limited                  # 1-day limit, more mix nodes available now
#SBATCH -N 1                            # 1 node per job
#SBATCH --gpus-per-node=1              # 1 A100 GPU
#SBATCH --cpus-per-task=16             # 16 CPUs (enough for Ray + 3 clients)
#SBATCH --mem=64G                       # 64GB RAM
#SBATCH -t 1:00:00                      # 1 hour max — A100 finishes each run in ~10 min
#SBATCH -A lt200238-tsfm               # your account ID
#SBATCH -J pFedCKKS_outer40            # job name
#SBATCH --array=0-161                  # 162 jobs: 6 inner × 3 algos × 3 datasets × 3 seeds
#SBATCH -o /project/YOUR_PROJECT/pfl-he/experiment_results/logs/slurm_%A_%a.out
#SBATCH -e /project/YOUR_PROJECT/pfl-he/experiment_results/logs/slurm_%A_%a.err

# =============================================================================
# LANTA job array — outer=40 only, inner={18,22,26,30,34,38}
# 6 inner × 3 algos × 3 datasets × 3 seeds = 162 jobs
# Each job runs independently on its own GPU node
# =============================================================================

# ─── PATHS ───────────────────────────────────────────────────────────────────
BASE="/project/YOUR_PROJECT/pfl-he"
RESULTS_BASE="$BASE/experiment_results"
LOG_DIR="$RESULTS_BASE/logs"
mkdir -p "$LOG_DIR"

VENV="$BASE/myenv"
PYTHON="$VENV/bin/python3"

FT_DIR="$BASE/experiments/fine_tuning"
DITTO_DIR="$BASE/experiments/ditto"
FEDPER_DIR="$BASE/experiments/fedper"
EMBS_PATH="$BASE/embs.json"

# ─── ACTIVATE VENV ───────────────────────────────────────────────────────────
source "$VENV/bin/activate"

export HF_DATASETS_CACHE="/project/YOUR_PROJECT/pfl-he/hf_cache"
export HF_HOME="/project/YOUR_PROJECT/pfl-he/hf_cache"

# ─── JOB ARRAY INDEX → CONFIG ────────────────────────────────────────────────
# Layout: inner(6) × algo(3) × dataset(3) × seed(3) = 162
INNER_LIST=(18 22 26 30 34 38)
ALGO_LIST=("FedFinetune" "Ditto" "FedPer")
DATASET_LIST=("Sentiment140" "FMNIST" "CelebA")
SEED_LIST=(42 43 44)

IDX=$SLURM_ARRAY_TASK_ID

INNER_IDX=$(( IDX / 27 ))
REM=$(( IDX % 27 ))
ALGO_IDX=$(( REM / 9 ))
REM=$(( REM % 9 ))
DATASET_IDX=$(( REM / 3 ))
SEED_IDX=$(( REM % 3 ))

OUTER=40
INNER=${INNER_LIST[$INNER_IDX]}
ALGO=${ALGO_LIST[$ALGO_IDX]}
DATASET=${DATASET_LIST[$DATASET_IDX]}
SEED=${SEED_LIST[$SEED_IDX]}

# ─── ALGO → DIR + SCRIPT ─────────────────────────────────────────────────────
declare -A ALGO_DIR=(
    [FedFinetune]="$FT_DIR"
    [Ditto]="$DITTO_DIR"
    [FedPer]="$FEDPER_DIR"
)
declare -A DATASET_SCRIPT=(
    [Sentiment140]="sentiment.py"
    [FMNIST]="femnist.py"
    [CelebA]="celebA.py"
)
declare -A DATASET_PREFIX=(
    [Sentiment140_FedFinetune]="sentiment"
    [Sentiment140_Ditto]="sentiment"
    [Sentiment140_FedPer]="sentiment"
    [FMNIST_FedFinetune]="femnist"
    [FMNIST_Ditto]="femnist"
    [FMNIST_FedPer]="FMNIST"
    [CelebA_FedFinetune]="celebA"
    [CelebA_Ditto]="celebA"
    [CelebA_FedPer]="celebA"
)
declare -A ALGO_FOLDER=(
    [FedFinetune]="fine_tuning"
    [Ditto]="ditto"
    [FedPer]="fedper"
)

DIR="${ALGO_DIR[$ALGO]}"
SCRIPT="${DATASET_SCRIPT[$DATASET]}"
PREFIX="${DATASET_PREFIX[${DATASET}_${ALGO}]}"
FOLDER="${ALGO_FOLDER[$ALGO]}"

RUN_FOLDER="$RESULTS_BASE/$FOLDER/results_${PREFIX}_full_experiment_${SEED}/run_[${OUTER}, ${INNER}, ${OUTER}]"
JSON_PATH="$RUN_FOLDER/all_rounds_history.json"
TAG="${ALGO}_${DATASET}_seed${SEED}_[${OUTER},${INNER},${OUTER}]"

# ─── SKIP IF ALREADY DONE ────────────────────────────────────────────────────
is_complete() {
    [ -f "$1" ] || return 1
    $PYTHON -c "
import json, sys
try:
    d = json.load(open('$1'))
    h = d.get('history', d) if isinstance(d, dict) else d
    n = sum(1 for e in h if isinstance(e, dict) and 'aggregated_accuracy' in e)
    sys.exit(0 if n >= 20 else 1)
except: sys.exit(1)
" 2>/dev/null
}

if is_complete "$JSON_PATH"; then
    echo "SKIP (already complete): $TAG"
    exit 0
fi

# remove partial folder if exists
[ -d "$RUN_FOLDER" ] && rm -rf "$RUN_FOLDER"

echo "=============================="
echo "Job array: $SLURM_ARRAY_TASK_ID / $SLURM_ARRAY_JOB_ID"
echo "Config: $TAG"
echo "Node: $SLURMD_NODENAME"
echo "=============================="

# ─── RUN ─────────────────────────────────────────────────────────────────────
cd "$DIR"

# sentiment needs embs_path, others don't — pass it always (scripts ignore unknown args if not defined)
# only pass --embs_path for Sentiment140
EXTRA_ARGS=""
if [ "$DATASET" = "Sentiment140" ]; then
    EXTRA_ARGS="--embs_path $EMBS_PATH"
fi

$PYTHON "$SCRIPT" \
    --seed $SEED \
    --poly 8192 \
    --he true \
    --middle_prime $INNER \
    --outer $OUTER \
    --float_16 false \
    --device gpu \
    --results_base "$RESULTS_BASE" \
    --exp_name "round60_experiments" \
    --num_rounds 60 \
    $EXTRA_ARGS \
    2>&1

echo "=============================="
echo "DONE: $TAG"
echo "=============================="