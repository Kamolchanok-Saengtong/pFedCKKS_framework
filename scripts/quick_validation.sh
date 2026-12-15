#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Quick validation: 3 seeds × 3 HE configs × 1 No-HE baseline
# Should finish in ~5-10 minutes total

ALG="ditto"   # change to fine_tuning or fedper as needed
SCRIPT="$ROOT/experiments/ditto/celebA.py"  # change to your actual script name


for SEED in 10 11; do
    echo "=============================="
    echo "Running seed $SEED"
    echo "=============================="

    # No-HE baseline
    python3.9 $SCRIPT --he false --seed $SEED --quick true

    # 3 HE configs only (small, medium, large prime)
    python3.9 $SCRIPT --he true --outer 20 --middle_prime 18 --seed $SEED --quick true
    python3.9 $SCRIPT --he true --outer 28 --middle_prime 22 --seed $SEED --quick true
    python3.9 $SCRIPT --he true --outer 40 --middle_prime 38 --seed $SEED --quick true

done

echo "=============================="
echo "All done! Now run parse_results_quick.py"
echo "=============================="