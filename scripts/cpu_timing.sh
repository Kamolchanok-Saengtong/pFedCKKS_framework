#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# ─────────────────────────────────────────
# SETTINGS — change these as needed
# ─────────────────────────────────────────
poly_value=8192
float16="false"
seed=42
middle=22
outer=24
device="cpu"

# ─────────────────────────────────────────
# LIST OF FILES TO RUN
# Just add or remove paths here!
# ─────────────────────────────────────────
algorithms=(
    "$ROOT/experiments/fine_tuning/celebA.py"
    "$ROOT/experiments/fine_tuning/sentiment.py"
    "$ROOT/experiments/fine_tuning/femnist.py"
    # "$ROOT/experiments/ditto/celebA.py"
    # "$ROOT/experiments/ditto/femnist.py"
    # "$ROOT/experiments/ditto/sentiment.py"
    # "$ROOT/experiments/fedper/celebA.py"
    # "$ROOT/experiments/fedper/femnist.py"
    # "$ROOT/experiments/fedper/sentiment.py"
)

# ─────────────────────────────────────────
# RUN ALL FILES
# ─────────────────────────────────────────
echo "======================================="
echo "CPU TIMING ESTIMATE"
echo "Seed=$seed | Config=[$outer,$middle,$outer]"
echo "Total algorithms: ${#algorithms[@]}"
echo "======================================="

for algo in "${algorithms[@]}"; do

    echo ""
    echo "======================================="
    echo "Running: $algo"
    echo "======================================="

    # NON-HE
    echo "--- NON-HE ---"
    { time python3.9 $algo \
        --seed $seed \
        --poly $poly_value \
        --he false \
        --float_16 $float16 \
        --device $device ; } 2>&1 | tee -a cpu_timing_log.txt

    echo "✅ NON-HE done: $algo"

    # HE
    echo "--- HE [outer=$outer middle=$middle] ---"
    { time python3.9 $algo \
        --seed $seed \
        --poly $poly_value \
        --he true \
        --middle_prime $middle \
        --outer $outer \
        --float_16 $float16 \
        --device $device ; } 2>&1 | tee -a cpu_timing_log.txt

    echo "✅ HE done: $algo"

done

echo ""
echo "======================================="
echo "ALL CPU TESTS FINISHED"
echo "Results saved to: cpu_timing_log.txt"
echo "======================================="