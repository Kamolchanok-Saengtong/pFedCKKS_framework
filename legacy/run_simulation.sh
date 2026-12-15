#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Make sure script exits on error
set -e

# List of poly_modulus_degree values to test
DEGREES=(8192)
# List of use_he settings to test
HE_VALUES=(True)

# Loop through all combinations
for DEGREE in "${DEGREES[@]}"
do
  for USE_HE in "${HE_VALUES[@]}"
  do
    echo "▶️ Running: poly=$DEGREE | he=$USE_HE"
    python main.py --poly $DEGREE --he $USE_HE
    echo "✅ Finished: poly=$DEGREE | he=$USE_HE"
    echo "-----------------------------"
  done
done