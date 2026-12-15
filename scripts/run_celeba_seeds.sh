#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

poly_value=8192
float16="false"

seeds=(10 11 12 14 15)

# algorithm paths
algorithms=(
"$ROOT/experiments/fedper/femnist.py"  
"$ROOT/experiments/fedper/celebA.py"
"$ROOT/experiments/fine_tuning/celebA.py"
# "$ROOT/experiments/ditto/celebA.py"
)

for algo in "${algorithms[@]}"; do

    echo "======================================="
    echo "Running Algorithm: $algo"
    echo "======================================="

    for seed in "${seeds[@]}"; do

        echo "=============================="
        echo "Running experiments with seed=$seed"
        echo "=============================="

        ############################
        # NON-HE
        ############################
        he="false"

        echo "Running NON-HE experiment seed=$seed"

        echo "algo=$algo seed=$seed HE=false" >> runtime_log.txt

        { time python3.9 $algo \
            --seed $seed \
            --poly $poly_value \
            --he $he \
            --float_16 $float16 ; } 2>> runtime_log.txt

        echo "Finished NON-HE experiment seed=$seed"


        ############################
        # HE
        ############################
        he="true"

        for middle in $(seq 18 4 38); do
            for outer in $(seq 20 4 40); do

                if [ $middle -gt $outer ]; then
                    echo "Skipping middle=$middle outer=$outer (middle > outer)"
                    continue
                fi

                echo "Running HE experiment seed=$seed middle=$middle outer=$outer"

                echo "algo=$algo seed=$seed HE=true middle=$middle outer=$outer" >> runtime_log.txt

                { time python3.9 $algo \
                    --seed $seed \
                    --poly $poly_value \
                    --he $he \
                    --middle_prime $middle \
                    --outer $outer \
                    --float_16 $float16 ; } 2>> runtime_log.txt

                echo "Finished HE experiment seed=$seed middle=$middle outer=$outer"

            done
        done

    done
done

echo "======================================="
echo "ALL EXPERIMENTS FINISHED"
echo "======================================="