poly_value=8192
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/experiments/ditto" || exit 1
float16="false"

for seed in $(seq 10 12); do
# for seed in 42; do
    echo "=============================="
    echo "Running experiments with seed=$seed"
    echo "=============================="

    ############################
    # NON-HE
    ############################
    he="false"
    echo "Running NON-HE experiment (seed=$seed)"

    python3.9 femnist.py \
        --seed $seed \
        --poly $poly_value \
        --he $he \
        --float_16 $float16

    echo "Finished NON-HE experiment (seed=$seed)"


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

            python3.9 femnist.py \
                --seed $seed \
                --poly $poly_value \
                --he $he \
                --middle_prime $middle \
                --outer $outer \
                --float_16 $float16

            echo "Finished HE experiment seed=$seed middle=$middle outer=$outer"
        done
    done
done

poly_value=8192
float16="false"

for seed in $(seq 10 12); do
# for seed in 42; do
    echo "=============================="
    echo "Running experiments with seed=$seed"
    echo "=============================="

    ############################
    # NON-HE
    ############################
    he="false"
    echo "Running NON-HE experiment (seed=$seed)"

    python3.9 sentiment.py \
        --seed $seed \
        --poly $poly_value \
        --he $he \
        --float_16 $float16

    echo "Finished NON-HE experiment (seed=$seed)"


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

            python3.9 sentiment.py \
                --seed $seed \
                --poly $poly_value \
                --he $he \
                --middle_prime $middle \
                --outer $outer \
                --float_16 $float16

            echo "Finished HE experiment seed=$seed middle=$middle outer=$outer"
        done
    done
done




# poly_value=8192
# float16="false"

# for seed in $(seq 10 12); do
# # for seed in 42; do
#     echo "=============================="
#     echo "Running experiments with seed=$seed"
#     echo "=============================="

#     ############################
#     # NON-HE
#     ############################
#     he="false"
#     echo "Running NON-HE experiment (seed=$seed)"

#     python3.9 celebA.py \
#         --seed $seed \
#         --poly $poly_value \
#         --he $he \
#         --float_16 $float16

#     echo "Finished NON-HE experiment (seed=$seed)"


#     ############################
#     # HE
#     ############################
#     he="true"

#     for middle in $(seq 18 4 38); do
#         for outer in $(seq 20 4 40); do
#             if [ $middle -gt $outer ]; then
#                 echo "Skipping middle=$middle outer=$outer (middle > outer)"
#                 continue
#             fi

#             echo "Running HE experiment seed=$seed middle=$middle outer=$outer"

#             python3.9 celebA.py \
#                 --seed $seed \
#                 --poly $poly_value \
#                 --he $he \
#                 --middle_prime $middle \
#                 --outer $outer \
#                 --float_16 $float16

#             echo "Finished HE experiment seed=$seed middle=$middle outer=$outer"
#         done
#     done
# done

# poly_value=8192
# float16="false"

# for seed in $(seq 10 12); do
# # for seed in 42; do
#     echo "=============================="
#     echo "Running experiments with seed=$seed"
#     echo "=============================="

#     ############################
#     # NON-HE
#     ############################
#     he="false"
#     echo "Running NON-HE experiment (seed=$seed)"

#     python3.9 femnist.py \
#         --seed $seed \
#         --poly $poly_value \
#         --he $he \
#         --float_16 $float16

#     echo "Finished NON-HE experiment (seed=$seed)"


#     ############################
#     # HE
#     ############################
#     he="true"

#     for middle in $(seq 18 4 38); do
#         for outer in $(seq 20 4 40); do
#             if [ $middle -gt $outer ]; then
#                 echo "Skipping middle=$middle outer=$outer (middle > outer)"
#                 continue
#             fi

#             echo "Running HE experiment seed=$seed middle=$middle outer=$outer"

#             python3.9 femnist.py \
#                 --seed $seed \
#                 --poly $poly_value \
#                 --he $he \
#                 --middle_prime $middle \
#                 --outer $outer \
#                 --float_16 $float16

#             echo "Finished HE experiment seed=$seed middle=$middle outer=$outer"
#         done
#     done
# done


