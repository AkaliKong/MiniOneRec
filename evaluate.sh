#!/usr/bin/env bash
set -euo pipefail

# Accept the documented command line and keep the existing editable default.
exp_name="xxx"
if [[ ${1:-} == --exp_name ]]; then
    exp_name=${2:?Missing model path}
    shift 2
fi
if (( $# )); then
    echo "Usage: bash evaluate.sh [--exp_name MODEL_PATH]" >&2
    exit 2
fi

# Industrial_and_Scientific or Office_Products
for category in "${CATEGORY:-Industrial_and_Scientific}"
do
    exp_name_clean=$(basename "$exp_name")
    echo "Processing category: $category with model: $exp_name_clean (STANDARD MODE)"

    tests=(./data/Amazon/test/"${category}"*11.csv)
    catalogs=(./data/Amazon/info/"${category}"*.txt)
    if [[ ${#tests[@]} -ne 1 || ! -f "${tests[0]}" || ${#catalogs[@]} -ne 1 || ! -f "${catalogs[0]}" ]]; then
        echo "Expected exactly one test file and one catalog for $category" >&2
        exit 1
    fi
    test_file=${tests[0]}
    info_file=${catalogs[0]}

    # Isolate each run so failed workers can never reuse another run's output.
    mkdir -p ./temp
    temp_dir=$(mktemp -d "./temp/${category}-${exp_name_clean}.XXXXXXXX")
    cuda_list="0,1,2,3,4,5,6,7"
    echo "Splitting test data into $temp_dir"
    python ./split.py --input_path "$test_file" --output_path "$temp_dir" --cuda_list "$cuda_list"

    pids=()
    for i in ${cuda_list//,/ }
    do
        echo "Starting evaluation on GPU $i for category ${category}"
        # transfer_to_npu remaps the torch.cuda API but not the visible-device env vars.
        CUDA_VISIBLE_DEVICES=$i ASCEND_RT_VISIBLE_DEVICES=$i python -u ./evaluate.py \
            --base_model "$exp_name" \
            --info_file "$info_file" \
            --category "${category}" \
            --test_data_path "$temp_dir/${i}.csv" \
            --result_json_data "$temp_dir/${i}.json" \
            --batch_size 8 \
            --num_beams 50 \
            --max_new_tokens 256 \
            --length_penalty 0.0 &
        pids+=("$!")
    done

    failed=0
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    if (( failed )); then
        echo "Evaluation worker failed. Skipping merge and scoring for $category." >&2
        exit 1
    fi

    output_dir="./results/${exp_name_clean}"
    mkdir -p "$output_dir"
    result_file="$output_dir/final_result_${category}.json"
    python ./merge.py --input_path "$temp_dir" --output_path "$result_file" \
        --cuda_list "$cuda_list" --verify_counts=True
    python ./calc.py --path "$result_file" --item_path "$info_file"
    echo "Results saved to: $result_file"
done
