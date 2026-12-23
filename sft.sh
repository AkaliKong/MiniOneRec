#!/usr/bin/env bash

set -e
export NCCL_IB_DISABLE=1        # 完全禁用 IB/RoCE
# Office_Products, Industrial_and_Scientific
# Resolve the category before choosing data files, including Fire-style overrides.
for ((i=1; i<=$#; i++)); do
    case "${!i}" in
        --category) next=$((i+1)); CATEGORY=${!next:?Missing category} ;;
        --category=*) CATEGORY=${!i#*=} ;;
    esac
done
for category in "${CATEGORY:-Industrial_and_Scientific}"; do
    train_files=(./data/Amazon/train/"${category}"*11.csv)
    eval_files=(./data/Amazon/valid/"${category}"*11.csv)
    if [[ ${#train_files[@]} -gt 1 || ${#eval_files[@]} -gt 1 ]]; then
        echo "Multiple data files found for $category. Select one dataset version." >&2
        exit 1
    fi

    torchrun --nproc_per_node 8 \
            sft.py \
            --base_model your_model_path \
            --batch_size 1024 \
            --micro_batch_size 16 \
            --train_file "${train_files[0]}" \
            --eval_file "${eval_files[0]}" \
            --output_dir output_dir/xxx \
            --wandb_project wandb_proj \
            --wandb_run_name wandb_name \
            --category "${category}" \
            --train_from_scratch False \
            --seed 42 \
            --sid_index_path "./data/Amazon/index/${category}.index.json" \
            --item_meta_path "./data/Amazon/index/${category}.item.json" \
            --freeze_LLM False \
            "$@"
done
