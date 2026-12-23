#!/bin/bash

set -e
export NCCL_IB_DISABLE=1        # 完全禁用 IB/RoCE

# Resolve the category before choosing data files, including Fire-style overrides.
for ((i=1; i<=$#; i++)); do
    case "${!i}" in
        --category) next=$((i+1)); CATEGORY=${!next:?Missing category} ;;
        --category=*) CATEGORY=${!i#*=} ;;
    esac
done
for category in "${CATEGORY:-Industrial_and_Scientific}"; do
    train_files=(./data/Amazon/train/"${category}"*.csv)
    eval_files=(./data/Amazon/valid/"${category}"*11.csv)
    info_files=(./data/Amazon/info/"${category}"*.txt)
    if [[ ${#train_files[@]} -gt 1 || ${#eval_files[@]} -gt 1 || ${#info_files[@]} -gt 1 ]]; then
        echo "Multiple data files found for $category. Select one dataset version." >&2
        exit 1
    fi

    HF_ENDPOINT=https://hf-mirror.com accelerate launch \
                                    --config_file ./config/zero2_opt.yaml \
                                    --num_processes 8 --main_process_port 29503 \
                                    rl.py \
                        --model_path path_to_model \
                        --train_batch_size 64 \
                        --eval_batch_size 128 \
                        --num_train_epochs 2 \
                        --gradient_accumulation_steps 2 \
                        --train_file "${train_files[0]}" \
                        --eval_file "${eval_files[0]}" \
                        --info_file "${info_files[0]}" \
                        --category "${category}" \
                        --sample_train False \
                        --eval_step 0.0999 \
                        --reward_type ranking \
                        --num_generations 16 \
                        --mask_all_zero False \
                        --dynamic_sampling False \
                        --sync_ref_model True \
                        --beam_search True \
                        --test_during_training False \
                        --temperature 1.0 \
                        --learning_rate 1e-5 \
                        --add_gt False \
                        --beta 1e-3 \
                        --dapo False \
                        --output_dir output_dir \
                        --wandb_run_name wandb_name \
                        --sid_index_path "./data/Amazon/index/${category}.index.json" \
                        --item_meta_path "./data/Amazon/index/${category}.item.json" \
                        "$@"
done
