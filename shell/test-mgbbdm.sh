#!/bin/bash
# Test script for Mask-Guided Brownian Bridge Diffusion Model
# Server: cipher, GPU: 0, Dataset: SVUH Change Detection

# Set result path to outputs directory
export RESULT_PATH="/mnt/recsys/prateek/BBDM/outputs"

# Activate virtual environment
source .venv/bbdm_env/bin/activate

echo "Starting MGBBDM test training..."
echo "GPU: 0"
echo "Dataset: /mnt/recsys/prateek/svuh_cd_dataset"
echo "Outputs: /mnt/recsys/prateek/BBDM/outputs"
echo "Config: configs/MGBBDM-test.yaml"

# Train from scratch (no resume)
python3 main.py \
    --config configs/MGBBDM-test.yaml \
    --train \
    --sample_at_start \
    --save_top \
    --gpu_ids 0 \
    --result_path /mnt/recsys/prateek/BBDM/outputs

echo "Training completed!"

# Optional: Test sampling (uncomment to run)
# echo "Starting test sampling..."
# python3 main.py \
#     --config configs/MGBBDM-test.yaml \
#     --sample_to_eval \
#     --gpu_ids 0 \
#     --result_path /mnt/recsys/prateek/BBDM/outputs \
#     --resume_model /mnt/recsys/prateek/BBDM/outputs/svuh_cd_test/MGBBDM_test/checkpoint/last_model.pth
