#!/bin/bash

# Arrays are space-separated in Bash
LLM_models_reprompt=(
    "google/gemma-3-4b"
    "google/gemma-3-12b"
    "gemma-3-27b-it"
    "qwen/qwen3-4b"
    "openai/gpt-oss-20b"
)


for LLM in "${LLM_models_reprompt[@]}"; do
    # Replace slashes with underscores for the log filename
    SAFE_NAME=${LLM//\//_}
    
    echo "Starting $LLM..."
    
    # Use the safe name for the log file
    CUDA_VISIBLE_DEVICES=0 nohup python reprompts_granular_LLMs.py "$LLM" > "reprompt_${SAFE_NAME}.log" 2>&1 &
done

echo "All processes started in the background."
