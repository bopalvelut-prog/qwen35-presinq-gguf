#!/bin/bash
# ============================================================================
# Quick PreSINQ Run Script for Qwen3.5-0.8B
# ============================================================================
# 
# This script runs PreSINQ assuming dependencies are already installed.
# Use setup_and_run_presinq.sh for first-time setup.
#
# Prerequisites:
# - SINQ repository cloned
# - llama.cpp built
# - PyTorch with CUDA installed
#
# Usage:
#   chmod +x quick_run_presinq.sh
#   ./quick_run_presinq.sh
#
# ============================================================================

set -e

echo "=========================================="
echo "Quick PreSINQ Run for Qwen3.5-0.8B"
echo "=========================================="

# Check if SINQ exists
if [ ! -d "SINQ" ]; then
    echo "ERROR: SINQ directory not found!"
    echo "Please run setup_and_run_presinq.sh first or clone manually:"
    echo "  git clone https://github.com/huawei-csl/SINQ.git"
    exit 1
fi

# Check if llama.cpp exists
if [ ! -d "llama.cpp" ]; then
    echo "ERROR: llama.cpp directory not found!"
    echo "Please run setup_and_run_presinq.sh first or clone manually:"
    echo "  git clone https://github.com/ggerganov/llama.cpp.git"
    exit 1
fi

# Check CUDA
if ! command -v nvidia-smi &> /dev/null; then
    echo "ERROR: No NVIDIA GPU detected!"
    echo "PreSINQ requires CUDA GPU."
    exit 1
fi

echo "GPU detected: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

# Create output directory
OUTPUT_DIR="./qwen3.5_08b_presinq_gguf"
mkdir -p "$OUTPUT_DIR"

# Run PreSINQ with optimized settings
echo ""
echo "Running PreSINQ with optimized settings..."
echo "  Model: Qwen/Qwen3.5-0.8B"
echo "  Quantization: Q4_K_M"
echo "  Output: $OUTPUT_DIR"
echo ""

python presinq_qwen3.5_08b.py \
    --model_name "Qwen/Qwen3.5-0.8B" \
    --output_dir "$OUTPUT_DIR" \
    --quant_type "Q4_K_M" \
    --group_size 64 \
    --n_iter 4 \
    --n_repeat 3 \
    --save_to_disk

echo ""
echo "=========================================="
echo "PreSINQ Completed!"
echo "=========================================="
echo ""
echo "Your PreSINQ GGUF model:"
echo "  $OUTPUT_DIR/Qwen3.5-0.8B-PreSINQ-Q4_K_M.gguf"
echo ""
echo "To chat with the model:"
echo "  ./llama.cpp/build/bin/llama-cli -m $OUTPUT_DIR/Qwen3.5-0.8B-PreSINQ-Q4_K_M.gguf"
echo ""