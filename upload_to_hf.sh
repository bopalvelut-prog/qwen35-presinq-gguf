#!/bin/bash
# ============================================================================
# Upload PreSINQ GGUF Model to Hugging Face
# ============================================================================
#
# This script uploads your PreSINQ GGUF model to Hugging Face Hub.
#
# Prerequisites:
# - huggingface_hub installed: pip install huggingface_hub
# - Logged in: huggingface-cli login
# - PreSINQ model created
#
# Usage:
#   chmod +b upload_to_hf.sh
#   ./upload_to_hf.sh [your-username] [repo-name]
#
# Example:
#   ./upload_to_hf.sh bopalv qwen3.5-08b-presinq-gguf
#
# ============================================================================

set -e

# Default values
DEFAULT_USERNAME="bopalv"
DEFAULT_REPO="qwen3.5-08b-presinq-gguf"

# Parse arguments
USERNAME=${1:-$DEFAULT_USERNAME}
REPO_NAME=${2:-$DEFAULT_REPO}

echo "=========================================="
echo "Upload PreSINQ Model to Hugging Face"
echo "=========================================="
echo ""
echo "Username: $USERNAME"
echo "Repository: $REPO_NAME"
echo ""

# Check if huggingface-cli is installed
if ! command -v huggingface-cli &> /dev/null; then
    echo "Installing huggingface_hub..."
    pip install huggingface_hub
fi

# Check if logged in
if ! huggingface-cli whoami &> /dev/null; then
    echo "Please login to Hugging Face first:"
    echo "  huggingface-cli login"
    exit 1
fi

# Find GGUF model
GGUF_MODEL="./qwen3.5_08b_presinq_gguf/Qwen3.5-0.8B-PreSINQ-Q4_K_M.gguf"

if [ ! -f "$GGUF_MODEL" ]; then
    echo "ERROR: GGUF model not found at $GGUF_MODEL"
    echo ""
    echo "Please run PreSINQ first:"
    echo "  ./quick_run_presinq.sh"
    exit 1
fi

# Get file size
FILE_SIZE=$(du -h "$GGUF_MODEL" | cut -f1)
echo "Model file: $GGUF_MODEL"
echo "File size: $FILE_SIZE"
echo ""

# Create README for the model
README_CONTENT="# Qwen3.5-0.8B PreSINQ GGUF

This is a PreSINQ (Sinkhorn-Normalized Quantization) optimized version of [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B).

## About PreSINQ

PreSINQ is a model-agnostic reparameterization algorithm developed by [Huawei CSL](https://github.com/huawei-csl/SINQ) that applies Sinkhorn-inspired normalization to make model weights easier to quantize while preserving model quality.

## Model Details

- **Base Model**: Qwen/Qwen3.5-0.8B
- **Quantization**: Q4_K_M (4-bit with K-means)
- **Format**: GGUF (for llama.cpp)
- **PreSINQ Settings**:
  - Group size: 64
  - Sinkhorn iterations: 4
  - PreSINQ passes: 3

## Usage

### With llama.cpp

\`\`\`bash
# Download the model
huggingface-cli download $USERNAME/$REPO_NAME Qwen3.5-0.8B-PreSINQ-Q4_K_M.gguf --local-dir .

# Run inference
./llama.cpp/build/bin/llama-cli -m Qwen3.5-0.8B-PreSINQ-Q4_K_M.gguf -p \"Hello, how are you?\"
\`\`\`

### With Ollama

\`\`\`bash
# Create Modelfile
echo \"FROM ./Qwen3.5-0.8B-PreSINQ-Q4_K_M.gguf\" > Modelfile

# Create and run
ollama create qwen3.5-presinq -f Modelfile
ollama run qwen3.5-presinq
\`\`\`

## Performance

PreSINQ typically provides better quantization quality compared to standard quantization methods, with minimal additional computational overhead.

## Citation

If you use PreSINQ in your research, please cite:

\`\`\`bibtex
@article{muller2025sinq,
  title={SINQ: Sinkhorn-Normalized Quantization for Calibration-Free Low-Precision LLM Weights},
  author={Muller, Lorenz K. and Bich, Philippe and Zhuang, Jiawei and Celik, Ahmet and Benfenati, Luca and Cavigelli, Lukas},
  journal={arXiv preprint arXiv:2509.22944},
  year={2025}
}
\`\`\`
"

# Create temporary directory for upload
UPLOAD_DIR="./hf_upload_temp"
mkdir -p "$UPLOAD_DIR"

# Copy files
cp "$GGUF_MODEL" "$UPLOAD_DIR/"
echo "$README_CONTENT" > "$UPLOAD_DIR/README.md"

echo "Uploading to Hugging Face..."
echo ""

# Upload to Hugging Face
huggingface-cli upload "$USERNAME/$REPO_NAME" "$UPLOAD_DIR" .

# Clean up
rm -rf "$UPLOAD_DIR"

echo ""
echo "=========================================="
echo "Upload Complete!"
echo "=========================================="
echo ""
echo "Your model is now available at:"
echo "  https://huggingface.co/$USERNAME/$REPO_NAME"
echo ""
echo "To download and use:"
echo "  huggingface-cli download $USERNAME/$REPO_NAME Qwen3.5-0.8B-PreSINQ-Q4_K_M.gguf"
echo ""