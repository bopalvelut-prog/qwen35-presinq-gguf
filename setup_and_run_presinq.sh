#!/bin/bash
# ============================================================================
# PreSINQ Setup and Run Script for Qwen3.5-0.8B
# ============================================================================
# 
# This script sets up the environment and runs PreSINQ quantization
# for Qwen3.5-0.8B to create an optimized GGUF model for chatting.
#
# Requirements:
# - NVIDIA GPU with CUDA support (8GB+ VRAM recommended)
# - Ubuntu/Debian Linux
# - Python 3.8+
#
# Usage:
#   chmod +x setup_and_run_presinq.sh
#   ./setup_and_run_presinq.sh
#
# ============================================================================

set -e  # Exit on error

echo "=========================================="
echo "PreSINQ Setup for Qwen3.5-0.8B"
echo "=========================================="

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[✓]${NC} $1"
}

print_error() {
    echo -e "${RED}[✗]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[!]${NC} $1"
}

# Check if CUDA is available
check_cuda() {
    if command -v nvidia-smi &> /dev/null; then
        print_status "NVIDIA GPU detected"
        nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    else
        print_error "No NVIDIA GPU detected!"
        echo "PreSINQ requires CUDA GPU. Please run on a machine with NVIDIA GPU."
        exit 1
    fi
}

# Create virtual environment
setup_venv() {
    print_status "Setting up Python virtual environment..."
    
    if [ ! -d "presinq_env" ]; then
        python3 -m venv presinq_env
    fi
    
    source presinq_env/bin/activate
    
    # Upgrade pip
    pip install --upgrade pip
    
    print_status "Virtual environment ready"
}

# Install dependencies
install_dependencies() {
    print_status "Installing dependencies..."
    
    # Install PyTorch with CUDA
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    
    # Install other dependencies
    pip install transformers tqdm numpy datasets huggingface_hub
    
    print_status "Dependencies installed"
}

# Clone repositories
clone_repos() {
    print_status "Cloning repositories..."
    
    # Clone SINQ if not exists
    if [ ! -d "SINQ" ]; then
        git clone https://github.com/huawei-csl/SINQ.git
        print_status "SINQ repository cloned"
    else
        print_warning "SINQ directory already exists, skipping clone"
    fi
    
    # Clone llama.cpp if not exists
    if [ ! -d "llama.cpp" ]; then
        git clone https://github.com/ggerganov/llama.cpp.git
        print_status "llama.cpp repository cloned"
    else
        print_warning "llama.cpp directory already exists, skipping clone"
    fi
}

# Build llama.cpp
build_llama_cpp() {
    print_status "Building llama.cpp..."
    
    cd llama.cpp
    
    # Create build directory
    mkdir -p build
    cd build
    
    # Configure and build
    cmake .. -DLLAMA_CUBLAS=ON
    make -j$(nproc)
    
    cd ../..
    
    print_status "llama.cpp built successfully"
}

# Download calibration data
download_calibration_data() {
    print_status "Downloading calibration data..."
    
    cd SINQ/presinq_models_generation
    
    # Download pile validation dataset
    python convert_hf_dataset_to_txt.py \
        --dataset mit-han-lab/pile-val-backup \
        --split validation \
        --max_rows 5000 \
        --out pile_5k.txt
    
    cd ../..
    
    print_status "Calibration data downloaded"
}

# Run PreSINQ
run_presinq() {
    print_status "Running PreSINQ quantization..."
    
    # Create output directory
    OUTPUT_DIR="./qwen3.5_08b_presinq_output"
    mkdir -p "$OUTPUT_DIR"
    
    # Run PreSINQ with optimized settings for Qwen3.5-0.8B
    python presinq_qwen3.5_08b.py \
        --model_name "Qwen/Qwen3.5-0.8B" \
        --output_dir "$OUTPUT_DIR" \
        --quant_type "Q4_K_M" \
        --group_size 64 \
        --n_iter 4 \
        --n_repeat 3 \
        --save_to_disk
    
    print_status "PreSINQ completed!"
    print_status "Output saved to: $OUTPUT_DIR"
}

# Test the model
test_model() {
    print_status "Testing the PreSINQ GGUF model..."
    
    GGUF_MODEL="./qwen3.5_08b_presinq_output/Qwen3.5-0.8B-PreSINQ-Q4_K_M.gguf"
    
    if [ -f "$GGUF_MODEL" ]; then
        echo ""
        echo "Running test inference..."
        ./llama.cpp/build/bin/llama-cli \
            -m "$GGUF_MODEL" \
            -p "Hello, how are you?" \
            -n 128 \
            --temp 0.7
        
        print_status "Test completed!"
    else
        print_error "GGUF model not found at $GGUF_MODEL"
    fi
}

# Main execution
main() {
    echo ""
    echo "Starting PreSINQ setup and execution..."
    echo ""
    
    # Check CUDA
    check_cuda
    
    # Setup environment
    setup_venv
    install_dependencies
    
    # Clone and build
    clone_repos
    build_llama_cpp
    
    # Download data
    download_calibration_data
    
    # Run PreSINQ
    run_presinq
    
    # Test model
    test_model
    
    echo ""
    echo "=========================================="
    echo "Setup and PreSINQ completed!"
    echo "=========================================="
    echo ""
    echo "Your PreSINQ GGUF model is ready at:"
    echo "  ./qwen3.5_08b_presinq_output/Qwen3.5-0.8B-PreSINQ-Q4_K_M.gguf"
    echo ""
    echo "To use the model:"
    echo "  ./llama.cpp/build/bin/llama-cli -m ./qwen3.5_08b_presinq_output/Qwen3.5-0.8B-PreSINQ-Q4_K_M.gguf"
    echo ""
    echo "To upload to Hugging Face:"
    echo "  pip install huggingface_hub"
    echo "  huggingface-cli login"
    echo "  huggingface-cli upload qwen3.5_08b_presinq ./qwen3.5_08b_presinq_output"
    echo ""
}

# Run main function
main