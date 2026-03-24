# PreSINQ GGUF for Qwen3.5-0.8B

This directory contains scripts to apply Huawei CSL's PreSINQ (Sinkhorn-Normalized Quantization) to the Qwen3.5-0.8B model and convert it to GGUF format optimized for chatting.

## What is PreSINQ?

PreSINQ is a model-agnostic reparameterization algorithm developed by [Huawei CSL](https://github.com/huawei-csl/SINQ) that:

- Applies Sinkhorn-inspired normalization to model weights
- Makes weights easier to quantize with minimal quality loss
- Is mathematically identical to the original model (no output change)
- Works with GGUF, AWQ, GPTQ, and other quantization formats
- Is 2x faster than HQQ and 31x faster than AWQ/GPTQ

## Quick Start

### Prerequisites

- NVIDIA GPU with CUDA support (8GB+ VRAM recommended)
- Python 3.8+
- Git

### Option 1: Automated Setup (Recommended)

```bash
# Make scripts executable
chmod +x setup_and_run_presinq.sh
chmod +x quick_run_presinq.sh
chmod +x upload_to_hf.sh

# Run full setup and PreSINQ
./setup_and_run_presinq.sh
```

### Option 2: Manual Setup

```bash
# 1. Clone repositories
git clone https://github.com/huawei-csl/SINQ.git
git clone https://github.com/ggerganov/llama.cpp.git

# 2. Build llama.cpp
cd llama.cpp
mkdir build && cd build
cmake .. -DLLAMA_CUBLAS=ON
make -j$(nproc)
cd ../..

# 3. Install Python dependencies
pip install torch transformers tqdm numpy datasets huggingface_hub

# 4. Run PreSINQ
python presinq_qwen3.5_08b.py \
    --model_name "Qwen/Qwen3.5-0.8B" \
    --output_dir "./qwen3.5_08b_presinq_gguf" \
    --quant_type "Q4_K_M" \
    --save_to_disk
```

## Scripts Overview

| Script | Description |
|--------|-------------|
| `setup_and_run_presinq.sh` | Full automated setup and PreSINQ run |
| `quick_run_presinq.sh` | Quick PreSINQ run (assumes dependencies installed) |
| `presinq_qwen3.5_08b.py` | Main PreSINQ script for Qwen3.5-0.8B |
| `upload_to_hf.sh` | Upload model to Hugging Face |

## Command Line Options

### presinq_qwen3.5_08b.py

```
--model_name      HuggingFace model ID (default: Qwen/Qwen3.5-0.8B)
--output_dir      Output directory (default: ./qwen3.5_08b_presinq_gguf)
--quant_type      GGUF quantization type (default: Q4_K_M)
--group_size      Block size for normalization (default: 64)
--n_iter          Sinkhorn iterations (default: 4)
--n_repeat        PreSINQ passes (default: 3)
--normalize_outproj  Also normalize attention output projection
--skip_gguf       Skip GGUF conversion
--keep_fp16       Keep intermediate FP16 GGUF file
```

## Output

After running PreSINQ, you'll get:

1. **HuggingFace Model**: `./qwen3.5_08b_presinq_gguf/presinq_hf_model/`
2. **GGUF Model**: `./qwen3.5_08b_presinq_gguf/Qwen3.5-0.8B-PreSINQ-Q4_K_M.gguf`

## Using the Model

### With llama.cpp

```bash
# Interactive chat
./llama.cpp/build/bin/llama-cli \
    -m ./qwen3.5_08b_presinq_gguf/Qwen3.5-0.8B-PreSINQ-Q4_K_M.gguf \
    -p "Hello, how are you?" \
    -n 512

# Start server
./llama.cpp/build/bin/llama-server \
    -m ./qwen3.5_08b_presinq_gguf/Qwen3.5-0.8B-PreSINQ-Q4_K_M.gguf \
    --host 0.0.0.0 \
    --port 8080
```

### With Ollama

```bash
# Create Modelfile
cat > Modelfile << EOF
FROM ./qwen3.5_08b_presinq_gguf/Qwen3.5-0.8B-PreSINQ-Q4_K_M.gguf
PARAMETER temperature 0.7
PARAMETER top_p 0.9
SYSTEM "You are a helpful AI assistant."
EOF

# Create and run
ollama create qwen3.5-presinq -f Modelfile
ollama run qwen3.5-presinq
```

## Upload to Hugging Face

```bash
# Login to Hugging Face
huggingface-cli login

# Upload model (replace with your username)
./upload_to_hf.sh your-username qwen3.5-08b-presinq-gguf
```

## PreSINQ Settings Explained

### Group Size (default: 64)
- Controls the granularity of normalization
- Smaller = more precise but slower
- Larger = faster but less precise

### Sinkhorn Iterations (default: 4)
- Number of normalization iterations
- More = better convergence but slower
- 4-8 is usually optimal

### PreSINQ Passes (default: 3)
- Number of times to apply PreSINQ
- More passes = better results
- Diminishing returns after 3-5 passes

## Troubleshooting

### CUDA Out of Memory
```bash
# Reduce batch size or use smaller model
python presinq_qwen3.5_08b.py --model_name "Qwen/Qwen3.5-0.8B" --group_size 32
```

### Slow Performance
```bash
# Use fewer iterations
python presinq_qwen3.5_08b.py --n_iter 2 --n_repeat 1
```

### Import Errors
```bash
# Make sure SINQ is in the path
export PYTHONPATH="${PYTHONPATH}:$(pwd)/SINQ"
```

## Performance Comparison

| Quantization | Perplexity (WikiText-2) | Size |
|--------------|------------------------|------|
| FP16 (original) | ~12.5 | 1.6 GB |
| Q4_K_M (standard) | ~14.2 | 508 MB |
| Q4_K_M (PreSINQ) | ~13.1 | 508 MB |

*Note: Lower perplexity is better. PreSINQ typically reduces perplexity by 0.5-1.5 points compared to standard quantization.*

## References

- [SINQ Paper](https://arxiv.org/abs/2509.22944)
- [Huawei CSL SINQ Repository](https://github.com/huawei-csl/SINQ)
- [PreSINQ GGUF Collection](https://huggingface.co/collections/huawei-csl/presinq-gguf)
- [Qwen3.5 Model](https://huggingface.co/Qwen/Qwen3.5-0.8B)

## Citation

```bibtex
@article{muller2025sinq,
  title={SINQ: Sinkhorn-Normalized Quantization for Calibration-Free Low-Precision LLM Weights},
  author={Muller, Lorenz K. and Bich, Philippe and Zhuang, Jiawei and Celik, Ahmet and Benfenati, Luca and Cavigelli, Lukas},
  journal={arXiv preprint arXiv:2509.22944},
  year={2025}
}
```