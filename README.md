# Qwen3.5-0.8B PreSINQ GGUF

PreSINQ (Sinkhorn-Normalized Quantization) scripts for [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) - creates optimized GGUF models for chatting.

Based on [Huawei CSL's SINQ](https://github.com/huawei-csl/SINQ) algorithm.

## What is PreSINQ?

PreSINQ is a model-agnostic reparameterization that applies Sinkhorn-inspired normalization to model weights, making them easier to quantize with minimal quality loss. It's mathematically identical to the original model (no output change).

- ~0.5-1.5 better perplexity vs standard quantization
- Works with GGUF, AWQ, GPTQ formats
- 2x faster than HQQ, 31x faster than AWQ/GPTQ

## Quick Start

```bash
# Clone this repo
git clone https://github.com/bopalvelut-prog/qwen35-presinq-gguf.git
cd qwen35-presinq-gguf

# Clone dependencies
git clone https://github.com/huawei-csl/SINQ.git
git clone https://github.com/ggerganov/llama.cpp.git

# Build llama.cpp
cd llama.cpp && mkdir build && cd build
cmake .. -DLLAMA_CUBLAS=ON && make -j$(nproc)
cd ../..

# Install Python deps
pip install torch transformers tqdm numpy

# Run PreSINQ
chmod +x quick_run_presinq.sh
./quick_run_presinq.sh
```

## Requirements

- NVIDIA GPU with CUDA (8GB+ VRAM recommended)
- Python 3.8+
- ~10GB disk space

## Output

```
./qwen35_08b_presinq_gguf/Qwen3.5-0.8B-PreSINQ-Q4_K_M.gguf
```

## Usage

```bash
# Chat with llama.cpp
./llama.cpp/build/bin/llama-cli -m ./qwen35_08b_presinq_gguf/Qwen3.5-0.8B-PreSINQ-Q4_K_M.gguf

# Start server
./llama.cpp/build/bin/llama-server -m ./qwen35_08b_presinq_gguf/Qwen3.5-0.8B-PreSINQ-Q4_K_M.gguf --port 8080
```

## References

- [SINQ Paper](https://arxiv.org/abs/2509.22944)
- [Huawei CSL SINQ](https://github.com/huawei-csl/SINQ)
- [PreSINQ GGUF Collection](https://huggingface.co/collections/huawei-csl/presinq-gguf)
