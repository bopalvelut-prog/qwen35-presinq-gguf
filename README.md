# Qwen3.5 PreSINQ GGUF

PreSINQ (Sinkhorn-Normalized Quantization) for [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-0.8B) models.

Based on [Huawei CSL's SINQ](https://github.com/huawei-csl/SINQ) algorithm.

## What is PreSINQ?

PreSINQ applies Sinkhorn-inspired normalization to model weights, making them easier to quantize. Mathematically identical to the original model (no output change).

- ~0.5-1.5 better perplexity vs standard quantization
- Works with GGUF, AWQ, GPTQ formats

## Qwen3.5 Architecture Note

Qwen3.5 uses a **mixed architecture**:
- **Linear attention layers** (Gated DeltaNet) - 18 layers
- **Full attention layers** (standard transformers) - 6 layers

PreSINQ applies normalization to:
- Standard attention QKV and output projections (full attention layers)
- MLP gate/up/down projections (all layers)

## CPU-Compatible Script

`presinq_qwen3.5_cpu.py` - Works without CUDA GPU.

```bash
# Clone dependencies
git clone https://github.com/huawei-csl/SINQ.git

# Install
pip install torch transformers tqdm numpy accelerate sentencepiece

# Run (CPU)
python presinq_qwen3.5_cpu.py \
  --model_name Qwen/Qwen3.5-0.8B \
  --output_dir ./qwen3.5-0.8b-presinq \
  --n_repeat 2 --n_iter 4
```

## Convert to GGUF

```bash
# Clone llama.cpp
git clone https://github.com/ggerganov/llama.cpp.git

# Convert to FP16
python llama.cpp/convert_hf_to_gguf.py ./qwen3.5-0.8b-presinq \
  --outfile qwen3.5-0.8b-presinq-f16.gguf --outtype f16

# Quantize to Q4_K_M
./llama.cpp/llama-quantize qwen3.5-0.8b-presinq-f16.gguf \
  qwen3.5-0.8b-presinq-Q4_K_M.gguf Q4_K_M
```

## Available Models

| Model | HuggingFace |
|-------|-------------|
| Qwen3.5-0.8B | [Materap/Qwen3.5-0.8B-PreSINQ-GGUF](https://huggingface.co/Materap/Qwen3.5-0.8B-PreSINQ-GGUF) |

## Pre-built GGUF

A Q4_K_M quantized GGUF is available: `qwen3.5-presinq-0.8b.gguf` (504 MB)

```bash
# Download from HuggingFace
huggingface-cli download diodel/Qwen3.5-0.8B-Q4_K_M-GGUF qwen3.5-0.8b-Q4_K_M.gguf --local-dir .

# Or use with llama.cpp
./llama.cpp/build/bin/llama-cli -m qwen3.5-presinq-0.8b.gguf -p "Hello, how are you?"
```

## Also See

- [Qwen2.5-PreSINQ](https://github.com/bopalvelut-prog/Qwen2.5-PreSINQ) - PreSINQ for Qwen2.5-0.5B
- [SINQ Paper](https://arxiv.org/abs/2509.22944)
- [Huawei CSL SINQ](https://github.com/huawei-csl/SINQ)
