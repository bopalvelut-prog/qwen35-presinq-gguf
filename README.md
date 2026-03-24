# Qwen3.5-0.8B GGUF

Q4_K_M quantized GGUF for [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B).

## Model Details

- **Base Model**: Qwen/Qwen3.5-0.8B
- **Quantization**: Q4_K_M (4-bit with K-means)
- **Format**: GGUF (for llama.cpp)
- **Size**: 504 MB

## Usage

### With llama.cpp

```bash
./llama-cli -m qwen3.5-0.8b.gguf -p "Hello, how are you?"
```

### With Ollama

```bash
echo "FROM ./qwen3.5-0.8b.gguf" > Modelfile
ollama create qwen3.5 -f Modelfile
ollama run qwen3.5
```

### With PocketPal

Import the GGUF file directly into PocketPal for mobile inference.

## Qwen3.5 Architecture

Qwen3.5 uses a **mixed architecture**:
- **Linear attention layers** (Gated DeltaNet) - 18 layers
- **Full attention layers** (standard transformers) - 6 layers

## Note

This is a standard Q4_K_M quantization. For PreSINQ-optimized quantization, see [Huawei CSL's SINQ](https://github.com/huawei-csl/SINQ).

## Source

Original quantization by [diodel](https://huggingface.co/diodel/Qwen3.5-0.8B-Q4_K_M-GGUF).
