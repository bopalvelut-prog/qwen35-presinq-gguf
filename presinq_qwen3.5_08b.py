#!/usr/bin/env python3
"""
PreSINQ GGUF Quantization for Qwen3.5-0.8B
============================================

This script applies Huawei CSL's PreSINQ (Sinkhorn-Normalized Quantization) 
to Qwen3.5-0.8B model and converts it to GGUF format for chatting.

Requirements:
- CUDA GPU with at least 8GB VRAM
- Python 3.8+
- PyTorch with CUDA support
- transformers, tqdm, numpy

Usage:
    python presinq_qwen3.5_08b.py --model_name Qwen/Qwen3.5-0.8B --save_to_disk

Author: Adapted from huawei-csl/SINQ repository
"""

import os
import sys
import argparse
import gc
import subprocess
import shutil

import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

# Add SINQ to path
SINQ_PATH = os.path.join(os.path.dirname(__file__), 'SINQ')
if os.path.exists(SINQ_PATH):
    sys.path.insert(0, SINQ_PATH)
    from sinq.sinkhorn import sinkhorn_log
    from sinq.awq import (
        get_calib_dataset,
        get_simple_calibration_data,
        collect_activations_blockwise,
        compute_awq_scale,
    )
else:
    print("ERROR: SINQ repository not found!")
    print("Please clone it first:")
    print("  git clone https://github.com/huawei-csl/SINQ.git")
    sys.exit(1)


# ============================================================================
# Helper Functions
# ============================================================================

def find_block(H, W, block):
    """Find a valid block size that divides W."""
    for i in range(W):
        if (W % (block + i) == 0):
            return block + i
        elif (W % (block - i) == 0):
            return block - i
    return block


def get_sink_scale(matrix_list, cat_dim=0, block=64, n_iter=4):
    """Compute Sinkhorn normalization scales."""
    W = torch.cat(matrix_list, dim=cat_dim).cuda()
    H, Wid = W.shape
    dtype = W.dtype
    W = W.float()

    if block <= 0:
        W_hat, mu1, mu2 = sinkhorn_log(W, n_iter)
    else:
        if Wid % block != 0:
            block = find_block(H, Wid, block)
        assert Wid % block == 0, 'block must divide W'
        n_w = Wid // block
        W = W.view(H, Wid // block, block)
        W_batched = W.permute(1, 0, 2).contiguous().view(n_w, H, block)

        def process_block(mat):
            return sinkhorn_log(mat, n_iter)

        W_hat, mu1, mu2 = torch.vmap(process_block, randomness='different')(W_batched)

    mu1 = mu1 / mu1.median()
    return mu1.view(-1).cuda().to(dtype)


def get_core_layers_module(model):
    """Find the module containing layers."""
    core = model
    for _ in range(4):
        if hasattr(core, "layers"):
            return core
        if hasattr(core, "model"):
            core = core.model
        else:
            break
    raise AttributeError("Could not find `.layers` module in model hierarchy")


def get_layer_prefix(model):
    """Get the prefix string for layer naming."""
    core = model
    parts = []
    for _ in range(4):
        if hasattr(core, "layers"):
            parts.append("layers")
            return ".".join(parts[:-1]) if len(parts) > 1 else "model.layers"
        if hasattr(core, "model"):
            parts.append("model")
            core = core.model
        else:
            break
    return "model.layers"


# ============================================================================
# PreSINQ Application for Qwen3.5
# ============================================================================

def absorb_sink_scale_qwen3_5(model, normalize_outproj=False, n_gqa_groups=2,
                              group_size=64, n_iter=4):
    """
    Apply PreSINQ normalization to Qwen3.5 model.
    
    Qwen3.5 uses Gated DeltaNet hybrid attention, but for the MLP and 
    standard attention components, we can apply similar normalization 
    as Qwen3.
    """
    print('Applying PreSINQ normalization to Qwen3.5...', flush=True)
    core = get_core_layers_module(model)

    for layer_idx, layer in tqdm(enumerate(core.layers), desc="PreSINQ (Qwen3.5)"):
        dev = layer.input_layernorm.weight.device
        dtype = layer.input_layernorm.weight.dtype

        # Check if this layer has standard attention or linear attention
        has_standard_attn = hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'q_proj')
        
        if has_standard_attn:
            # Standard attention layers (similar to Qwen3)
            # QKV normalization
            t_qkv = get_sink_scale(
                [layer.self_attn.q_proj.weight.data,
                 layer.self_attn.k_proj.weight.data,
                 layer.self_attn.v_proj.weight.data],
                block=group_size, n_iter=n_iter
            )
            layer.input_layernorm.weight.data = (
                layer.input_layernorm.weight.data.cuda() * t_qkv.view(-1)
            ).to(dev)
            layer.self_attn.q_proj.weight.data = torch.matmul(
                layer.self_attn.q_proj.weight.data.cuda(), torch.diag(1 / t_qkv)
            ).to(dev)
            layer.self_attn.k_proj.weight.data = torch.matmul(
                layer.self_attn.k_proj.weight.data.cuda(), torch.diag(1 / t_qkv)
            ).to(dev)
            layer.self_attn.v_proj.weight.data = torch.matmul(
                layer.self_attn.v_proj.weight.data.cuda(), torch.diag(1 / t_qkv)
            ).to(dev)

            # Optional: normalize attention out-proj
            if normalize_outproj and hasattr(layer.self_attn, 'o_proj'):
                oOut, oIn = layer.self_attn.o_proj.weight.shape
                t_o = get_sink_scale(
                    [layer.self_attn.o_proj.weight.data.reshape(n_gqa_groups * oOut, -1)],
                    block=group_size, n_iter=n_iter
                )
                layer.self_attn.v_proj.weight.data = torch.matmul(
                    torch.diag(t_o),
                    layer.self_attn.v_proj.weight.data.cuda()
                ).to(dev)
                t_o = torch.cat([t_o] * n_gqa_groups)
                layer.self_attn.o_proj.weight.data = torch.matmul(
                    layer.self_attn.o_proj.weight.data.cuda(),
                    torch.diag(1 / t_o)
                ).to(dev)

        # MLP normalization (always present)
        if hasattr(layer, 'mlp'):
            # MLP down / up
            t_d = get_sink_scale(
                [layer.mlp.down_proj.weight.data],
                block=group_size, n_iter=n_iter
            )
            layer.mlp.down_proj.weight.data = torch.matmul(
                layer.mlp.down_proj.weight.data.cuda(), torch.diag(1 / t_d)
            ).to(dev)
            layer.mlp.up_proj.weight.data = torch.matmul(
                torch.diag(t_d),
                layer.mlp.up_proj.weight.data.cuda()
            ).to(dev)

            # gate + up
            t_gu = get_sink_scale(
                [layer.mlp.gate_proj.weight.data, layer.mlp.up_proj.weight.data],
                block=group_size, n_iter=n_iter
            )
            layer.mlp.gate_proj.weight.data = torch.matmul(
                layer.mlp.gate_proj.weight.data.cuda(), torch.diag(1 / t_gu)
            ).to(dev)
            layer.mlp.up_proj.weight.data = torch.matmul(
                layer.mlp.up_proj.weight.data.cuda(), torch.diag(1 / t_gu)
            ).to(dev)
            layer.post_attention_layernorm.weight.data = (
                layer.post_attention_layernorm.weight.data.cuda() * t_gu.view(-1)
            ).to(dev)


def pre_sinq_qwen3_5(model, normalize_outproj=False, n_gqa_groups=2, 
                     n_repeat=3, group_size=64, n_iter=4):
    """Apply PreSINQ multiple times to Qwen3.5 model."""
    for i in range(n_repeat):
        print(f"\nPreSINQ pass {i+1}/{n_repeat}")
        absorb_sink_scale_qwen3_5(
            model,
            normalize_outproj=normalize_outproj,
            n_gqa_groups=n_gqa_groups,
            group_size=group_size,
            n_iter=n_iter,
        )


# ============================================================================
# GGUF Conversion Functions
# ============================================================================

def convert_hf_to_gguf(model_path, output_gguf_path, outtype="f16"):
    """Convert HuggingFace model to GGUF format using llama.cpp."""
    convert_script = "./llama.cpp/convert_hf_to_gguf.py"
    
    if not os.path.exists(convert_script):
        print(f"ERROR: Conversion script not found at {convert_script}")
        print("Please clone llama.cpp first:")
        print("  git clone https://github.com/ggerganov/llama.cpp")
        return False

    cmd = [
        "python3", convert_script,
        model_path,
        "--outfile", output_gguf_path,
        "--outtype", outtype
    ]

    print(f"Converting HF model to GGUF {outtype}...")
    print(f"Command: {' '.join(cmd)}")

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if result.returncode != 0:
            print(f"ERROR during conversion:")
            print(f"STDOUT: {result.stdout}")
            print(f"STDERR: {result.stderr}")
            return False
        print(f"Successfully converted to GGUF: {output_gguf_path}")
        return True
    except subprocess.TimeoutExpired:
        print("ERROR: Conversion timed out after 30 minutes")
        return False
    except Exception as e:
        print(f"ERROR during conversion: {e}")
        return False


def quantize_gguf_with_llama_cpp(input_gguf_path, output_gguf_path, quant_type="Q4_K_M"):
    """Quantize a GGUF model using llama.cpp quantize tool."""
    quantize_bin = "./llama.cpp/build/bin/llama-quantize"
    
    if not os.path.exists(quantize_bin):
        print(f"ERROR: Quantize binary not found at {quantize_bin}")
        print("Please build llama.cpp first:")
        print("  cd llama.cpp && mkdir build && cd build && cmake .. && make -j")
        return False

    cmd = [quantize_bin, input_gguf_path, output_gguf_path, quant_type]

    print(f"Quantizing GGUF model to {quant_type}...")
    print(f"Command: {' '.join(cmd)}")

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if result.returncode != 0:
            print(f"ERROR during quantization:")
            print(f"STDOUT: {result.stdout}")
            print(f"STDERR: {result.stderr}")
            return False
        print(f"Successfully quantized to {quant_type}: {output_gguf_path}")
        return True
    except subprocess.TimeoutExpired:
        print("ERROR: Quantization timed out after 30 minutes")
        return False
    except Exception as e:
        print(f"ERROR during quantization: {e}")
        return False


# ============================================================================
# Main Script
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Apply PreSINQ to Qwen3.5-0.8B and convert to GGUF"
    )
    
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen3.5-0.8B",
        help="HuggingFace model identifier"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./qwen3.5_08b_presinq_gguf",
        help="Output directory for the PreSINQ GGUF model"
    )
    parser.add_argument(
        "--quant_type",
        type=str,
        default="Q4_K_M",
        help="GGUF quantization type (Q4_0, Q4_K_M, Q5_K_M, Q6_K, Q8_0)"
    )
    parser.add_argument(
        "--group_size",
        type=int,
        default=64,
        help="Block/group size for Sinkhorn normalization"
    )
    parser.add_argument(
        "--n_iter",
        type=int,
        default=4,
        help="Number of Sinkhorn iterations"
    )
    parser.add_argument(
        "--n_repeat",
        type=int,
        default=3,
        help="Number of PreSINQ passes"
    )
    parser.add_argument(
        "--normalize_outproj",
        action="store_true",
        help="Also normalize attention output projection"
    )
    parser.add_argument(
        "--skip_gguf",
        action="store_true",
        help="Skip GGUF conversion (only save PreSINQ HuggingFace model)"
    )
    parser.add_argument(
        "--keep_fp16",
        action="store_true",
        help="Keep intermediate FP16 GGUF file"
    )
    
    args = parser.parse_args()
    
    # Check CUDA
    if not torch.cuda.is_available():
        print("ERROR: CUDA is required for PreSINQ!")
        print("Please run this script on a machine with NVIDIA GPU.")
        sys.exit(1)
    
    device = torch.cuda.current_device()
    print(f"Using CUDA device: {torch.cuda.get_device_name(device)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(device).total_mem / 1e9:.1f} GB")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("\n" + "="*70)
    print("PreSINQ GGUF Quantization for Qwen3.5-0.8B")
    print("="*70)
    print(f"Model: {args.model_name}")
    print(f"Output: {args.output_dir}")
    print(f"Quantization: {args.quant_type}")
    print(f"Group size: {args.group_size}")
    print(f"Iterations: {args.n_iter}")
    print(f"Repeat: {args.n_repeat}")
    print("="*70)
    
    # Step 1: Load model
    print("\n[Step 1/4] Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map='auto'
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=True,
    )
    model.eval()
    
    print(f"Model loaded: {model.config.model_type}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
    
    # Step 2: Apply PreSINQ
    print("\n[Step 2/4] Applying PreSINQ normalization...")
    pre_sinq_qwen3_5(
        model,
        normalize_outproj=args.normalize_outproj,
        n_gqa_groups=2,
        n_repeat=args.n_repeat,
        group_size=args.group_size,
        n_iter=args.n_iter,
    )
    
    # Step 3: Save PreSINQ model
    presinq_model_dir = os.path.join(args.output_dir, "presinq_hf_model")
    print(f"\n[Step 3/4] Saving PreSINQ model to {presinq_model_dir}...")
    model.save_pretrained(presinq_model_dir)
    tokenizer.save_pretrained(presinq_model_dir)
    print("PreSINQ HuggingFace model saved!")
    
    # Clear memory
    del model
    torch.cuda.empty_cache()
    gc.collect()
    
    # Step 4: Convert to GGUF
    if not args.skip_gguf:
        print("\n[Step 4/4] Converting to GGUF...")
        
        fp16_gguf = os.path.join(args.output_dir, f"Qwen3.5-0.8B-PreSINQ-fp16.gguf")
        quant_gguf = os.path.join(args.output_dir, f"Qwen3.5-0.8B-PreSINQ-{args.quant_type}.gguf")
        
        # Convert to FP16 GGUF
        if not convert_hf_to_gguf(presinq_model_dir, fp16_gguf, outtype="f16"):
            print("ERROR: Failed to convert to GGUF")
            sys.exit(1)
        
        # Quantize
        if not quantize_gguf_with_llama_cpp(fp16_gguf, quant_gguf, args.quant_type):
            print("ERROR: Failed to quantize GGUF")
            sys.exit(1)
        
        # Clean up FP16 file
        if not args.keep_fp16:
            print(f"\nRemoving intermediate FP16 file: {fp16_gguf}")
            try:
                os.remove(fp16_gguf)
            except Exception as e:
                print(f"Warning: Could not remove FP16 file: {e}")
        
        print("\n" + "="*70)
        print("SUCCESS!")
        print("="*70)
        print(f"PreSINQ GGUF model saved to: {quant_gguf}")
        print("\nTo use with llama.cpp:")
        print(f"  llama-cli -m {quant_gguf} -p 'Hello, how are you?'")
        print("="*70)
    else:
        print("\n" + "="*70)
        print("SUCCESS!")
        print("="*70)
        print(f"PreSINQ HuggingFace model saved to: {presinq_model_dir}")
        print("\nTo convert to GGUF manually:")
        print(f"  python llama.cpp/convert_hf_to_gguf.py {presinq_model_dir} --outfile model.gguf")
        print("="*70)


if __name__ == "__main__":
    main()