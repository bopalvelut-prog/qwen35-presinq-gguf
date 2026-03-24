#!/usr/bin/env python3
"""
Pure NumPy PreSINQ for Qwen3.5-0.8B
No PyTorch required - uses only safetensors + numpy
Handles bfloat16 by manual parsing
Simplified PreSINQ that works with the Qwen3.5 hybrid architecture
"""

import os
import sys
import json
import numpy as np
from pathlib import Path


def sinkhorn_normalize_rows(matrix, n_iter=4):
    """Apply Sinkhorn row normalization and return scaling factors."""
    W = matrix.astype(np.float64)
    
    for _ in range(n_iter):
        # Row normalization
        row_sums = np.abs(W).sum(axis=1, keepdims=True)
        row_sums = np.maximum(row_sums, 1e-10)
        W = W / row_sums
        
        # Column normalization  
        col_sums = np.abs(W).sum(axis=0, keepdims=True)
        col_sums = np.maximum(col_sums, 1e-10)
        W = W / col_sums
    
    # Return row scaling factors
    row_norms = np.abs(W).sum(axis=1)
    row_norms = row_norms / np.median(row_norms)
    return row_norms.astype(np.float32)


def apply_presinq_matrix(matrix, n_iter=4):
    """Apply Sinkhorn normalization to a single weight matrix."""
    W = matrix.astype(np.float64)
    
    for _ in range(n_iter):
        row_sums = np.abs(W).sum(axis=1, keepdims=True)
        row_sums = np.maximum(row_sums, 1e-10)
        W = W / row_sums
        
        col_sums = np.abs(W).sum(axis=0, keepdims=True)
        col_sums = np.maximum(col_sums, 1e-10)
        W = W / col_sums
    
    return W.astype(matrix.dtype)


def bf16_bytes_to_fp32(bf16_bytes):
    """Convert bfloat16 bytes to float32 numpy array."""
    uint16_arr = np.frombuffer(bf16_bytes, dtype=np.uint16)
    fp32_bits = uint16_arr.astype(np.uint32) << 16
    return fp32_bits.view(np.float32)


def load_safetensors(filepath):
    """Load safetensors file manually, handling bfloat16."""
    weights = {}
    
    with open(filepath, 'rb') as f:
        header_len = int.from_bytes(f.read(8), 'little')
        header_bytes = f.read(header_len)
        header = json.loads(header_bytes)
        data_start = 8 + header_len
        
        for name, info in header.items():
            dtype_str = info['dtype']
            shape = info['shape']
            start, end = info['data_offsets']
            
            f.seek(data_start + start)
            data_bytes = f.read(end - start)
            
            if dtype_str == 'BF16':
                tensor = bf16_bytes_to_fp32(data_bytes).reshape(shape)
            elif dtype_str == 'F32':
                tensor = np.frombuffer(data_bytes, dtype=np.float32).reshape(shape).copy()
            elif dtype_str == 'F16':
                tensor = np.frombuffer(data_bytes, dtype=np.float16).reshape(shape).copy().astype(np.float32)
            elif dtype_str in ('I64', 'I32'):
                dtype = np.int64 if dtype_str == 'I64' else np.int32
                tensor = np.frombuffer(data_bytes, dtype=dtype).reshape(shape).copy()
            else:
                continue
            
            weights[name] = tensor
    
    return weights


def save_safetensors(weights, filepath):
    """Save weights dict as safetensors file (all as float32)."""
    from safetensors.numpy import save_file
    save_file(weights, filepath)


def apply_presinq_to_weights(weights_dict, n_repeat=2, n_iter=4):
    """Apply PreSINQ normalization to model weights.
    
    Simplified approach for Qwen3.5 hybrid architecture:
    - For standard attention layers: normalize Q, K, V, O projections
    - For all MLP layers: normalize gate, up, down projections
    - Skip linear attention layers (different architecture)
    """
    
    print(f"Applying PreSINQ (n_repeat={n_repeat}, n_iter={n_iter})...")
    
    # Find standard attention layers
    attn_layers = []
    for i in range(24):
        if f"model.language_model.layers.{i}.self_attn.q_proj.weight" in weights_dict:
            attn_layers.append(i)
    print(f"Standard attention layers: {attn_layers}")
    
    for repeat in range(n_repeat):
        print(f"\nPreSINQ pass {repeat + 1}/{n_repeat}")
        
        # Process standard attention layers
        for layer_idx in attn_layers:
            prefix = f"model.language_model.layers.{layer_idx}."
            
            # Normalize Q projection
            q_key = f"{prefix}self_attn.q_proj.weight"
            if q_key in weights_dict:
                weights_dict[q_key] = apply_presinq_matrix(weights_dict[q_key], n_iter)
            
            # Normalize K projection
            k_key = f"{prefix}self_attn.k_proj.weight"
            if k_key in weights_dict:
                weights_dict[k_key] = apply_presinq_matrix(weights_dict[k_key], n_iter)
            
            # Normalize V projection
            v_key = f"{prefix}self_attn.v_proj.weight"
            if v_key in weights_dict:
                weights_dict[v_key] = apply_presinq_matrix(weights_dict[v_key], n_iter)
            
            # Normalize O projection
            o_key = f"{prefix}self_attn.o_proj.weight"
            if o_key in weights_dict:
                weights_dict[o_key] = apply_presinq_matrix(weights_dict[o_key], n_iter)
        
        # Process MLP layers (all 24 layers)
        for layer_idx in range(24):
            prefix = f"model.language_model.layers.{layer_idx}."
            
            # Normalize gate projection
            gate_key = f"{prefix}mlp.gate_proj.weight"
            if gate_key in weights_dict:
                weights_dict[gate_key] = apply_presinq_matrix(weights_dict[gate_key], n_iter)
            
            # Normalize up projection
            up_key = f"{prefix}mlp.up_proj.weight"
            if up_key in weights_dict:
                weights_dict[up_key] = apply_presinq_matrix(weights_dict[up_key], n_iter)
            
            # Normalize down projection
            down_key = f"{prefix}mlp.down_proj.weight"
            if down_key in weights_dict:
                weights_dict[down_key] = apply_presinq_matrix(weights_dict[down_key], n_iter)
            
            if layer_idx % 4 == 0:
                print(f"  Processed layer {layer_idx}")
    
    print("\nPreSINQ normalization complete!")
    return weights_dict


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Pure NumPy PreSINQ for Qwen3.5-0.8B")
    parser.add_argument("--model_dir", type=str, default="/home/m/qwen35_model")
    parser.add_argument("--output_dir", type=str, default="/home/m/qwen35_presinq")
    parser.add_argument("--n_repeat", type=int, default=2)
    parser.add_argument("--n_iter", type=int, default=4)
    args = parser.parse_args()
    
    # Find model file
    model_files = list(Path(args.model_dir).glob("*.safetensors"))
    if not model_files:
        print(f"No safetensors files found in {args.model_dir}")
        sys.exit(1)
    
    model_file = str(model_files[0])
    print(f"Loading model from: {model_file}")
    
    # Load weights
    weights = load_safetensors(model_file)
    print(f"Loaded {len(weights)} tensors")
    
    # Apply PreSINQ
    weights = apply_presinq_to_weights(weights, args.n_repeat, args.n_iter)
    
    # Save
    os.makedirs(args.output_dir, exist_ok=True)
    output_file = os.path.join(args.output_dir, "model.safetensors")
    print(f"\nSaving to: {output_file}")
    save_safetensors(weights, output_file)
    
    # Copy config files
    import shutil
    for f in ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors.index.json']:
        src = os.path.join(args.model_dir, f)
        if os.path.exists(src):
            shutil.copy(src, args.output_dir)
            print(f"Copied {f}")
    
    print("\nDone! PreSINQ model saved to:", args.output_dir)


if __name__ == "__main__":
    main()
