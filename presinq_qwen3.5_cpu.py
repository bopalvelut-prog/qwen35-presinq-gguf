"""
CPU-compatible Pre-SINQ for Qwen3.5 models.
Handles mixed linear_attention + full_attention architecture.
Based on huawei-csl/SINQ but modified for CPU.
"""
import os
import sys
import argparse
import gc

import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

# Add SINQ to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "SINQ"))
if not os.path.exists(os.path.join(os.path.dirname(__file__), "..", "SINQ", "sinq")):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "SINQ"))
from sinq.sinkhorn import sinkhorn_log


def find_block(H, W, block):
    for i in range(W):
        if (W % (block + i) == 0):
            return block + i
        elif (W % (block - i) == 0):
            return block - i
    return block


def get_sink_scale(matrix_list, cat_dim=0, block=64, n_iter=4):
    """Compute Sinkhorn scales on CPU."""
    W = torch.cat(matrix_list, dim=cat_dim)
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
    return mu1.view(-1).to(dtype)


def get_core_layers_module(model):
    """Find the transformer layers module."""
    core = model
    for _ in range(4):
        if hasattr(core, "layers"):
            return core
        if hasattr(core, "model"):
            core = core.model
        elif hasattr(core, "language_model"):
            core = core.language_model
        else:
            break
    raise AttributeError("Could not find `.layers` module")


def get_layer_prefix(model):
    """Get the prefix string for layer naming."""
    core = model
    parts = []
    for _ in range(4):
        if hasattr(core, "layers"):
            parts.append("layers")
            return ".".join(parts)
        if hasattr(core, "model"):
            parts.append("model")
            core = core.model
        elif hasattr(core, "language_model"):
            parts.append("language_model")
            core = core.language_model
        else:
            break
    return "model.language_model.layers"


def has_standard_attention(layer):
    """Check if layer has standard attention (not linear attention)."""
    return hasattr(layer, "self_attn") and hasattr(layer.self_attn, "q_proj")


def has_mlp(layer):
    """Check if layer has standard MLP."""
    return hasattr(layer, "mlp") and hasattr(layer.mlp, "gate_proj")


def pre_sinq_qwen3_5(model, n_repeat=3, group_size=64, n_iter=4):
    """
    Apply Pre-SINQ to Qwen3.5 models.
    Handles mixed linear_attention + full_attention architecture.
    Only applies to layers with standard attention and MLP.
    """
    core = get_core_layers_module(model)

    full_attn_count = 0
    linear_attn_count = 0
    mlp_count = 0

    for _ in range(n_repeat):
        for layer_idx, layer in tqdm(enumerate(core.layers), desc="Pre-SINQ (Qwen3.5)"):
            dev = next(layer.parameters()).device
            dtype = next(layer.parameters()).dtype

            # Check if this layer has standard attention
            if has_standard_attention(layer):
                full_attn_count += 1 if _ == 0 else 0

                # 1. Attention QKV normalization
                t_qkv = get_sink_scale(
                    [layer.self_attn.q_proj.weight.data,
                     layer.self_attn.k_proj.weight.data,
                     layer.self_attn.v_proj.weight.data],
                    block=group_size, n_iter=n_iter
                )
                # Absorb into input_layernorm
                if hasattr(layer, "input_layernorm"):
                    layer.input_layernorm.weight.data = (
                        layer.input_layernorm.weight.data * t_qkv.view(-1)
                    ).to(dev)
                # Scale down Q, K, V projections
                layer.self_attn.q_proj.weight.data = torch.matmul(
                    layer.self_attn.q_proj.weight.data, torch.diag(1 / t_qkv)
                ).to(dev)
                layer.self_attn.k_proj.weight.data = torch.matmul(
                    layer.self_attn.k_proj.weight.data, torch.diag(1 / t_qkv)
                ).to(dev)
                layer.self_attn.v_proj.weight.data = torch.matmul(
                    layer.self_attn.v_proj.weight.data, torch.diag(1 / t_qkv)
                ).to(dev)

                # 2. Attention output projection normalization
                if hasattr(layer.self_attn, "o_proj"):
                    oOut, oIn = layer.self_attn.o_proj.weight.shape
                    # GQA handling
                    n_group = layer.self_attn.v_proj.weight.shape[0] // oOut
                    if n_group > 0:
                        t_o = get_sink_scale(
                            [layer.self_attn.o_proj.weight.data.reshape(n_group * oOut, -1)],
                            block=group_size, n_iter=n_iter
                        )
                        layer.self_attn.v_proj.weight.data = torch.matmul(
                            torch.diag(t_o),
                            layer.self_attn.v_proj.weight.data
                        ).to(dev)
                        t_o_cat = torch.cat([t_o] * n_group)
                        layer.self_attn.o_proj.weight.data = torch.matmul(
                            layer.self_attn.o_proj.weight.data,
                            torch.diag(1 / t_o_cat)
                        ).to(dev)

            else:
                linear_attn_count += 1 if _ == 0 else 0

            # 3. MLP normalization (applies to all layers with MLP)
            if has_mlp(layer):
                mlp_count += 1 if _ == 0 else 0

                # MLP gate+up normalization
                t_gu = get_sink_scale(
                    [layer.mlp.gate_proj.weight.data, layer.mlp.up_proj.weight.data],
                    block=group_size, n_iter=n_iter
                )
                # Absorb into post_attention_layernorm
                if hasattr(layer, "post_attention_layernorm"):
                    layer.post_attention_layernorm.weight.data = (
                        layer.post_attention_layernorm.weight.data * t_gu.view(-1)
                    ).to(dev)
                # Scale down gate and up projections
                layer.mlp.gate_proj.weight.data = torch.matmul(
                    layer.mlp.gate_proj.weight.data, torch.diag(1 / t_gu)
                ).to(dev)
                layer.mlp.up_proj.weight.data = torch.matmul(
                    layer.mlp.up_proj.weight.data, torch.diag(1 / t_gu)
                ).to(dev)

                # MLP down normalization
                t_d = get_sink_scale(
                    [layer.mlp.down_proj.weight.data],
                    block=group_size, n_iter=n_iter
                )
                layer.mlp.down_proj.weight.data = torch.matmul(
                    layer.mlp.down_proj.weight.data, torch.diag(1 / t_d)
                ).to(dev)
                layer.mlp.up_proj.weight.data = torch.matmul(
                    torch.diag(t_d),
                    layer.mlp.up_proj.weight.data
                ).to(dev)

    print(f"Processed: {full_attn_count} full-attention layers, {linear_attn_count} linear-attention layers, {mlp_count} MLP layers")
    return model


def main():
    parser = argparse.ArgumentParser(description="Pre-SINQ for Qwen3.5 (CPU mode)")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--output_dir", type=str, default="./qwen3.5-0.8b-presinq")
    parser.add_argument("--group_size", type=int, default=64)
    parser.add_argument("--n_iter", type=int, default=4)
    parser.add_argument("--n_repeat", type=int, default=2)
    parser.add_argument("--skip_gguf", action="store_true")
    args = parser.parse_args()

    device = "cpu"
    print(f"Using device: {device}")
    print(f"Model: {args.model_name}")
    print(f"Pre-SINQ config: group_size={args.group_size}, n_iter={args.n_iter}, n_repeat={args.n_repeat}")

    # Load model
    print("\nLoading model...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        dtype=torch.float32,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=True,
    )
    model.eval()

    # Apply Pre-SINQ
    print("\nApplying Pre-SINQ...")
    model = pre_sinq_qwen3_5(
        model,
        n_repeat=args.n_repeat,
        group_size=args.group_size,
        n_iter=args.n_iter
    )

    # Save the Pre-SINQ model
    print(f"\nSaving Pre-SINQ model to {args.output_dir}...")
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Pre-SINQ model saved to {args.output_dir}")

    if not args.skip_gguf:
        print("\n" + "="*60)
        print("GGUF Conversion Instructions")
        print("="*60)
        print(f"""
To convert to GGUF, use llama.cpp:

1. Clone llama.cpp (if not already):
   git clone https://github.com/ggerganov/llama.cpp.git
   cd llama.cpp && make -j

2. Convert to GGUF FP16:
   python llama.cpp/convert_hf_to_gguf.py {args.output_dir} \\
     --outfile qwen3.5-0.8b-presinq-f16.gguf --outtype f16

3. Quantize to Q4_K_M:
   ./llama.cpp/llama-quantize qwen3.5-0.8b-presinq-f16.gguf \\
     qwen3.5-0.8b-presinq-Q4_K_M.gguf Q4_K_M
""")

    print("\nPre-SINQ complete!")


if __name__ == "__main__":
    main()
