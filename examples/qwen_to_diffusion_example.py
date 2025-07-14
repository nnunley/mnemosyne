#!/usr/bin/env python3
"""
Example script showing how to adapt Qwen-2.5-Coder to a diffusion model.
"""

import torch
from transformers import AutoTokenizer
import sys
import os

# Add src to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.ar_to_diffusion_adapter import adapt_ar_model_to_diffusion


def main():
    # Model selection (can use any of these)
    model_options = {
        "qwen-0.5b": "Qwen/Qwen2.5-Coder-0.5B",
        "qwen-1.5b": "Qwen/Qwen2.5-Coder-1.5B",
        "gpt2": "gpt2",
        "gpt2-medium": "gpt2-medium",
    }
    
    # Select model
    model_name = model_options["qwen-0.5b"]  # Start with smaller model for testing
    print(f"Loading {model_name}...")
    
    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Create adapter
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = adapt_ar_model_to_diffusion(
        model_name_or_path=model_name,
        tokenizer=tokenizer,
        device=device,
        anneal_steps=10000,
        enable_shift=True
    )
    
    print(f"Model adapted successfully!")
    print(f"Model type: {model.config.model_type}")
    print(f"Vocabulary size: {len(tokenizer)}")
    print(f"Device: {device}")
    
    # Example 1: Training mode (single forward pass)
    print("\n=== Training Example ===")
    
    # Prepare sample input
    text = "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)"
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    input_ids = inputs['input_ids'].to(device)
    
    # Sample timestep
    t = torch.tensor([0.5], device=device)  # Middle of diffusion process
    
    # Forward pass
    outputs = model.diffusion_forward(x_0=input_ids, t=t)
    print(f"Training loss: {outputs['loss'].item():.4f}")
    print(f"Unweighted loss: {outputs['unweighted_loss'].item():.4f}")
    
    # Example 2: Generation
    print("\n=== Generation Example ===")
    
    prompts = [
        "def quicksort(arr):",
        "class Stack:\n    def __init__(self):",
        "# Function to find prime numbers",
        "import torch\nimport torch.nn as nn\n\nclass",
    ]
    
    for prompt in prompts:
        print(f"\nPrompt: {repr(prompt)}")
        
        # Tokenize
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
        input_ids = inputs['input_ids'].to(device)
        
        # Generate
        with torch.no_grad():
            output_ids = model.generate(
                input_ids=input_ids,
                max_new_tokens=50,
                diffusion_steps=50,  # Fewer steps for faster generation
                temperature=0.8,
                top_p=0.9,
                src_mask=torch.ones_like(input_ids, dtype=torch.bool)  # Keep prompt unchanged
            )
        
        # Decode
        generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        print(f"Generated: {repr(generated_text)}")
    
    # Example 3: Attention mask annealing visualization
    print("\n=== Attention Mask Annealing ===")
    
    seq_len = 16
    batch_size = 1
    
    # Show masks at different annealing stages
    for ratio in [0.0, 0.25, 0.5, 0.75, 1.0]:
        mask = model.mask_annealer.get_anneal_attn_mask(
            seq_len=seq_len,
            batch_size=batch_size,
            dtype=torch.float32,
            device=device,
            attn_mask_ratio=ratio
        )
        
        # Convert to binary for visualization (attended=1, masked=0)
        binary_mask = (mask[0, 0] > -1000).float().cpu()
        
        print(f"\nAnnealing ratio: {ratio}")
        print("Attention pattern (1=attended, 0=masked):")
        for i in range(min(8, seq_len)):  # Show first 8 rows
            row = binary_mask[i, :min(8, seq_len)]
            print("".join("█" if x > 0.5 else "░" for x in row))
    
    # Example 4: Memory integration (if available)
    print("\n=== Memory Integration ===")
    
    if model.memory_module is not None:
        print("Memory module is available!")
        # This would be used during training/generation
    else:
        print("No memory module configured")
        print("To enable memory, create adapter with memory_module parameter")


if __name__ == "__main__":
    main()