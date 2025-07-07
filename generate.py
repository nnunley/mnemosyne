#!/usr/bin/env python3
"""
Mercury Diffusion Model - Inference Script
Generate code samples using a trained Mercury model.
"""

import argparse
import torch
from pathlib import Path
from transformers import AutoTokenizer

from src.config import ModelConfig
from src.models.mercury import MercuryModel
from src.utils import FileUtils


def load_model(checkpoint_path: Path, device: str = "auto") -> tuple:
    """Load trained model from checkpoint."""
    
    print(f"📂 Loading model from {checkpoint_path}")
    
    # Determine device
    if device == "auto":
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda" 
        else:
            device = "cpu"
    
    print(f"🖥️  Using device: {device}")
    
    # Load checkpoint
    checkpoint = FileUtils.safe_load_checkpoint(checkpoint_path, map_location=device)
    
    # We need to reconstruct the model config from the saved model
    # For now, use the same config as training (this could be saved in checkpoint)
    model_config = ModelConfig(
        vocab_size=50257,
        d_model=512,
        num_layers=6,
        num_heads=8,
        max_seq_len=256,
        timesteps=100,
        schedule_type="cosine",
        dropout=0.1,
    )
    
    # Create model and load weights
    model = MercuryModel(config=model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print(f"✅ Model loaded successfully")
    print(f"   • Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"   • Training epoch: {checkpoint['epoch']}")
    print(f"   • Training loss: {checkpoint['loss']:.4f}")
    
    return model, tokenizer, device


def generate_samples(
    model,
    tokenizer, 
    device: str,
    num_samples: int = 3,
    max_length: int = 100,
    num_steps: int = 50,
    temperature: float = 1.0,
    prompt: str = None
):
    """Generate code samples from the model."""
    
    print(f"\n🎯 Generating {num_samples} samples...")
    print(f"   • Max length: {max_length} tokens")
    print(f"   • Diffusion steps: {num_steps}")
    print(f"   • Temperature: {temperature}")
    
    if prompt:
        print(f"   • Prompt: '{prompt}'")
    
    samples = []
    
    with torch.no_grad():
        if prompt:
            # Use new text continuation functionality
            print(f"   Using prompt conditioning...")
            
            if num_samples == 1:
                # Single sample
                continuation = model.continue_text(
                    prompt_text=prompt,
                    tokenizer=tokenizer,
                    max_new_tokens=max_length,
                    num_steps=num_steps,
                    temperature=temperature,
                    batch_size=1
                )
                samples.append(prompt + continuation)
            else:
                # Multiple samples
                continuations = model.continue_text(
                    prompt_text=prompt,
                    tokenizer=tokenizer,
                    max_new_tokens=max_length,
                    num_steps=num_steps,
                    temperature=temperature,
                    batch_size=num_samples
                )
                for continuation in continuations:
                    samples.append(prompt + continuation)
        else:
            # Original unconditional generation
            for i in range(num_samples):
                print(f"   Generating sample {i+1}/{num_samples}...")
                
                # Generate tokens using diffusion sampling
                generated_tokens = model.sample(
                    batch_size=1,
                    seq_len=max_length, 
                    num_steps=num_steps,
                    temperature=temperature
                )
                
                # Decode tokens to text
                generated_text = tokenizer.decode(
                    generated_tokens[0], 
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True
                )
                
                samples.append(generated_text)
    
    return samples


def main():
    parser = argparse.ArgumentParser(description="Generate code with Mercury diffusion model")
    parser.add_argument(
        "--model", 
        type=str, 
        default="checkpoints/best_model.pt",
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--num-samples", 
        type=int, 
        default=3,
        help="Number of samples to generate"
    )
    parser.add_argument(
        "--max-length", 
        type=int, 
        default=100,
        help="Maximum length of generated code"
    )
    parser.add_argument(
        "--num-steps", 
        type=int, 
        default=50,
        help="Number of diffusion denoising steps"
    )
    parser.add_argument(
        "--temperature", 
        type=float, 
        default=1.0,
        help="Sampling temperature (higher = more random)"
    )
    parser.add_argument(
        "--prompt", 
        type=str, 
        default=None,
        help="Text prompt to condition generation (enables text continuation)"
    )
    parser.add_argument(
        "--device", 
        type=str, 
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device to use for inference"
    )
    
    args = parser.parse_args()
    
    print("🪐 Mercury Diffusion Model - Code Generation")
    print("=" * 50)
    
    # Check if model exists
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        print(f"Please train a model first:")
        print(f"   python train.py")
        return
    
    try:
        # Load model
        model, tokenizer, device = load_model(model_path, args.device)
        
        # Generate samples
        samples = generate_samples(
            model=model,
            tokenizer=tokenizer,
            device=device,
            num_samples=args.num_samples,
            max_length=args.max_length,
            num_steps=args.num_steps,
            temperature=args.temperature,
            prompt=args.prompt
        )
        
        # Display results
        print(f"\n📝 Generated Code Samples:")
        print("=" * 50)
        
        for i, sample in enumerate(samples, 1):
            print(f"\n--- Sample {i} ---")
            print(sample)
            print("-" * 30)
        
        print(f"\n✅ Generation completed!")
        
    except Exception as e:
        print(f"❌ Generation failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()