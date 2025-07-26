#!/usr/bin/env python3
"""
SmolLM-SEDD Local Demo Script
Run this locally to test the brain transplant model without k8s
"""

import argparse
import os
import sys
import time
from pathlib import Path

# Check if we have the required packages
try:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError:
    print("❌ Missing required packages. Install with:")
    print("pip install torch transformers numpy")
    sys.exit(1)

print("🧠 SmolLM-SEDD Brain Transplant Demo (Local Version)")
print("=" * 60)


class SimpleSmolLMSEDD:
    """Simplified SmolLM-SEDD for local demo"""

    def __init__(self, model_name="HuggingFaceTB/SmolLM2-135M"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            print(f"✅ Using GPU: {torch.cuda.get_device_name()}")
        else:
            print(f"⚠️  Using CPU (will be slower)")

        print(f"\n📥 Loading {model_name}...")
        print("   (First run will download ~550MB)")

        # Load model and tokenizer
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            device_map="auto" if self.device.type == "cuda" else None,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Move to device if CPU
        if self.device.type == "cpu":
            self.model = self.model.to(self.device)

        # Model info
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"✅ Model loaded: {total_params/1e6:.1f}M parameters")

        # Simple diffusion noise for demo
        self.noise_scale = 0.05

    def generate_baseline(self, prompt, max_length=30, temperature=0.8):
        """Standard generation (no diffusion)"""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                inputs.input_ids,
                max_new_tokens=max_length,
                do_sample=True,
                temperature=temperature,
                top_k=50,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def generate_with_diffusion(self, prompt, max_length=30, temperature=0.8):
        """Simulated diffusion-enhanced generation"""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        generated_ids = inputs.input_ids.clone()

        # Simple diffusion simulation (not real SEDD, but demonstrates concept)
        for _ in range(max_length):
            with torch.no_grad():
                # Get model outputs
                outputs = self.model(generated_ids)
                logits = outputs.logits[:, -1, :]

                # Add small "diffusion refinement" (simulated)
                # In real SEDD, this would be proper noise prediction
                noise = torch.randn_like(logits) * self.noise_scale
                refined_logits = logits + noise

                # Sample next token
                probs = torch.nn.functional.softmax(refined_logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, 1)

                # Append token
                generated_ids = torch.cat([generated_ids, next_token], dim=-1)

                # Stop at EOS
                if next_token.item() == self.tokenizer.eos_token_id:
                    break

        return self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)


def run_demo():
    """Interactive demo"""

    parser = argparse.ArgumentParser(description="SmolLM-SEDD Local Demo")
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M", help="Model name")
    parser.add_argument("--cpu", action="store_true", help="Force CPU usage")
    args = parser.parse_args()

    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    # Initialize model
    print("\n🚀 Initializing SmolLM-SEDD...")
    generator = SimpleSmolLMSEDD(args.model)

    # Demo prompts
    test_prompts = [
        "The future of artificial intelligence is",
        "In a world where machines can think,",
        "Scientists discovered that diffusion models",
        "The key to understanding language is",
        "Researchers at ByteDance found that",
    ]

    print("\n" + "=" * 60)
    print("📝 GENERATION COMPARISON")
    print("=" * 60)

    for i, prompt in enumerate(test_prompts[:3]):  # Just 3 for quick demo
        print(f"\n🎯 Prompt {i+1}: '{prompt}'")
        print("-" * 50)

        # Baseline generation
        start_time = time.time()
        baseline = generator.generate_baseline(prompt, max_length=25)
        baseline_time = time.time() - start_time
        print(f"📝 Baseline: {baseline}")
        print(f"   ⏱️  Time: {baseline_time:.2f}s")

        # "Diffusion" generation
        start_time = time.time()
        diffusion = generator.generate_with_diffusion(prompt, max_length=25)
        diffusion_time = time.time() - start_time
        print(f"🧠 Diffusion: {diffusion}")
        print(f"   ⏱️  Time: {diffusion_time:.2f}s")

    # Interactive mode
    print("\n" + "=" * 60)
    print("💬 INTERACTIVE MODE")
    print("=" * 60)
    print("Enter your prompts (or 'quit' to exit):")

    while True:
        try:
            user_prompt = input("\n>>> ").strip()

            if user_prompt.lower() in ["quit", "exit", "q"]:
                print("👋 Goodbye!")
                break

            if not user_prompt:
                continue

            print("\nGenerating...")

            # Generate both versions
            baseline = generator.generate_baseline(user_prompt, max_length=30)
            diffusion = generator.generate_with_diffusion(user_prompt, max_length=30)

            print(f"\n📝 Baseline: {baseline}")
            print(f"\n🧠 Diffusion: {diffusion}")

        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")


if __name__ == "__main__":
    print("\n💡 Note: This is a simplified demo showing the concept.")
    print("   The k8s deployment has the full implementation with:")
    print("   - Proper diffusion head (1.4M trainable params)")
    print("   - Adaptive scheduling and ByteDance PMA")
    print("   - MLflow tracking and checkpointing")
    print("\n🌐 Network Issue: Can't reach k8s services at <gpu-host>")
    print("   Check firewall settings or use kubectl port-forward")

    run_demo()
