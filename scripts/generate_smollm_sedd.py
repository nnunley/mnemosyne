#!/usr/bin/env python3
"""
SmolLM-SEDD Text Generation Script
Day 8-10: Generate text from trained diffusion model
"""

import argparse
import logging
import os

# Setup paths
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.append("/home/user/development/diffusion_model")
from models.smollm_sedd_advanced import AdvancedSmolLMSEDD, ByteDancePMAConfig

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class SmolLMSEDDGenerator:
    """Text generator using trained SmolLM-SEDD model"""

    def __init__(self, checkpoint_path: str, model_name: str = "HuggingFaceTB/SmolLM2-135M"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        # Load model
        logger.info("Loading SmolLM-SEDD model...")
        pma_config = ByteDancePMAConfig()
        self.model = AdvancedSmolLMSEDD(
            model_name=model_name, cache_dir="/fast/huggingface", pma_config=pma_config
        ).to(self.device)

        self.tokenizer = self.model.tokenizer

        # Load trained checkpoint
        if checkpoint_path and os.path.exists(checkpoint_path):
            logger.info(f"Loading checkpoint from {checkpoint_path}")
            self.load_checkpoint(checkpoint_path)
        else:
            logger.warning("No checkpoint found, using randomly initialized diffusion head")

        self.model.eval()

    def load_checkpoint(self, checkpoint_path: str):
        """Load trained diffusion head weights"""
        try:
            # Use weights_only=False for compatibility with our checkpoint format
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

            if "model_state_dict" in checkpoint:
                # Load only the diffusion head (SmolLM remains frozen)
                self.model.diffusion_head.load_state_dict(checkpoint["model_state_dict"])
                logger.info(f"Loaded checkpoint from step {checkpoint.get('step', 'unknown')}")
            else:
                logger.error("Invalid checkpoint format")
        except Exception as e:
            logger.error(f"Failed to load checkpoint: {e}")
            logger.warning("Continuing with randomly initialized diffusion head")

    @torch.no_grad()
    def generate_from_noise(
        self,
        prompt: str,
        max_length: int = 50,
        num_inference_steps: int = 100,
        temperature: float = 1.0,
        top_k: Optional[int] = 50,
    ) -> str:
        """Generate text using diffusion denoising from pure noise"""

        # Tokenize prompt
        prompt_tokens = self.tokenizer(
            prompt, return_tensors="pt", padding=True, truncation=True
        ).to(self.device)

        batch_size = prompt_tokens.input_ids.shape[0]
        prompt_length = prompt_tokens.input_ids.shape[1]

        # Get prompt embeddings from SmolLM
        with torch.no_grad():
            prompt_embeddings = self.model.smollm.get_input_embeddings()(prompt_tokens.input_ids)
            prompt_outputs = self.model.smollm.model(inputs_embeds=prompt_embeddings)
            prompt_hiddens = prompt_outputs.last_hidden_state

        # Create sequence to complete (prompt + noise for generation)
        total_length = min(prompt_length + max_length, 128)  # Cap at model's max length
        gen_length = total_length - prompt_length

        if gen_length <= 0:
            return prompt  # Prompt is already at max length

        # Initialize with noise for the generation part
        gen_shape = (batch_size, gen_length, self.model.hidden_size)
        x_t = torch.randn(gen_shape, device=self.device, dtype=prompt_hiddens.dtype)

        # Combine prompt and generation tensors
        full_sequence = torch.cat([prompt_hiddens, x_t], dim=1)

        # Denoising loop
        timesteps = np.linspace(999, 0, num_inference_steps, dtype=int)

        logger.info(f"Generating {gen_length} tokens with {num_inference_steps} denoising steps...")

        for i, t in enumerate(tqdm(timesteps, desc="Denoising")):
            t_tensor = torch.full((batch_size,), t, device=self.device, dtype=torch.long)

            # Only denoise the generation part, keep prompt fixed
            x_gen = full_sequence[:, prompt_length:, :]

            # Predict noise for generation part
            noise_pred = self.model.predict_noise(x_gen, t_tensor)

            # Denoising step (simplified DDPM)
            if t > 0:
                # Get noise schedule values
                alpha_t = self.model.alphas[t]
                alpha_cumprod_t = self.model.alphas_cumprod[t]
                alpha_cumprod_prev = (
                    self.model.alphas_cumprod[t - 1] if t > 0 else torch.tensor(1.0)
                )
                beta_t = self.model.betas[t]

                # Compute denoised prediction
                pred_x0 = (x_gen - torch.sqrt(1 - alpha_cumprod_t) * noise_pred) / torch.sqrt(
                    alpha_cumprod_t
                )

                # Compute previous sample
                pred_prev_sample = (
                    torch.sqrt(alpha_cumprod_prev) * pred_x0
                    + torch.sqrt(1 - alpha_cumprod_prev - beta_t) * noise_pred
                )

                # Add noise if not final step
                if i < len(timesteps) - 1:
                    noise = torch.randn_like(x_gen)
                    pred_prev_sample = pred_prev_sample + torch.sqrt(beta_t) * noise

                x_gen = pred_prev_sample
            else:
                # Final step - direct prediction
                alpha_cumprod_t = self.model.alphas_cumprod[t]
                x_gen = (x_gen - torch.sqrt(1 - alpha_cumprod_t) * noise_pred) / torch.sqrt(
                    alpha_cumprod_t
                )

            # Update full sequence
            full_sequence = torch.cat([prompt_hiddens, x_gen], dim=1)

        # Convert final embeddings back to tokens
        generated_tokens = self.embeddings_to_tokens(x_gen, temperature=temperature, top_k=top_k)

        # Decode generated tokens
        generated_text = self.tokenizer.decode(generated_tokens[0], skip_special_tokens=True)

        return prompt + generated_text

    def embeddings_to_tokens(
        self, embeddings: torch.Tensor, temperature: float = 1.0, top_k: Optional[int] = 50
    ) -> torch.Tensor:
        """Convert embeddings back to token IDs using the language model head"""

        # Use SmolLM's language model head to get logits
        with torch.no_grad():
            # Get the language model head from SmolLM
            lm_head = self.model.smollm.lm_head
            logits = lm_head(embeddings)  # [batch, seq_len, vocab_size]

            # Apply temperature scaling
            if temperature != 1.0:
                logits = logits / temperature

            # Apply top-k filtering
            if top_k is not None:
                top_k = min(top_k, logits.size(-1))
                indices_to_remove = logits < torch.topk(logits, top_k, dim=-1)[0][..., -1, None]
                logits[indices_to_remove] = float("-inf")

            # Sample from the distribution
            probs = F.softmax(logits, dim=-1)
            tokens = torch.multinomial(probs.view(-1, probs.size(-1)), 1).view(probs.shape[:-1])

        return tokens

    @torch.no_grad()
    def generate_autoregressive_hybrid(
        self, prompt: str, max_length: int = 50, num_diffusion_steps: int = 20
    ) -> str:
        """Alternative: Generate using diffusion-guided autoregressive generation"""

        # Tokenize prompt
        prompt_tokens = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        generated_ids = prompt_tokens.input_ids.clone()

        logger.info(f"Generating {max_length} tokens with diffusion guidance...")

        for _ in tqdm(range(max_length), desc="Generating"):
            # Get current embeddings
            current_embeddings = self.model.smollm.get_input_embeddings()(generated_ids)
            current_outputs = self.model.smollm.model(inputs_embeds=current_embeddings)
            current_hiddens = current_outputs.last_hidden_state

            # Add some diffusion guidance to the last hidden state
            last_hidden = current_hiddens[:, -1:, :]  # Last token

            # Quick diffusion refinement (few steps)
            x_t = last_hidden + 0.1 * torch.randn_like(last_hidden)

            for t in range(num_diffusion_steps, 0, -1):
                t_tensor = torch.full((1,), t - 1, device=self.device, dtype=torch.long)
                noise_pred = self.model.predict_noise(x_t, t_tensor)

                # Simple denoising step
                alpha_t = self.model.alphas[t - 1] if t > 1 else torch.tensor(1.0)
                x_t = x_t - 0.01 * noise_pred  # Small denoising step

            # Use refined embedding to predict next token
            refined_logits = self.model.smollm.lm_head(x_t)
            next_token = torch.multinomial(F.softmax(refined_logits.squeeze(1) / 0.8, dim=-1), 1)

            # Append to sequence
            generated_ids = torch.cat([generated_ids, next_token], dim=1)

            # Stop at EOS
            if next_token.item() == self.tokenizer.eos_token_id:
                break

        return self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)

    def generate_interactive(self):
        """Interactive generation session"""
        print("🎯 SmolLM-SEDD Interactive Generator")
        print("=" * 50)
        print("Commands:")
        print("  /quit - Exit")
        print("  /noise <prompt> - Generate from noise (full diffusion)")
        print("  /hybrid <prompt> - Hybrid autoregressive + diffusion")
        print("  /help - Show this help")
        print("=" * 50)

        while True:
            try:
                user_input = input("\n>>> ").strip()

                if user_input.lower() in ["/quit", "/exit", "quit", "exit"]:
                    print("Goodbye! 👋")
                    break

                elif user_input.lower() == "/help":
                    print("\nGeneration Methods:")
                    print("1. Noise method: Pure diffusion denoising from random noise")
                    print("2. Hybrid method: Autoregressive with diffusion guidance")
                    continue

                elif user_input.startswith("/noise "):
                    prompt = user_input[7:]  # Remove '/noise '
                    print(f"\n🔄 Generating from noise for: '{prompt}'")
                    start_time = time.time()
                    result = self.generate_from_noise(prompt, max_length=30, num_inference_steps=50)
                    elapsed = time.time() - start_time
                    print(f"✅ Generated in {elapsed:.1f}s:")
                    print(f"'{result}'")

                elif user_input.startswith("/hybrid "):
                    prompt = user_input[8:]  # Remove '/hybrid '
                    print(f"\n🔄 Hybrid generation for: '{prompt}'")
                    start_time = time.time()
                    result = self.generate_autoregressive_hybrid(prompt, max_length=30)
                    elapsed = time.time() - start_time
                    print(f"✅ Generated in {elapsed:.1f}s:")
                    print(f"'{result}'")

                elif user_input:
                    # Default to hybrid method
                    print(f"\n🔄 Generating (hybrid method): '{user_input}'")
                    start_time = time.time()
                    result = self.generate_autoregressive_hybrid(user_input, max_length=25)
                    elapsed = time.time() - start_time
                    print(f"✅ Generated in {elapsed:.1f}s:")
                    print(f"'{result}'")

            except KeyboardInterrupt:
                print("\nGoodbye! 👋")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
                logger.exception("Generation error")


def main():
    parser = argparse.ArgumentParser(description="Generate text using SmolLM-SEDD")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="/fast/checkpoints/smollm_sedd_demo.pt",
        help="Path to trained checkpoint",
    )
    parser.add_argument(
        "--model", type=str, default="HuggingFaceTB/SmolLM2-135M", help="Base SmolLM model name"
    )
    parser.add_argument("--prompt", type=str, help="Text prompt to generate from")
    parser.add_argument(
        "--method", choices=["noise", "hybrid"], default="hybrid", help="Generation method"
    )
    parser.add_argument("--max-length", type=int, default=50, help="Maximum generation length")
    parser.add_argument("--steps", type=int, default=50, help="Number of diffusion steps")
    parser.add_argument("--interactive", action="store_true", help="Interactive mode")

    args = parser.parse_args()

    # Create generator
    generator = SmolLMSEDDGenerator(args.checkpoint, args.model)

    if args.interactive:
        generator.generate_interactive()
    elif args.prompt:
        print(f"🎯 Generating text for: '{args.prompt}'")
        print(f"📝 Method: {args.method}")

        start_time = time.time()

        if args.method == "noise":
            result = generator.generate_from_noise(
                args.prompt, max_length=args.max_length, num_inference_steps=args.steps
            )
        else:  # hybrid
            result = generator.generate_autoregressive_hybrid(
                args.prompt, max_length=args.max_length
            )

        elapsed = time.time() - start_time

        print(f"\n✅ Generated in {elapsed:.1f}s:")
        print("=" * 60)
        print(result)
        print("=" * 60)
    else:
        print("Use --prompt to generate text or --interactive for interactive mode")
        print(
            "Example: python generate_smollm_sedd.py --prompt 'The future of AI is' --method hybrid"
        )


if __name__ == "__main__":
    main()
