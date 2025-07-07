"""
Mercury main diffusion model class.
Combines NoiseSchedule and Transformer for diffusion-based language generation.
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .diffusion import NoiseSchedule
from .transformer import MercuryTransformer


class MercuryModel(nn.Module):
    """
    Main Mercury diffusion language model.
    Combines noise scheduling with transformer architecture for parallel generation.
    """

    def __init__(
        self,
        vocab_size: int = 32000,
        d_model: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        max_seq_len: int = 1024,
        timesteps: int = 1000,
        schedule_type: str = "cosine",
        dropout: float = 0.1,
    ):
        """
        Initialize Mercury diffusion model.

        Args:
            vocab_size: Vocabulary size
            d_model: Model dimension
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            max_seq_len: Maximum sequence length
            timesteps: Number of diffusion timesteps
            schedule_type: Noise schedule type ("linear" or "cosine")
            dropout: Dropout probability
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.max_seq_len = max_seq_len
        self.timesteps = timesteps
        self.schedule_type = schedule_type

        # Noise schedule for diffusion process
        self.noise_schedule = NoiseSchedule(
            timesteps=timesteps, schedule_type=schedule_type
        )

        # Transformer backbone
        self.transformer = MercuryTransformer(
            vocab_size=vocab_size,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            max_seq_len=max_seq_len,
            dropout=dropout,
        )

    def forward(
        self, input_ids: torch.Tensor, timesteps: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass for denoising.

        Args:
            input_ids: Noisy token IDs of shape (batch_size, seq_len)
            timesteps: Diffusion timesteps of shape (batch_size,)

        Returns:
            Predicted clean logits of shape (batch_size, seq_len, vocab_size)
        """
        return self.transformer(input_ids, timesteps=timesteps)

    def add_noise(
        self, clean_text: torch.Tensor, timesteps: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Add noise to clean text using forward diffusion.

        Args:
            clean_text: Clean token IDs of shape (batch_size, seq_len)
            timesteps: Diffusion timesteps of shape (batch_size,)

        Returns:
            Tuple of (noisy_text, noise) where both have same shape as clean_text
        """
        # Convert tokens to continuous space for diffusion
        # Simple approach: use token embeddings
        clean_embeddings = self.transformer.token_embeddings(clean_text)

        # Apply forward diffusion to embeddings
        noisy_embeddings, noise = self.noise_schedule.forward_diffusion(
            clean_embeddings, timesteps
        )

        # Convert back to discrete tokens (simple approach)
        # In practice, this is more complex - for now, use embedding similarity
        with torch.no_grad():
            # Compute similarity to all token embeddings
            all_embeddings = self.transformer.token_embeddings.weight  # (vocab, d_model)
            similarities = torch.matmul(
                noisy_embeddings, all_embeddings.t()
            )  # (batch, seq_len, vocab)
            noisy_text = torch.argmax(similarities, dim=-1)

        return noisy_text, noise

    def training_step(self, clean_text: torch.Tensor) -> torch.Tensor:
        """
        Single training step with denoising loss.

        Args:
            clean_text: Clean token IDs of shape (batch_size, seq_len)

        Returns:
            Denoising loss (scalar tensor)
        """
        batch_size = clean_text.shape[0]
        device = clean_text.device

        # Sample random timesteps
        timesteps = torch.randint(
            0, self.timesteps, (batch_size,), device=device, dtype=torch.long
        )

        # Add noise to clean text
        noisy_text, _ = self.add_noise(clean_text, timesteps)

        # Predict clean text from noisy text
        predicted_logits = self(noisy_text, timesteps)

        # Compute cross-entropy loss
        loss = F.cross_entropy(
            predicted_logits.view(-1, self.vocab_size), clean_text.view(-1)
        )

        return loss

    def sample(
        self,
        batch_size: int,
        seq_len: int,
        num_steps: int = 50,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """
        Generate samples using diffusion sampling.

        Args:
            batch_size: Number of samples to generate
            seq_len: Sequence length
            num_steps: Number of denoising steps
            temperature: Sampling temperature

        Returns:
            Generated token IDs of shape (batch_size, seq_len)
        """
        device = next(self.parameters()).device

        # Start from random noise (random tokens)
        current_tokens = torch.randint(
            0, self.vocab_size, (batch_size, seq_len), device=device
        )

        # Denoising schedule
        step_size = self.timesteps // num_steps
        timesteps_to_sample = list(range(self.timesteps - 1, 0, -step_size))

        for i, t in enumerate(timesteps_to_sample):
            # Current timestep tensor
            timestep_tensor = torch.full(
                (batch_size,), t, device=device, dtype=torch.long
            )

            # Predict clean text
            with torch.no_grad():
                predicted_logits = self(current_tokens, timestep_tensor)

                # Apply temperature
                if temperature != 1.0:
                    predicted_logits = predicted_logits / temperature

                # Sample from predicted distribution
                probs = F.softmax(predicted_logits, dim=-1)
                current_tokens = torch.multinomial(
                    probs.view(-1, self.vocab_size), num_samples=1
                ).view(batch_size, seq_len)

        return current_tokens

    def to(self, device):
        """Override to method to ensure noise schedule tensors are moved."""
        super().to(device)
        # Move noise schedule tensors to the same device
        if hasattr(self.noise_schedule, "_betas"):
            self.noise_schedule._betas = self.noise_schedule._betas.to(device)
            self.noise_schedule._alphas = self.noise_schedule._alphas.to(device)
            self.noise_schedule._alpha_bar = self.noise_schedule._alpha_bar.to(device)
        return self