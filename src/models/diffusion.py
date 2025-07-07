"""
Minimal diffusion components for Mercury model.
Supports linear and cosine noise schedules.
"""

import math
from typing import Tuple

import torch


class NoiseSchedule:
    """
    Noise schedule implementation for diffusion process.
    Supports linear and cosine schedules.
    """

    def __init__(
        self, 
        timesteps: int = 1000, 
        schedule_type: str = "linear",
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ):
        """
        Initialize noise schedule.

        Args:
            timesteps: Number of diffusion timesteps
            schedule_type: Type of schedule ("linear" or "cosine")
            beta_start: Starting beta value
            beta_end: Ending beta value
        """
        self.timesteps = timesteps
        self.schedule_type = schedule_type
        self.beta_start = beta_start
        self.beta_end = beta_end

        # Initialize schedules
        self._betas = None
        self._alphas = None
        self._alpha_bar = None
        self._setup_schedules()

    def _setup_schedules(self):
        """Setup beta, alpha, and alpha_bar schedules."""
        if self.schedule_type == "linear":
            # Linear schedule using provided beta values
            self._betas = torch.linspace(self.beta_start, self.beta_end, self.timesteps)
        elif self.schedule_type == "cosine":
            # Cosine schedule as described in "Improved Denoising Diffusion
            # Probabilistic Models"
            self._betas = self._cosine_beta_schedule()
        else:
            raise NotImplementedError(
                f"Schedule type {self.schedule_type} not implemented"
            )

        # alpha_t = 1 - beta_t
        self._alphas = 1.0 - self._betas

        # alpha_bar_t = prod(alpha_s) for s = 1 to t
        self._alpha_bar = torch.cumprod(self._alphas, dim=0)

    def _cosine_beta_schedule(self, s: float = 0.008) -> torch.Tensor:
        """
        Create cosine beta schedule as described in
        "Improved Denoising Diffusion Probabilistic Models".

        Args:
            s: Small offset to prevent beta from being too small near t=0

        Returns:
            Beta schedule tensor
        """
        steps = self.timesteps + 1
        x = torch.linspace(0, self.timesteps, steps)
        alphas_cumprod = (
            torch.cos(((x / self.timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        )
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0, 0.999)

    def get_betas(self) -> torch.Tensor:
        """Get beta schedule."""
        return self._betas

    def get_alphas(self) -> torch.Tensor:
        """Get alpha schedule."""
        return self._alphas

    def get_alpha_bar(self) -> torch.Tensor:
        """Get alpha_bar schedule."""
        return self._alpha_bar

    def forward_diffusion(
        self, x0: torch.Tensor, t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply forward diffusion process q(x_t | x_0).

        Args:
            x0: Clean data at timestep 0
            t: Timestep(s) to diffuse to

        Returns:
            Tuple of (x_t, noise) where x_t is noisy data and noise is the added noise
        """
        # Sample noise
        noise = torch.randn_like(x0)

        # Get alpha_bar for timestep t
        alpha_bar_t = self._alpha_bar[t]

        # Reshape for broadcasting if needed
        if x0.dim() > 1:
            alpha_bar_t = alpha_bar_t.view(-1, *([1] * (x0.dim() - 1)))

        # Apply forward diffusion:
        # x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise
        sqrt_alpha_bar_t = torch.sqrt(alpha_bar_t)
        sqrt_one_minus_alpha_bar_t = torch.sqrt(1 - alpha_bar_t)

        x_t = sqrt_alpha_bar_t * x0 + sqrt_one_minus_alpha_bar_t * noise

        return x_t, noise
