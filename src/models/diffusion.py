"""
Minimal diffusion components for Mercury model.
Supports linear and cosine noise schedules, plus discrete transition matrices for SEDD.
"""

import math
from typing import Optional, Tuple, Union

import torch


class NoiseSchedule:
    """
    Noise schedule implementation for diffusion process.
    Supports linear and cosine schedules, plus discrete transition matrices for SEDD.
    """

    def __init__(
        self,
        timesteps: int = 1000,
        schedule_type: str = "linear",
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        vocab_size: Optional[int] = None,
    ):
        """
        Initialize noise schedule.

        Args:
            timesteps: Number of diffusion timesteps
            schedule_type: Type of schedule ("linear", "cosine", "uniform", "absorb")
            beta_start: Starting beta value
            beta_end: Ending beta value
            vocab_size: Vocabulary size for discrete transition matrices
        """
        self.timesteps = timesteps
        self.schedule_type = schedule_type
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.vocab_size = vocab_size

        # Initialize schedules
        self._betas = None
        self._alphas = None
        self._alpha_bar = None
        self._Q_matrix = None
        self._sigma_schedule = None
        self._setup_schedules()

    def _setup_schedules(self):
        """Setup beta, alpha, and alpha_bar schedules."""
        if self.schedule_type in ["linear", "cosine"]:
            # Continuous schedules
            if self.schedule_type == "linear":
                # Linear schedule using provided beta values
                self._betas = torch.linspace(self.beta_start, self.beta_end, self.timesteps)
            elif self.schedule_type == "cosine":
                # Cosine schedule as described in "Improved Denoising Diffusion
                # Probabilistic Models"
                self._betas = self._cosine_beta_schedule()

            # alpha_t = 1 - beta_t
            self._alphas = 1.0 - self._betas

            # alpha_bar_t = prod(alpha_s) for s = 1 to t
            self._alpha_bar = torch.cumprod(self._alphas, dim=0)

        elif self.schedule_type in ["uniform", "absorb"]:
            # Discrete transition matrices for SEDD
            if self.vocab_size is None:
                raise ValueError("vocab_size required for discrete schedules")

            self._Q_matrix = self._create_transition_matrix()
            self._sigma_schedule = self._create_sigma_schedule()

        else:
            raise NotImplementedError(f"Schedule type {self.schedule_type} not implemented")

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
        alphas_cumprod = torch.cos(((x / self.timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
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

    def _create_transition_matrix(self) -> torch.Tensor:
        """
        Create discrete transition matrix Q for SEDD.

        Returns:
            Transition matrix Q of shape (vocab_size, vocab_size)
        """
        V = self.vocab_size
        Q = torch.zeros(V, V)

        if self.schedule_type == "uniform":
            # Q_uniform: fully connected graph
            # Q[i,j] = 1/(N-1) if i≠j else -1
            for i in range(V):
                for j in range(V):
                    if i != j:
                        Q[i, j] = 1.0 / (V - 1)
                    else:
                        Q[i, j] = -1.0

        elif self.schedule_type == "absorb":
            # Q_absorb: MASK absorbing state (assume MASK is last token)
            # Q[i,j] = -1 if i=j<N else 1 if j=N-1 else 0
            mask_idx = V - 1  # MASK token is last
            for i in range(V):
                for j in range(V):
                    if i == j and i < mask_idx:
                        Q[i, j] = -1.0
                    elif j == mask_idx and i != mask_idx:
                        Q[i, j] = 1.0
                    else:
                        Q[i, j] = 0.0

        return Q

    def _create_sigma_schedule(self) -> torch.Tensor:
        """
        Create sigma(t) schedule for discrete diffusion.
        Using linear schedule similar to continuous case.

        Returns:
            Sigma schedule tensor of length timesteps
        """
        # Linear schedule from 0 to some maximum value
        sigma_max = 10.0  # Adjust based on experiments
        return torch.linspace(0.0, sigma_max, self.timesteps)

    def get_transition_matrix(self) -> torch.Tensor:
        """Get transition matrix Q."""
        if self._Q_matrix is None:
            raise ValueError("Transition matrix not available for continuous schedules")
        return self._Q_matrix

    def get_sigma_schedule(self) -> torch.Tensor:
        """Get sigma schedule."""
        if self._sigma_schedule is None:
            raise ValueError("Sigma schedule not available for continuous schedules")
        return self._sigma_schedule

    def compute_transition_probs(self, t: torch.Tensor) -> torch.Tensor:
        """
        Compute exp(σ(t) * Q) efficiently.

        Args:
            t: Timestep(s)

        Returns:
            Transition probabilities exp(σ(t) * Q)
        """
        if self._Q_matrix is None or self._sigma_schedule is None:
            raise ValueError("Discrete schedules not available")

        sigma_t = self._sigma_schedule[t]
        V = self.vocab_size

        if self.schedule_type == "uniform":
            # Closed form solution for Q_uniform
            # exp(tQ)_ij = (1 + (N-1)e^(-Nt))/N if i=j else (1 - e^(-Nt))/N
            exp_neg_Vt = torch.exp(-V * sigma_t)

            # Reshape for broadcasting if needed
            if sigma_t.dim() > 0:
                exp_neg_Vt = exp_neg_Vt.view(-1, 1, 1)

            exp_tQ = torch.zeros(sigma_t.shape + (V, V))

            # Diagonal elements
            diag_val = (1 + (V - 1) * exp_neg_Vt) / V
            for i in range(V):
                exp_tQ[..., i, i] = diag_val.squeeze() if sigma_t.dim() > 0 else diag_val

            # Off-diagonal elements
            off_diag_val = (1 - exp_neg_Vt) / V
            for i in range(V):
                for j in range(V):
                    if i != j:
                        exp_tQ[..., i, j] = (
                            off_diag_val.squeeze() if sigma_t.dim() > 0 else off_diag_val
                        )

            return exp_tQ

        elif self.schedule_type == "absorb":
            # For absorbing state, use sparse computation
            # This is more complex - implement basic matrix exponential for now
            scaled_Q = (
                sigma_t.view(-1, 1, 1) * self._Q_matrix
                if sigma_t.dim() > 0
                else sigma_t * self._Q_matrix
            )
            return torch.matrix_exp(scaled_Q)

        else:
            raise NotImplementedError(
                f"Transition computation not implemented for {self.schedule_type}"
            )

    def discrete_forward_diffusion(self, x0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Apply discrete forward diffusion process q(x_t | x_0).

        Args:
            x0: Clean token indices at timestep 0 (shape: batch_size, seq_len)
            t: Timestep(s) to diffuse to

        Returns:
            Noisy token indices x_t
        """
        if self._Q_matrix is None:
            raise ValueError("Discrete forward diffusion requires discrete schedule")

        batch_size, seq_len = x0.shape

        # Get transition probabilities
        trans_probs = self.compute_transition_probs(t)  # (batch_size, V, V) or (V, V)

        # Sample noisy tokens
        x_t = torch.zeros_like(x0)

        for b in range(batch_size):
            for i in range(seq_len):
                # Original token
                orig_token = x0[b, i]

                # Get transition probabilities from original token
                if trans_probs.dim() == 3:  # batched
                    probs = trans_probs[b, orig_token, :]
                else:  # single timestep
                    probs = trans_probs[orig_token, :]

                # Sample new token
                x_t[b, i] = torch.multinomial(probs, 1).item()

        return x_t
