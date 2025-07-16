"""Refactored SEDD model using new base classes and shared components.

This demonstrates the architectural improvements with:
1. Inheritance from BaseDiffusionModel
2. Use of shared transformer components
3. Simplified configuration structure
"""

import logging
from typing import Dict, Optional, Tuple, Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .base import BaseDiffusionModel, NoiseSchedule, TransitionMatrix, SamplingMethod
from .components import (
    EmbeddingLayer,
    TransformerStack,
    create_model_from_config
)
from config.simplified_config import SimplifiedConfig

logger = logging.getLogger(__name__)


class SEDDNoiseSchedule(NoiseSchedule):
    """SEDD-specific noise schedule implementation."""
    
    def __init__(
        self,
        num_steps: int = 1000,
        schedule_type: str = "cosine",
        sigma_min: float = 1e-4,
        sigma_max: float = 20.0
    ):
        super().__init__(num_steps)
        self.schedule_type = schedule_type
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        
        # Precompute schedule
        self.register_buffer('sigmas', self._create_schedule())
    
    def _create_schedule(self) -> Tensor:
        """Create noise schedule based on type."""
        if self.schedule_type == "cosine":
            return self._cosine_schedule()
        elif self.schedule_type == "linear":
            return self._linear_schedule()
        else:
            raise ValueError(f"Unknown schedule type: {self.schedule_type}")
    
    def _cosine_schedule(self) -> Tensor:
        """Cosine noise schedule."""
        steps = torch.arange(self.num_steps + 1)
        alpha_bar = torch.cos((steps / self.num_steps + 0.008) / 1.008 * torch.pi / 2) ** 2
        sigmas = torch.sqrt((1 - alpha_bar) / alpha_bar)
        return torch.clip(sigmas, self.sigma_min, self.sigma_max)
    
    def _linear_schedule(self) -> Tensor:
        """Linear noise schedule."""
        return torch.linspace(self.sigma_min, self.sigma_max, self.num_steps + 1)
    
    def get_rates(self, t: Tensor) -> Dict[str, Tensor]:
        """Get schedule rates at given timesteps."""
        # Convert continuous time to discrete steps
        steps = (t * self.num_steps).long().clamp(0, self.num_steps - 1)
        sigmas = self.sigmas[steps]
        
        return {
            'sigma': sigmas,
            'sigma_squared': sigmas ** 2,
            'log_sigma': torch.log(sigmas)
        }
    
    def add_noise(self, x_0: Tensor, t: Tensor, noise: Optional[Tensor] = None) -> Tensor:
        """Add noise according to SEDD forward process."""
        if noise is None:
            noise = torch.randn_like(x_0.float())
        
        rates = self.get_rates(t)
        sigma = rates['sigma'].view(-1, *[1] * (x_0.dim() - 1))
        
        # For discrete diffusion, we need to handle this differently
        # This is a simplified version - full SEDD uses transition matrices
        return x_0 + sigma * noise


class SEDDTransitionMatrix(TransitionMatrix):
    """SEDD-specific transition matrix for discrete diffusion."""
    
    def __init__(
        self,
        vocab_size: int,
        absorbing_state: int = 0,
        graph_type: str = "uniform"
    ):
        super().__init__(vocab_size)
        self.absorbing_state = absorbing_state
        self.graph_type = graph_type
        
        # Create base transition matrix
        self.register_buffer('base_matrix', self._create_base_matrix())
    
    def _create_base_matrix(self) -> Tensor:
        """Create the base transition matrix."""
        if self.graph_type == "uniform":
            # Uniform transitions (absorbing state gets extra probability)
            matrix = torch.ones(self.vocab_size, self.vocab_size)
            matrix[self.absorbing_state, :] = 0
            matrix[self.absorbing_state, self.absorbing_state] = self.vocab_size
            return matrix / matrix.sum(dim=-1, keepdim=True)
        else:
            raise ValueError(f"Unknown graph type: {self.graph_type}")
    
    def get_transition_probs(self, t: Tensor) -> Tensor:
        """Get transition probabilities at given timesteps."""
        batch_size = t.shape[0]
        
        # Scale transition matrix by time (simplified)
        # In full SEDD, this would be more complex
        scale = torch.sigmoid(t.view(batch_size, 1, 1))
        
        # Interpolate between identity and base matrix
        identity = torch.eye(self.vocab_size, device=t.device, dtype=t.dtype)
        probs = scale * self.base_matrix + (1 - scale) * identity
        
        return probs.expand(batch_size, -1, -1)
    
    def sample_transition(self, x: Tensor, t: Tensor) -> Tensor:
        """Sample next state given current state and timestep."""
        probs = self.get_transition_probs(t)  # [batch, vocab, vocab]
        
        # Gather probabilities for current states
        batch_size, seq_len = x.shape
        x_flat = x.view(-1)  # [batch * seq_len]
        
        # Get transition probabilities for each token
        token_probs = probs.view(-1, self.vocab_size)[
            torch.arange(batch_size * seq_len, device=x.device),
            x_flat
        ]  # [batch * seq_len, vocab_size]
        
        # Sample next tokens
        next_tokens = torch.multinomial(token_probs, 1).view(batch_size, seq_len)
        
        return next_tokens


class SEDDTweedieMethod(SamplingMethod):
    """Tweedie-based sampling for SEDD."""
    
    def __init__(self, vocab_size: int, temperature: float = 1.0):
        self.vocab_size = vocab_size
        self.temperature = temperature
    
    def sample_step(
        self,
        model: 'RefactoredSEDDModel',
        x_t: Tensor,
        t: int,
        **kwargs
    ) -> Tensor:
        """Perform one Tweedie sampling step."""
        time_tensor = torch.full((x_t.shape[0],), t / model.noise_schedule.num_steps, device=x_t.device)
        
        # Get model prediction
        with torch.no_grad():
            logits = model.score_network(x_t, time_tensor)
        
        # Apply temperature
        if self.temperature != 1.0:
            logits = logits / self.temperature
        
        # Sample from logits
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs.view(-1, self.vocab_size), 1).view(x_t.shape)


class RefactoredSEDDModel(BaseDiffusionModel):
    """Refactored SEDD model using new architecture."""
    
    def __init__(self, config: SimplifiedConfig):
        super().__init__(config.dict())
        
        self.vocab_size = config.model.vocab_size
        self.embed_dim = config.model.embed_dim or 768
        self.num_layers = config.model.num_layers or 12
        self.num_heads = config.model.num_heads or 12
        
        # Components using shared architecture
        self.embeddings = EmbeddingLayer(
            vocab_size=self.vocab_size,
            embed_dim=self.embed_dim,
            dropout=config.model.dropout
        )
        
        self.transformer = TransformerStack(
            num_layers=self.num_layers,
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            dropout=config.model.dropout,
            use_flash_attention=config.model.use_flash_attention,
            use_rotary=config.model.use_rotary
        )
        
        self.output_projection = nn.Linear(self.embed_dim, self.vocab_size)
        
        # SEDD-specific components
        self.noise_schedule = SEDDNoiseSchedule(
            num_steps=1000,
            schedule_type="cosine"
        )
        
        self.transition_matrix = SEDDTransitionMatrix(
            vocab_size=self.vocab_size,
            absorbing_state=0,
            graph_type="uniform"
        )
        
        # Time embedding for continuous time conditioning
        self.time_embedding = nn.Sequential(
            nn.Linear(1, self.embed_dim),
            nn.SiLU(),
            nn.Linear(self.embed_dim, self.embed_dim)
        )
        
        # Loss function
        self.loss_fn = nn.CrossEntropyLoss()
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def score_network(self, x: Tensor, t: Tensor) -> Tensor:
        """Score network that predicts clean data from noisy input."""
        # Embed tokens
        h = self.embeddings(x)
        
        # Add time conditioning
        time_emb = self.time_embedding(t.unsqueeze(-1))  # [batch, embed_dim]
        h = h + time_emb.unsqueeze(1)  # Broadcast to [batch, seq_len, embed_dim]
        
        # Transform through layers
        h = self.transformer(h, is_causal=True)
        
        # Project to vocabulary
        return self.output_projection(h)
    
    def add_noise(self, x: Tensor, t: Tensor) -> Tensor:
        """Add noise using transition matrix."""
        return self.transition_matrix.sample_transition(x, t)
    
    def denoise(self, x: Tensor, t: Tensor, **kwargs) -> Tensor:
        """Denoise data using score network."""
        return self.score_network(x, t)
    
    def sample(self, shape: Tuple[int, ...], **kwargs) -> Tensor:
        """Generate samples using Tweedie method."""
        num_steps = kwargs.get('num_steps', 100)
        temperature = kwargs.get('temperature', 1.0)
        
        sampler = SEDDTweedieMethod(self.vocab_size, temperature)
        return sampler.sample(self, shape, num_steps, **kwargs)
    
    def loss(self, x: Tensor, **kwargs) -> Tensor:
        """Compute SEDD score entropy loss."""
        batch_size, seq_len = x.shape
        
        # Sample random timesteps
        t = torch.rand(batch_size, device=x.device)
        
        # Add noise
        x_noisy = self.add_noise(x, t)
        
        # Predict clean data
        logits = self.score_network(x_noisy, t)
        
        # Compute cross-entropy loss
        return self.loss_fn(logits.view(-1, self.vocab_size), x.view(-1))
    
    def configure_optimizers(self) -> Dict[str, Any]:
        """Configure optimizers with sensible defaults."""
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.config.get('training.learning_rate', 1e-3),
            weight_decay=self.config.get('training.weight_decay', 0.01),
            betas=(0.9, 0.95)
        )
        
        # Learning rate scheduler
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.config.get('training.max_steps', 100000),
            eta_min=1e-6
        )
        
        return {
            'optimizer': optimizer,
            'scheduler': scheduler
        }


def create_sedd_model(config: SimplifiedConfig) -> RefactoredSEDDModel:
    """Factory function to create SEDD model from simplified config."""
    return RefactoredSEDDModel(config)


# Example usage
if __name__ == "__main__":
    from config.simplified_config import SimplifiedConfig
    
    # Create model with research preset
    config = SimplifiedConfig.from_preset('research')
    model = create_sedd_model(config)
    
    print(f"Created SEDD model with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Test forward pass
    batch_size, seq_len = 4, 32
    x = torch.randint(0, config.model.vocab_size, (batch_size, seq_len))
    
    loss = model.loss(x)
    print(f"Loss: {loss.item():.4f}")
    
    # Test sampling
    samples = model.sample((batch_size, seq_len), num_steps=50)
    print(f"Generated samples shape: {samples.shape}")