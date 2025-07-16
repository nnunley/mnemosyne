"""Base classes and interfaces for diffusion models.

This module provides abstract base classes and protocols that define
the common interface for all diffusion models in the project.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple, Protocol, runtime_checkable
import torch
from torch import nn, Tensor


@runtime_checkable
class DiffusionModel(Protocol):
    """Protocol defining the interface for all diffusion models."""
    
    def add_noise(self, x: Tensor, t: Tensor) -> Tensor:
        """Add noise to clean data according to the diffusion schedule.
        
        Args:
            x: Clean data tensor [batch, ...]
            t: Timestep tensor [batch]
            
        Returns:
            Noised data tensor with same shape as x
        """
        ...
    
    def denoise(self, x: Tensor, t: Tensor, **kwargs) -> Tensor:
        """Denoise data at given timestep.
        
        Args:
            x: Noisy data tensor [batch, ...]
            t: Timestep tensor [batch]
            **kwargs: Additional model-specific arguments
            
        Returns:
            Denoised data tensor with same shape as x
        """
        ...
    
    def sample(self, shape: Tuple[int, ...], **kwargs) -> Tensor:
        """Generate samples from the model.
        
        Args:
            shape: Shape of samples to generate
            **kwargs: Sampling-specific arguments (steps, temperature, etc.)
            
        Returns:
            Generated samples tensor
        """
        ...


class BaseDiffusionModel(nn.Module, ABC):
    """Abstract base class for diffusion models with common functionality."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self._device = None
        self._dtype = None
    
    @property
    def device(self) -> torch.device:
        """Get the device of the model."""
        if self._device is None:
            self._device = next(self.parameters()).device
        return self._device
    
    @property
    def dtype(self) -> torch.dtype:
        """Get the dtype of the model."""
        if self._dtype is None:
            self._dtype = next(self.parameters()).dtype
        return self._dtype
    
    @abstractmethod
    def add_noise(self, x: Tensor, t: Tensor) -> Tensor:
        """Add noise to clean data according to the diffusion schedule."""
        pass
    
    @abstractmethod
    def denoise(self, x: Tensor, t: Tensor, **kwargs) -> Tensor:
        """Denoise data at given timestep."""
        pass
    
    @abstractmethod
    def sample(self, shape: Tuple[int, ...], **kwargs) -> Tensor:
        """Generate samples from the model."""
        pass
    
    @abstractmethod
    def loss(self, x: Tensor, **kwargs) -> Tensor:
        """Compute training loss for the model.
        
        Args:
            x: Input data tensor
            **kwargs: Model-specific loss arguments
            
        Returns:
            Scalar loss tensor
        """
        pass
    
    def configure_optimizers(self) -> Dict[str, Any]:
        """Configure optimizers and schedulers for training.
        
        Returns:
            Dictionary with 'optimizer' and optional 'scheduler' keys
        """
        # Default implementation - models can override
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.config.get('learning_rate', 1e-4),
            weight_decay=self.config.get('weight_decay', 0.01)
        )
        return {'optimizer': optimizer}
    
    def on_train_start(self):
        """Hook called at the beginning of training."""
        pass
    
    def on_train_end(self):
        """Hook called at the end of training."""
        pass
    
    def on_validation_start(self):
        """Hook called at the beginning of validation."""
        pass
    
    def on_validation_end(self):
        """Hook called at the end of validation."""
        pass


class DiscreteDistribution(nn.Module, ABC):
    """Base class for discrete probability distributions used in diffusion models."""
    
    @abstractmethod
    def sample(self, logits: Tensor, temperature: float = 1.0) -> Tensor:
        """Sample from the distribution.
        
        Args:
            logits: Unnormalized log probabilities [batch, ..., vocab_size]
            temperature: Sampling temperature
            
        Returns:
            Sampled indices tensor
        """
        pass
    
    @abstractmethod
    def log_prob(self, x: Tensor, logits: Tensor) -> Tensor:
        """Compute log probability of samples.
        
        Args:
            x: Sample indices [batch, ...]
            logits: Unnormalized log probabilities [batch, ..., vocab_size]
            
        Returns:
            Log probabilities [batch, ...]
        """
        pass


class NoiseSchedule(nn.Module, ABC):
    """Abstract base class for noise schedules."""
    
    def __init__(self, num_steps: int):
        super().__init__()
        self.num_steps = num_steps
    
    @abstractmethod
    def get_rates(self, t: Tensor) -> Dict[str, Tensor]:
        """Get noise schedule rates at given timesteps.
        
        Args:
            t: Timestep tensor [batch]
            
        Returns:
            Dictionary with schedule parameters (e.g., beta, alpha, sigma)
        """
        pass
    
    @abstractmethod
    def add_noise(self, x_0: Tensor, t: Tensor, noise: Optional[Tensor] = None) -> Tensor:
        """Add noise to clean data according to schedule.
        
        Args:
            x_0: Clean data
            t: Timesteps
            noise: Optional pre-generated noise
            
        Returns:
            Noised data
        """
        pass


class TransitionMatrix(nn.Module, ABC):
    """Base class for discrete diffusion transition matrices."""
    
    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size
    
    @abstractmethod
    def get_transition_probs(self, t: Tensor) -> Tensor:
        """Get transition probabilities at given timesteps.
        
        Args:
            t: Timestep tensor [batch]
            
        Returns:
            Transition probability matrix [batch, vocab_size, vocab_size]
        """
        pass
    
    @abstractmethod
    def sample_transition(self, x: Tensor, t: Tensor) -> Tensor:
        """Sample next state given current state and timestep.
        
        Args:
            x: Current state indices [batch, seq_len]
            t: Timestep tensor [batch]
            
        Returns:
            Next state indices [batch, seq_len]
        """
        pass


class SamplingMethod(ABC):
    """Abstract base class for sampling methods."""
    
    @abstractmethod
    def sample_step(
        self,
        model: DiffusionModel,
        x_t: Tensor,
        t: int,
        **kwargs
    ) -> Tensor:
        """Perform one sampling step.
        
        Args:
            model: The diffusion model
            x_t: Current noisy sample
            t: Current timestep
            **kwargs: Method-specific arguments
            
        Returns:
            Updated sample x_{t-1}
        """
        pass
    
    def sample(
        self,
        model: DiffusionModel,
        shape: Tuple[int, ...],
        num_steps: int,
        **kwargs
    ) -> Tensor:
        """Generate samples using this method.
        
        Args:
            model: The diffusion model
            shape: Shape of samples to generate
            num_steps: Number of denoising steps
            **kwargs: Method-specific arguments
            
        Returns:
            Generated samples
        """
        # Initialize from noise
        x = torch.randn(shape, device=model.device, dtype=model.dtype)
        
        # Denoise step by step
        for t in reversed(range(num_steps)):
            x = self.sample_step(model, x, t, **kwargs)
        
        return x