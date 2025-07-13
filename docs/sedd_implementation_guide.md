# SEDD Implementation Guide: Mercury Integration

## Overview

This guide provides detailed implementation steps for integrating the official SEDD (Score Entropy Discrete Diffusion) methodology into our Mercury-based diffusion model. Based on the analysis of the official repository, this guide focuses on mathematical correctness and practical implementation details.

## Phase 1: Core Mathematical Components

### 1.1 Noise Schedule Implementation

**File**: `src/models/noise_schedule.py`

```python
import torch
import torch.nn as nn
import abc

class NoiseSchedule(abc.ABC, nn.Module):
    """Base class for SEDD noise schedules."""

    def forward(self, t):
        """Return (sigma, dsigma) for time t."""
        return self.total_noise(t), self.rate_noise(t)

    @abc.abstractmethod
    def rate_noise(self, t):
        """Rate of change of noise g(t)."""
        pass

    @abc.abstractmethod
    def total_noise(self, t):
        """Total noise ∫₀ᵗ g(s)ds."""
        pass

class LogLinearNoise(NoiseSchedule):
    """Log-linear noise schedule for absorbing diffusion."""

    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def rate_noise(self, t):
        return (1 - self.eps) / (1 - (1 - self.eps) * t)

    def total_noise(self, t):
        return -torch.log1p(-(1 - self.eps) * t)

class GeometricNoise(NoiseSchedule):
    """Geometric noise schedule for uniform diffusion."""

    def __init__(self, sigma_min=1e-3, sigma_max=1):
        super().__init__()
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

    def rate_noise(self, t):
        return (self.sigma_min ** (1 - t) * self.sigma_max ** t *
                (self.sigma_max.log() - self.sigma_min.log()))

    def total_noise(self, t):
        return self.sigma_min ** (1 - t) * self.sigma_max ** t
```

### 1.2 Graph-based Transition Matrices

**File**: `src/models/sedd_graph.py`

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import abc
from typing import Tuple

class SEDDGraph(abc.ABC):
    """Base class for SEDD transition graphs."""

    @property
    @abc.abstractmethod
    def dim(self):
        """Vocabulary size (including absorbing state if applicable)."""
        pass

    @property
    @abc.abstractmethod
    def absorb(self):
        """Whether the graph has an absorbing state."""
        pass

    @abc.abstractmethod
    def rate(self, i):
        """Rate matrix Q for transition from state i."""
        pass

    @abc.abstractmethod
    def transition(self, i, sigma):
        """Transition matrix exp(sigma * Q) from state i."""
        pass

    @abc.abstractmethod
    def score_entropy(self, score, sigma, x, x0):
        """Score entropy loss function."""
        pass

    @abc.abstractmethod
    def staggered_score(self, score, dsigma):
        """Staggered score for discrete Tweedie sampling."""
        pass

class UniformGraph(SEDDGraph):
    """Uniform transition graph."""

    def __init__(self, vocab_size):
        self.vocab_size = vocab_size

    @property
    def dim(self):
        return self.vocab_size

    @property
    def absorb(self):
        return False

    def rate(self, i):
        """Rate matrix for uniform transitions."""
        # Q[j,i] = 1/(d-1) for j≠i, Q[i,i] = -1
        edge = torch.ones(*i.shape, self.dim, device=i.device) / self.dim
        edge = edge.scatter(-1, i[..., None], -(self.dim - 1) / self.dim)
        return edge

    def transition(self, i, sigma):
        """Closed-form transition matrix for uniform."""
        # exp(sigma*Q)[j,i] = 1/d + ((d-1)/d) * exp(-sigma) for j=i
        #                   = 1/d * (1 - exp(-sigma)) for j≠i
        exp_neg_sigma = (-sigma[..., None]).exp()

        # Off-diagonal: (1 - exp(-sigma))/d
        trans = torch.ones(*i.shape, self.dim, device=i.device) * (1 - exp_neg_sigma) / self.dim

        # Diagonal: 1/d + ((d-1)/d) * exp(-sigma)
        diag_val = 1/self.dim + ((self.dim - 1)/self.dim) * exp_neg_sigma
        trans = trans.scatter(-1, i[..., None], diag_val)

        return trans

    def score_entropy(self, score, sigma, x, x0):
        """Score entropy loss for uniform graph."""
        esigm1 = torch.where(
            sigma < 0.5,
            torch.expm1(sigma),
            torch.exp(sigma) - 1
        )
        ratio = 1 - self.dim / (esigm1 + self.dim)

        # Negative term
        neg_term = score.mean(dim=-1) - torch.gather(score, -1, x[..., None]).squeeze(-1) / self.dim
        neg_term = torch.where(
            x == x0,
            ratio * neg_term,
            torch.gather(score, -1, x0[..., None]).squeeze(-1) / esigm1 + neg_term
        )

        # Positive term
        sexp = score.exp()
        pos_term = sexp.mean(dim=-1) - torch.gather(sexp, -1, x[..., None]).squeeze(-1) / self.dim

        # Constant term
        const = torch.where(
            x == x0,
            (self.dim - 1) / self.dim * ratio * (ratio.log() - 1),
            ((-ratio.log() - 1) / ratio - (self.dim - 2)) / self.dim
        )

        return pos_term - neg_term + const

    def staggered_score(self, score, dsigma):
        """Staggered score for uniform graph."""
        epow = (-dsigma).exp()[..., None]
        return ((epow - 1) / (self.dim * epow)) * score.sum(dim=-1, keepdim=True) + score / epow

class AbsorbingGraph(SEDDGraph):
    """Absorbing transition graph with mask token."""

    def __init__(self, vocab_size):
        self.vocab_size = vocab_size
        self.mask_idx = vocab_size  # Last token is mask

    @property
    def dim(self):
        return self.vocab_size + 1  # +1 for mask token

    @property
    def absorb(self):
        return True

    def rate(self, i):
        """Rate matrix for absorbing transitions."""
        # Q[mask,j] = 1 for j≠mask, Q[j,j] = -1 for j≠mask
        return (F.one_hot(self.mask_idx * torch.ones_like(i), num_classes=self.dim) -
                F.one_hot(i, num_classes=self.dim))

    def transition(self, i, sigma):
        """Transition matrix for absorbing graph."""
        # From non-mask: prob exp(-sigma) stay, prob (1-exp(-sigma)) go to mask
        # From mask: prob 1 stay in mask
        sigma_expanded = sigma[..., None] if sigma.dim() > 0 else sigma

        edge = (-sigma_expanded).exp() * F.one_hot(i, num_classes=self.dim)
        edge += torch.where(
            i == self.mask_idx,
            1 - (-sigma_expanded).exp(),
            0
        )[..., None]
        return edge

    def score_entropy(self, score, sigma, x, x0):
        """Score entropy loss for absorbing graph."""
        # Only compute for tokens that are in mask state
        rel_ind = x == self.mask_idx
        if not rel_ind.any():
            return torch.zeros_like(x, dtype=torch.float)

        esigm1 = torch.where(
            sigma < 0.5,
            torch.expm1(sigma),
            torch.exp(sigma) - 1
        )

        ratio = 1 / esigm1.expand_as(x)[rel_ind]
        other_ind = x0[rel_ind]

        # Negative term
        neg_term = ratio * torch.gather(score[rel_ind], -1, other_ind[..., None]).squeeze(-1)

        # Positive term
        pos_term = score[rel_ind][:, :-1].exp().sum(dim=-1)

        # Constant term
        const = ratio * (ratio.log() - 1)

        entropy = torch.zeros(*x.shape, device=x.device)
        entropy[rel_ind] = pos_term - neg_term + const
        return entropy

    def staggered_score(self, score, dsigma):
        """Staggered score for absorbing graph."""
        score = score.clone()
        extra_const = (1 - dsigma.exp()) * score.sum(dim=-1)
        score *= dsigma.exp()[..., None]
        score[..., -1] += extra_const
        return score
```

### 1.3 SEDD Loss Function

**File**: `src/models/sedd_loss.py`

```python
import torch
import torch.nn as nn
from typing import Tuple

class SEDDLoss(nn.Module):
    """Score entropy discrete diffusion loss."""

    def __init__(self, graph, noise_schedule, sampling_eps=1e-3):
        super().__init__()
        self.graph = graph
        self.noise_schedule = noise_schedule
        self.sampling_eps = sampling_eps

    def forward(self, model, batch, t=None):
        """
        Compute SEDD loss.

        Args:
            model: SEDD model
            batch: Clean tokens [batch_size, seq_len]
            t: Time values [batch_size] (if None, sample randomly)

        Returns:
            Loss tensor [batch_size]
        """
        batch_size = batch.shape[0]
        device = batch.device

        # Sample time if not provided
        if t is None:
            t = ((1 - self.sampling_eps) * torch.rand(batch_size, device=device) +
                 self.sampling_eps)

        # Get noise parameters
        sigma, dsigma = self.noise_schedule(t)

        # Sample perturbed tokens
        perturbed_batch = self.sample_transition(batch, sigma)

        # Get log scores from model
        log_score = model(perturbed_batch, sigma)

        # Compute score entropy loss
        loss = self.graph.score_entropy(log_score, sigma[:, None], perturbed_batch, batch)

        # Weight by noise rate
        loss = (dsigma[:, None] * loss).sum(dim=-1)

        return loss

    def sample_transition(self, x, sigma):
        """Sample from transition distribution."""
        batch_size, seq_len = x.shape
        x_perturbed = torch.zeros_like(x)

        for i in range(seq_len):
            # Get transition probabilities
            trans_probs = self.graph.transition(x[:, i], sigma)

            # Sample from categorical distribution
            x_perturbed[:, i] = torch.multinomial(trans_probs, 1).squeeze(-1)

        return x_perturbed
```

## Phase 2: Sampling Implementation

### 2.1 Discrete Tweedie Sampling

**File**: `src/models/sedd_sampling.py`

```python
import torch
import torch.nn.functional as F
from typing import List, Optional

def sample_categorical(probs, method="hard"):
    """Sample from categorical distribution."""
    if method == "hard":
        return torch.multinomial(probs, 1).squeeze(-1)
    else:
        # Gumbel-softmax for differentiable sampling
        return F.gumbel_softmax(probs.log(), hard=True).argmax(dim=-1)

class SEDDSampler:
    """Discrete Tweedie sampler for SEDD."""

    def __init__(self, graph, noise_schedule, steps=50, eps=1e-5):
        self.graph = graph
        self.noise_schedule = noise_schedule
        self.steps = steps
        self.eps = eps

    def sample(self, model, batch_size, seq_len, device):
        """
        Sample from SEDD model using discrete Tweedie.

        Args:
            model: Trained SEDD model
            batch_size: Number of samples
            seq_len: Sequence length
            device: Device to use

        Returns:
            Generated samples [batch_size, seq_len]
        """
        # Start from stationary distribution
        x = self.graph.sample_limit(batch_size, seq_len).to(device)

        # Create time schedule
        timesteps = torch.linspace(1, self.eps, self.steps + 1, device=device)
        dt = (1 - self.eps) / self.steps

        model.eval()
        with torch.no_grad():
            # Reverse diffusion process
            for i in range(self.steps):
                t = timesteps[i] * torch.ones(batch_size, device=device)
                x = self.analytic_update(model, x, t, dt)

            # Final denoising step
            t = timesteps[-1] * torch.ones(batch_size, device=device)
            x = self.denoise(model, x, t)

        return x

    def analytic_update(self, model, x, t, dt):
        """Analytic predictor update using discrete Tweedie."""
        curr_sigma = self.noise_schedule(t)[0]
        next_sigma = self.noise_schedule(t - dt)[0]
        dsigma = curr_sigma - next_sigma

        # Get score from model
        score = model(x, curr_sigma).exp()  # Convert log-score to score

        # Compute staggered score
        stag_score = self.graph.staggered_score(score, dsigma)

        # Get transition probabilities
        trans_probs = self.graph.transition(x, dsigma)

        # Combine for sampling probabilities
        probs = stag_score * trans_probs

        # Sample new state
        batch_size, seq_len = x.shape
        x_new = torch.zeros_like(x)

        for i in range(seq_len):
            x_new[:, i] = sample_categorical(probs[:, i])

        return x_new

    def denoise(self, model, x, t):
        """Final denoising step."""
        sigma = self.noise_schedule(t)[0]

        # Get score
        score = model(x, sigma).exp()

        # Compute staggered score
        stag_score = self.graph.staggered_score(score, sigma)

        # Get transition probabilities
        trans_probs = self.graph.transition(x, sigma)

        # Combine probabilities
        probs = stag_score * trans_probs

        # For absorbing graph, remove mask token from final output
        if self.graph.absorb:
            probs = probs[..., :-1]

        # Sample final tokens
        batch_size, seq_len = x.shape
        x_final = torch.zeros_like(x)

        for i in range(seq_len):
            x_final[:, i] = sample_categorical(probs[:, i])

        return x_final
```

## Phase 3: Model Architecture Updates

### 3.1 SEDD Model Integration

**File**: `src/models/sedd_model.py`

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .mercury import MercuryModel
from .sedd_loss import SEDDLoss
from .sedd_sampling import SEDDSampler

class SEDDMercuryModel(MercuryModel):
    """Mercury model with SEDD discrete diffusion."""

    def __init__(
        self,
        vocab_size,
        d_model=512,
        num_layers=6,
        num_heads=8,
        max_seq_len=1024,
        dropout=0.1,
        graph_type="absorb",  # "uniform" or "absorb"
        noise_type="loglinear",  # "loglinear" or "geometric"
        scale_by_sigma=True,
        **kwargs
    ):
        # Initialize base Mercury model
        super().__init__(
            vocab_size=vocab_size,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            max_seq_len=max_seq_len,
            dropout=dropout,
            **kwargs
        )

        self.graph_type = graph_type
        self.noise_type = noise_type
        self.scale_by_sigma = scale_by_sigma

        # Create SEDD components
        self.setup_sedd_components()

        # Replace output layer for SEDD
        self.output_layer = nn.Linear(d_model, self.graph.dim)

        # Initialize output layer to zero (as in official implementation)
        nn.init.zeros_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

        # Time embedding for continuous time
        self.time_embed = nn.Sequential(
            nn.Linear(256, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model)
        )

    def setup_sedd_components(self):
        """Setup SEDD graph and noise schedule."""
        from .sedd_graph import UniformGraph, AbsorbingGraph
        from .noise_schedule import LogLinearNoise, GeometricNoise

        # Create graph
        if self.graph_type == "uniform":
            self.graph = UniformGraph(self.vocab_size)
        elif self.graph_type == "absorb":
            self.graph = AbsorbingGraph(self.vocab_size)
        else:
            raise ValueError(f"Unknown graph type: {self.graph_type}")

        # Create noise schedule
        if self.noise_type == "loglinear":
            self.noise_schedule = LogLinearNoise()
        elif self.noise_type == "geometric":
            self.noise_schedule = GeometricNoise()
        else:
            raise ValueError(f"Unknown noise type: {self.noise_type}")

        # Create loss and sampler
        self.loss_fn = SEDDLoss(self.graph, self.noise_schedule)
        self.sampler = SEDDSampler(self.graph, self.noise_schedule)

    def timestep_embedding(self, t, dim, max_period=10000):
        """Sinusoidal timestep embedding."""
        half = dim // 2
        freqs = torch.exp(
            -np.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, x, sigma):
        """
        Forward pass for SEDD.

        Args:
            x: Token indices [batch_size, seq_len]
            sigma: Noise level [batch_size]

        Returns:
            Log-scores [batch_size, seq_len, vocab_size]
        """
        # Token embeddings
        x_embed = self.embedding(x)

        # Time embeddings
        t_embed = self.timestep_embedding(sigma, 256)
        t_embed = self.time_embed(t_embed)

        # Add time conditioning to token embeddings
        x_embed = x_embed + t_embed.unsqueeze(1)

        # Transformer layers
        for layer in self.layers:
            x_embed = layer(x_embed)

        # Output layer
        logits = self.output_layer(x_embed)

        # Scale by sigma if configured
        if self.scale_by_sigma and self.graph.absorb:
            esigm1_log = torch.where(
                sigma < 0.5,
                torch.expm1(sigma),
                sigma.exp() - 1
            ).log()
            logits = logits - esigm1_log[:, None, None] - np.log(logits.shape[-1] - 1)

        # Zero out current token logits (critical for SEDD)
        logits = torch.scatter(logits, -1, x[..., None], torch.zeros_like(logits[..., :1]))

        return logits

    def training_step(self, batch):
        """Training step using SEDD loss."""
        return self.loss_fn(self, batch).mean()

    def sample(self, batch_size, seq_len, num_steps=50):
        """Sample using discrete Tweedie."""
        return self.sampler.sample(self, batch_size, seq_len, next(self.parameters()).device)
```

## Phase 4: Training Integration

### 4.1 Updated Training Loop

**File**: `src/training/sedd_trainer.py`

```python
import torch
from .trainer import MercuryTrainer
from ..models.sedd_model import SEDDMercuryModel

class SEDDTrainer(MercuryTrainer):
    """Trainer for SEDD Mercury model."""

    def setup_model(self, config=None, **kwargs):
        """Setup SEDD model."""
        # Add SEDD-specific parameters
        sedd_params = {
            "graph_type": kwargs.pop("graph_type", "absorb"),
            "noise_type": kwargs.pop("noise_type", "loglinear"),
            "scale_by_sigma": kwargs.pop("scale_by_sigma", True)
        }

        # Call parent setup with SEDD model
        if config is not None:
            final_vocab_size = config.vocab_size
            final_model_dim = config.d_model
            final_num_layers = config.num_layers
            model_kwargs = {
                "num_heads": getattr(config, "num_heads", 8),
                "max_seq_len": getattr(config, "max_seq_len", 1024),
                "dropout": config.dropout,
                **sedd_params,
                **kwargs
            }
        else:
            final_vocab_size = kwargs.pop("vocab_size", None)
            final_model_dim = kwargs.pop("d_model", 256)
            final_num_layers = kwargs.pop("num_layers", 6)
            model_kwargs = {**sedd_params, **kwargs}

        # Auto-infer vocab size from dataset if not provided
        if final_vocab_size is None:
            if self.dataset is None:
                raise ValueError("Dataset must be set up before model if vocab_size is not provided")
            final_vocab_size = self.dataset.tokenizer.vocab_size

        self.model = SEDDMercuryModel(
            vocab_size=final_vocab_size,
            d_model=final_model_dim,
            num_layers=final_num_layers,
            **model_kwargs
        )
        self.model.to(self.device)
```

## Implementation Testing

### 4.2 Unit Tests

**File**: `tests/unit/test_sedd_components.py`

```python
import torch
import pytest
from src.models.sedd_graph import UniformGraph, AbsorbingGraph
from src.models.noise_schedule import LogLinearNoise, GeometricNoise
from src.models.sedd_loss import SEDDLoss

class TestSEDDComponents:
    """Test SEDD mathematical components."""

    def test_uniform_graph_properties(self):
        """Test uniform graph transition matrix properties."""
        graph = UniformGraph(vocab_size=100)

        # Test rate matrix properties
        i = torch.randint(0, 100, (10,))
        Q = graph.rate(i)

        # Columns should sum to zero
        assert torch.allclose(Q.sum(dim=-2), torch.zeros(10, 100), atol=1e-6)

        # Off-diagonal entries should be positive
        for j in range(10):
            mask = torch.ones(100, dtype=bool)
            mask[i[j]] = False
            assert (Q[j, mask] > 0).all()

    def test_absorbing_graph_properties(self):
        """Test absorbing graph transition matrix properties."""
        graph = AbsorbingGraph(vocab_size=100)

        # Test rate matrix properties
        i = torch.randint(0, 101, (10,))
        Q = graph.rate(i)

        # Columns should sum to zero
        assert torch.allclose(Q.sum(dim=-2), torch.zeros(10, 101), atol=1e-6)

    def test_score_entropy_shapes(self):
        """Test score entropy loss shapes."""
        graph = UniformGraph(vocab_size=100)
        noise = LogLinearNoise()

        batch_size, seq_len = 8, 16
        score = torch.randn(batch_size, seq_len, 100)
        sigma = torch.rand(batch_size, 1)
        x = torch.randint(0, 100, (batch_size, seq_len))
        x0 = torch.randint(0, 100, (batch_size, seq_len))

        loss = graph.score_entropy(score, sigma, x, x0)

        assert loss.shape == (batch_size, seq_len)
        assert not torch.isnan(loss).any()
        assert not torch.isinf(loss).any()

    def test_transition_probabilities(self):
        """Test transition matrix is valid probability distribution."""
        graph = UniformGraph(vocab_size=100)

        i = torch.randint(0, 100, (10,))
        sigma = torch.rand(10)

        trans = graph.transition(i, sigma)

        # Should sum to 1 along each column
        assert torch.allclose(trans.sum(dim=-2), torch.ones(10, 100), atol=1e-6)

        # Should be non-negative
        assert (trans >= 0).all()
```

## Performance Optimization

### 4.3 Efficient Implementation Notes

1. **Batch Processing**: All operations should be vectorized across batch and sequence dimensions
2. **Memory Management**: Use `torch.no_grad()` during sampling to reduce memory usage
3. **Numerical Stability**: Use `torch.where()` for conditional computations to avoid NaN/Inf
4. **Caching**: Cache transition matrices for repeated sigma values during training

### 4.4 Integration with Ray

The SEDD components should integrate seamlessly with Ray distributed training:

```python
# In distributed training script
@ray.remote
def train_sedd_worker(config):
    trainer = SEDDTrainer(**config)
    trainer.setup_dataset(**config.dataset)
    trainer.setup_model(**config.model)
    trainer.setup_optimizer()
    return trainer.train()
```

## Summary

This implementation guide provides:

1. **Mathematical Correctness**: Exact implementation of SEDD formulations
2. **Modular Design**: Clean separation of concerns between components
3. **Integration**: Seamless integration with existing Mercury architecture
4. **Testing**: Comprehensive unit tests for mathematical components
5. **Performance**: Efficient vectorized implementations

The key to success is implementing the score entropy loss and discrete Tweedie sampling correctly, as these are the core mathematical contributions that distinguish SEDD from other discrete diffusion approaches.
