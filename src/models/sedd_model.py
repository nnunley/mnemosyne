"""
Complete SEDD (Score Entropy Discrete Diffusion) Model Implementation.

Integrates all SEDD components: graph-based transitions, score entropy loss,
discrete Tweedie sampling, and continuous time conditioning.

Based on "Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution"
by Lou, Meng, and Ermon (2023).
"""

import logging
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from transformers import PretrainedConfig, PreTrainedModel, PreTrainedTokenizer

from .sedd_graphs import (
    ContinuousTimeDiscreteDiffusion,
    Graph,
    create_continuous_diffusion,
    create_sedd_graph,
)
from .sedd_losses import ConcreteScoreNetwork, ScoreEntropyLoss, create_sedd_loss
from .sedd_sampling import SEDDSampler, create_sedd_sampler

logger = logging.getLogger(__name__)


class SEDDConfig(PretrainedConfig):
    """Configuration class for SEDD models."""

    model_type = "sedd"

    def __init__(
        self,
        vocab_size: int = 50257,
        hidden_size: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
        intermediate_size: int = 3072,
        dropout: float = 0.1,
        graph_type: str = "uniform",
        absorbing_state: int = 0,
        schedule_type: str = "cosine",
        sigma_min: float = 1e-4,
        sigma_max: float = 20.0,
        num_timesteps: int = 1000,
        loss_type: str = "score_entropy",
        weight_scheme: str = "uniform",
        sampler_type: str = "tweedie",
        num_sampling_steps: int = 50,
        sampling_schedule: str = "cosine",
        time_embed_dim: int = 128,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.intermediate_size = intermediate_size
        self.dropout = dropout
        self.graph_type = graph_type
        self.absorbing_state = absorbing_state
        self.schedule_type = schedule_type
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.num_timesteps = num_timesteps
        self.loss_type = loss_type
        self.weight_scheme = weight_scheme
        self.sampler_type = sampler_type
        self.num_sampling_steps = num_sampling_steps
        self.sampling_schedule = sampling_schedule
        self.time_embed_dim = time_embed_dim


class SEDDModel(PreTrainedModel):
    """
    Complete SEDD model for discrete diffusion-based text generation.

    Combines:
    - Graph-based discrete diffusion process
    - Score entropy loss for training
    - Discrete Tweedie sampling for generation
    - Continuous time conditioning
    """

    config_class = SEDDConfig

    def __init__(self, config: SEDDConfig, backbone: Optional[nn.Module] = None):
        super().__init__(config)
        self.config = config

        # Create or use provided backbone
        if backbone is not None:
            self.backbone = backbone
        else:
            # Create a simple transformer backbone
            self.backbone = self._create_backbone()

        # Create graph for transitions
        self.graph = create_sedd_graph(
            config.graph_type, config.vocab_size, absorbing_state=config.absorbing_state
        )

        # Create continuous diffusion process
        self.diffusion = create_continuous_diffusion(
            self.graph,
            schedule_type=config.schedule_type,
            sigma_min=config.sigma_min,
            sigma_max=config.sigma_max,
            num_timesteps=config.num_timesteps,
        )

        # Create score network
        self.score_network = ConcreteScoreNetwork(
            backbone=self.backbone,
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            time_embed_dim=config.time_embed_dim,
            dropout=config.dropout,
        )

        # Create loss function
        self.loss_fn = create_sedd_loss(
            vocab_size=config.vocab_size,
            loss_type=config.loss_type,
            weight_scheme=config.weight_scheme,
        )

        # Create sampler (will be initialized during generation)
        self._sampler = None

    def _create_backbone(self) -> nn.Module:
        """Create a simple transformer backbone if none provided."""
        from transformers import GPT2Config, GPT2Model

        backbone_config = GPT2Config(
            vocab_size=self.config.vocab_size,
            n_embd=self.config.hidden_size,
            n_layer=self.config.num_layers,
            n_head=self.config.num_heads,
            n_inner=self.config.intermediate_size,
            resid_pdrop=self.config.dropout,
            embd_pdrop=self.config.dropout,
            attn_pdrop=self.config.dropout,
        )
        return GPT2Model(backbone_config)

    @property
    def sampler(self) -> SEDDSampler:
        """Get or create the sampler."""
        if self._sampler is None:
            sampler_config = {
                "num_steps": self.config.num_sampling_steps,
                "sampler_type": self.config.sampler_type,
                "schedule": self.config.sampling_schedule,
            }
            self._sampler = create_sedd_sampler(
                self.score_network, self.graph, self.config.vocab_size, sampler_config
            )
        return self._sampler

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        labels: Optional[Tensor] = None,
        return_dict: bool = True,
        **kwargs,
    ) -> Union[Tensor, Dict]:
        """
        Forward pass for training.

        Args:
            input_ids: Input token ids [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            labels: Target tokens for training [batch_size, seq_len]
            return_dict: Whether to return dict or tensor

        Returns:
            Loss tensor or dict with loss and additional info
        """
        if labels is None:
            labels = input_ids

        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        # Sample random times for training
        t = self.diffusion.sample_time(batch_size, device)

        # Add noise to inputs
        x_noisy = self.diffusion.q_sample(labels, t)

        # Get transition probabilities for loss computation
        transition_probs = self.diffusion.get_transition_probs(labels, x_noisy, t)

        # Predict scores
        scores = self.score_network(x_noisy, t, attention_mask)

        # Compute loss
        loss = self.loss_fn(
            score_pred=scores,
            x_noisy=x_noisy,
            x_clean=labels,
            transition_probs=transition_probs,
            mask=attention_mask,
        )

        if return_dict:
            return {
                "loss": loss,
                "scores": scores,
                "x_noisy": x_noisy,
                "transition_probs": transition_probs,
                "time": t,
            }
        else:
            return loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: Optional[Tensor] = None,
        max_length: int = 50,
        num_samples: int = 1,
        do_sample: bool = True,
        temperature: float = 1.0,
        return_dict: bool = True,
        **kwargs,
    ) -> Union[Tensor, Dict]:
        """
        Generate text using SEDD sampling.

        Args:
            input_ids: Optional conditioning sequence [batch_size, seq_len]
            max_length: Maximum generation length
            num_samples: Number of samples to generate
            do_sample: Whether to use stochastic sampling
            temperature: Sampling temperature (not used in SEDD)
            return_dict: Whether to return dict

        Returns:
            Generated sequences or dict with sequences and metadata
        """
        device = next(self.parameters()).device

        if input_ids is not None:
            # Conditional generation
            batch_size, input_len = input_ids.shape

            if input_len >= max_length:
                # Input is already max length
                generated = input_ids
            else:
                # Extend input to max_length with conditioning
                extended_input = torch.zeros(
                    batch_size, max_length, dtype=torch.long, device=device
                )
                extended_input[:, :input_len] = input_ids

                # Create mask for positions to fill
                mask = torch.zeros(batch_size, max_length, dtype=torch.bool, device=device)
                mask[:, input_len:] = True

                # Conditional sampling
                generated = self.sampler.sample_conditional(
                    condition=extended_input, mask=mask, device=device, **kwargs
                )
        else:
            # Unconditional generation
            generated = self.sampler.sample(
                batch_size=num_samples, seq_len=max_length, device=device, **kwargs
            )

        if return_dict:
            return {"sequences": generated, "num_samples": num_samples, "max_length": max_length}
        else:
            return generated

    @torch.no_grad()
    def infill(self, input_ids: Tensor, mask: Tensor, **kwargs) -> Tensor:
        """
        Infill masked positions in input sequence.

        Args:
            input_ids: Input sequence with masked positions [batch_size, seq_len]
            mask: Boolean mask indicating positions to fill [batch_size, seq_len]

        Returns:
            Sequence with filled positions [batch_size, seq_len]
        """
        device = input_ids.device

        return self.sampler.sample_conditional(
            condition=input_ids, mask=mask, device=device, **kwargs
        )

    def get_perplexity(self, input_ids: Tensor, attention_mask: Optional[Tensor] = None) -> Tensor:
        """
        Compute perplexity using the SEDD likelihood bound.

        This is an approximation - exact likelihood requires the full ELBO.
        """
        with torch.no_grad():
            outputs = self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids,
                return_dict=True,
            )

            # Use negative loss as approximation of log-likelihood
            log_likelihood = -outputs["loss"]

            # Compute perplexity
            if attention_mask is not None:
                num_tokens = attention_mask.sum()
            else:
                num_tokens = input_ids.numel()

            perplexity = torch.exp(-log_likelihood / num_tokens)
            return perplexity

    def save_pretrained(self, save_directory: str, **kwargs):
        """Save model and configuration."""
        super().save_pretrained(save_directory, **kwargs)
        # Note: Graph and diffusion components are recreated from config

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs):
        """Load pretrained model."""
        # This would need to be implemented for full HuggingFace compatibility
        raise NotImplementedError("from_pretrained not yet implemented")


class SEDDTrainer:
    """
    Trainer class for SEDD models.

    Handles training loop, validation, and checkpointing for SEDD models.
    """

    def __init__(
        self,
        model: SEDDModel,
        train_dataset,
        eval_dataset=None,
        optimizer=None,
        lr_scheduler=None,
        device=None,
        **kwargs,
    ):
        self.model = model
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Move model to device
        self.model.to(self.device)

        # Training state
        self.global_step = 0
        self.epoch = 0

    def train_step(self, batch: Dict) -> Dict:
        """Single training step."""
        self.model.train()

        # Move batch to device
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch.get("attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        # Forward pass
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)

        loss = outputs["loss"]

        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.lr_scheduler is not None:
            self.lr_scheduler.step()

        self.global_step += 1

        return {"loss": loss.item(), "global_step": self.global_step}

    def evaluate(self) -> Dict:
        """Evaluation on eval dataset."""
        if self.eval_dataset is None:
            return {}

        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in self.eval_dataset:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch.get("attention_mask", None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(self.device)

                outputs = self.model(
                    input_ids=input_ids, attention_mask=attention_mask, return_dict=True
                )

                total_loss += outputs["loss"].item()
                num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        perplexity = math.exp(avg_loss)

        return {"eval_loss": avg_loss, "eval_perplexity": perplexity}


# Factory functions for easy model creation
def create_sedd_model(
    config: Union[SEDDConfig, Dict], backbone: Optional[nn.Module] = None
) -> SEDDModel:
    """Create a SEDD model from configuration."""
    if isinstance(config, dict):
        config = SEDDConfig(**config)

    return SEDDModel(config, backbone)


def create_sedd_for_code_generation(
    vocab_size: int = 50257, max_length: int = 512, **kwargs
) -> SEDDModel:
    """Create a SEDD model optimized for code generation."""
    config = SEDDConfig(
        vocab_size=vocab_size,
        hidden_size=768,
        num_layers=12,
        num_heads=12,
        graph_type="absorbing",  # Good for code structure
        absorbing_state=vocab_size - 1,  # Use last token as MASK
        schedule_type="cosine",
        sampler_type="tweedie",
        num_sampling_steps=50,
        sampling_schedule="cosine",
        **kwargs,
    )

    return create_sedd_model(config)


# Example usage
if __name__ == "__main__":
    import math

    # Create model for code generation
    model = create_sedd_for_code_generation(vocab_size=1000)

    # Test forward pass
    batch_size, seq_len = 4, 32
    input_ids = torch.randint(0, 1000, (batch_size, seq_len))

    print("Testing forward pass...")
    outputs = model(input_ids, return_dict=True)
    print(f"Loss: {outputs['loss'].item():.4f}")
    print(f"Scores shape: {outputs['scores'].shape}")

    # Test generation
    print("\nTesting generation...")
    generated = model.generate(max_length=16, num_samples=2, return_dict=True)
    print(f"Generated shape: {generated['sequences'].shape}")

    # Test conditional generation
    print("\nTesting conditional generation...")
    condition = torch.randint(0, 1000, (2, 8))
    conditional = model.generate(input_ids=condition, max_length=16, return_dict=True)
    print(f"Conditional shape: {conditional['sequences'].shape}")

    # Test infilling
    print("\nTesting infilling...")
    sequence = torch.randint(0, 1000, (2, 16))
    mask = torch.zeros(2, 16, dtype=torch.bool)
    mask[:, 8:12] = True  # Fill middle positions

    filled = model.infill(sequence, mask)
    print(f"Infilled shape: {filled.shape}")
    print(f"Positions preserved: {torch.equal(filled[~mask], sequence[~mask])}")

    print("\nSEDD model tests completed successfully!")
