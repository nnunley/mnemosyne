"""
Enhanced SEDD Model with Improved Embeddings for Discrete Diffusion.

This module implements enhanced embedding strategies for SEDD:
1. Time-Adaptive Embeddings: Modulate embeddings based on diffusion timestep
2. Task-Specific Fine-tuning: Allow embeddings to adapt while preserving pre-trained knowledge
3. Diffusion-Specific Dropout: Special dropout patterns for diffusion robustness
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple
import math


class TimeAdaptiveEmbedding(nn.Module):
    """
    Time-adaptive embedding layer that modulates embeddings based on diffusion timestep.
    
    This layer learns to adjust embeddings dynamically based on the noise level,
    allowing the model to use different representations at different diffusion steps.
    """
    
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        time_embed_dim: int = 128,
        dropout: float = 0.1,
        freeze_base_embeddings: bool = False,
        diffusion_dropout: float = 0.15,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.time_embed_dim = time_embed_dim
        
        # Base embeddings (can be initialized from pre-trained)
        self.base_embeddings = nn.Embedding(vocab_size, hidden_size)
        if freeze_base_embeddings:
            self.base_embeddings.weight.requires_grad = False
            
        # Task-specific adaptation layer
        self.adaptation_layer = nn.Linear(hidden_size, hidden_size)
        self.adaptation_scale = nn.Parameter(torch.ones(1) * 0.1)  # Start with small adaptation
        
        # Time embedding network
        self.time_encoder = nn.Sequential(
            nn.Linear(1, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, hidden_size * 2),  # Output scale and shift
        )
        
        # Diffusion-specific dropout
        self.base_dropout = nn.Dropout(dropout)
        self.diffusion_dropout = nn.Dropout(diffusion_dropout)
        
        # Layer norm for stability
        self.layer_norm = nn.LayerNorm(hidden_size)
        
        # Learnable position embeddings
        self.max_positions = 2048
        self.position_embeddings = nn.Embedding(self.max_positions, hidden_size)
        
    def forward(
        self,
        input_ids: Tensor,
        timesteps: Tensor,
        position_ids: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Forward pass through time-adaptive embeddings.
        
        Args:
            input_ids: Token indices [batch_size, seq_len]
            timesteps: Diffusion timesteps [batch_size] or [batch_size, 1]
            position_ids: Position indices [batch_size, seq_len]
            
        Returns:
            Enhanced embeddings [batch_size, seq_len, hidden_size]
        """
        batch_size, seq_len = input_ids.shape
        
        # Get base embeddings
        base_embeds = self.base_embeddings(input_ids)  # [batch_size, seq_len, hidden_size]
        
        # Apply task-specific adaptation
        adapted_embeds = base_embeds + self.adaptation_scale * self.adaptation_layer(base_embeds)
        
        # Time conditioning
        if timesteps.dim() == 1:
            timesteps = timesteps.unsqueeze(-1)  # [batch_size, 1]
        
        # Ensure timesteps are float for the network
        timesteps = timesteps.float()
        time_features = self.time_encoder(timesteps)  # [batch_size, hidden_size * 2]
        
        # Split into scale and shift
        time_scale, time_shift = time_features.chunk(2, dim=-1)  # Each [batch_size, hidden_size]
        
        # Expand for sequence dimension
        time_scale = time_scale.unsqueeze(1).expand(-1, seq_len, -1)  # [batch_size, seq_len, hidden_size]
        time_shift = time_shift.unsqueeze(1).expand(-1, seq_len, -1)
        
        # Apply time-based modulation (with stability)
        time_scale = torch.sigmoid(time_scale) * 2.0  # Scale between 0 and 2
        modulated_embeds = adapted_embeds * time_scale + time_shift
        
        # Add position embeddings
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=input_ids.device)
            position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
        pos_embeds = self.position_embeddings(position_ids)
        
        # Combine embeddings
        combined_embeds = modulated_embeds + pos_embeds
        
        # Apply diffusion-specific dropout pattern
        # Higher dropout at early timesteps (high noise), lower at late timesteps
        if self.training:
            # Compute adaptive dropout rate based on timestep
            # Early timesteps (high t) -> higher dropout
            # Late timesteps (low t) -> lower dropout
            t_normalized = timesteps.squeeze(-1) / 1000.0  # Assuming max timestep is 1000
            dropout_rate = self.diffusion_dropout * (0.5 + 0.5 * t_normalized.mean())
            
            # Apply adaptive dropout
            dropout_mask = torch.bernoulli(torch.ones_like(combined_embeds) * (1 - dropout_rate))
            combined_embeds = combined_embeds * dropout_mask / (1 - dropout_rate)
        else:
            combined_embeds = self.base_dropout(combined_embeds)
        
        # Final layer norm for stability
        output_embeds = self.layer_norm(combined_embeds)
        
        return output_embeds
    
    def initialize_from_pretrained(self, pretrained_embeddings: Tensor):
        """Initialize base embeddings from pre-trained weights."""
        with torch.no_grad():
            self.base_embeddings.weight.copy_(pretrained_embeddings)


class EnhancedConcreteScoreNetwork(nn.Module):
    """
    Enhanced Concrete Score Network with time-adaptive embeddings.
    
    This network uses the enhanced embedding layer to provide better
    representations for discrete diffusion score prediction.
    """
    
    def __init__(
        self,
        backbone: nn.Module,
        vocab_size: int,
        hidden_size: int,
        time_embed_dim: int = 128,
        dropout: float = 0.1,
        use_time_adaptive_embeddings: bool = True,
        freeze_base_embeddings: bool = False,
        diffusion_dropout: float = 0.15,
    ):
        super().__init__()
        self.backbone = backbone
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.use_time_adaptive_embeddings = use_time_adaptive_embeddings
        
        if use_time_adaptive_embeddings:
            # Replace backbone embeddings with time-adaptive version
            self.time_adaptive_embeddings = TimeAdaptiveEmbedding(
                vocab_size=vocab_size,
                hidden_size=hidden_size,
                time_embed_dim=time_embed_dim,
                dropout=dropout,
                freeze_base_embeddings=freeze_base_embeddings,
                diffusion_dropout=diffusion_dropout,
            )
            
            # Initialize from backbone if available
            if hasattr(backbone, 'wte') and hasattr(backbone.wte, 'weight'):
                self.time_adaptive_embeddings.initialize_from_pretrained(
                    backbone.wte.weight.data
                )
            elif hasattr(backbone, 'embeddings') and hasattr(backbone.embeddings, 'word_embeddings'):
                self.time_adaptive_embeddings.initialize_from_pretrained(
                    backbone.embeddings.word_embeddings.weight.data
                )
        
        # Score prediction head with enhanced architecture
        self.score_head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),  # Less dropout in final layers
            nn.Linear(hidden_size, vocab_size),
            nn.Softplus(),  # Ensure positive outputs
        )
        
        # Additional time conditioning for score head
        self.time_to_hidden = nn.Sequential(
            nn.Linear(1, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, hidden_size),
        )
        
    def forward(
        self,
        input_ids: Tensor,
        time: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Forward pass through enhanced score network.
        
        Args:
            input_ids: Input token ids [batch_size, seq_len]
            time: Continuous time values [batch_size]
            attention_mask: Optional attention mask [batch_size, seq_len]
            
        Returns:
            Concrete scores [batch_size, seq_len, vocab_size]
        """
        batch_size, seq_len = input_ids.shape
        
        # Ensure inputs have correct types
        input_ids = input_ids.long()
        time = time.float()
        
        if self.use_time_adaptive_embeddings:
            # Get time-adaptive embeddings
            embeddings = self.time_adaptive_embeddings(input_ids, time)
            
            # Manually set embeddings in backbone
            # This is model-specific and may need adjustment for different backbones
            if hasattr(self.backbone, 'wte'):
                # GPT-2 style
                # Create a forward hook to replace embeddings
                def embedding_hook(module, input, output):
                    return embeddings
                
                # Register hook temporarily
                handle = self.backbone.wte.register_forward_hook(embedding_hook)
                
                # Forward through backbone
                outputs = self.backbone(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                hidden_states = outputs.last_hidden_state
                
                # Remove hook
                handle.remove()
            else:
                # For other architectures, may need different approach
                # Fallback to standard forward
                outputs = self.backbone(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                hidden_states = outputs.last_hidden_state
        else:
            # Standard forward pass
            outputs = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            hidden_states = outputs.last_hidden_state
        
        # Additional time conditioning for score prediction
        time_hidden = self.time_to_hidden(time.unsqueeze(-1))  # [batch_size, hidden_size]
        time_hidden = time_hidden.unsqueeze(1).expand(-1, seq_len, -1)  # [batch_size, seq_len, hidden_size]
        
        # Combine with hidden states
        conditioned_hidden = hidden_states + 0.1 * time_hidden  # Small contribution initially
        
        # Predict scores
        scores = self.score_head(conditioned_hidden)  # [batch_size, seq_len, vocab_size]
        
        # Mask out scores for current tokens
        mask_indices = input_ids.unsqueeze(-1)  # [batch_size, seq_len, 1]
        scores = scores.scatter(-1, mask_indices, 0.0)
        
        return scores


class SEDDEnhancedConfig:
    """Configuration for enhanced SEDD model."""
    
    def __init__(
        self,
        base_config: dict,
        use_time_adaptive_embeddings: bool = True,
        freeze_base_embeddings: bool = False,
        diffusion_dropout: float = 0.15,
        adaptation_warmup_steps: int = 1000,
        **kwargs,
    ):
        # Copy base config
        for key, value in base_config.items():
            setattr(self, key, value)
            
        # Enhanced embedding settings
        self.use_time_adaptive_embeddings = use_time_adaptive_embeddings
        self.freeze_base_embeddings = freeze_base_embeddings
        self.diffusion_dropout = diffusion_dropout
        self.adaptation_warmup_steps = adaptation_warmup_steps
        
        # Override any additional kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)


def create_enhanced_sedd_model(base_model, config: SEDDEnhancedConfig):
    """
    Create an enhanced SEDD model with improved embeddings.
    
    Args:
        base_model: Base SEDD model to enhance
        config: Enhanced configuration
        
    Returns:
        Enhanced SEDD model
    """
    # Create enhanced score network
    enhanced_score_network = EnhancedConcreteScoreNetwork(
        backbone=base_model.backbone,
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size,
        time_embed_dim=config.time_embed_dim,
        dropout=config.dropout,
        use_time_adaptive_embeddings=config.use_time_adaptive_embeddings,
        freeze_base_embeddings=config.freeze_base_embeddings,
        diffusion_dropout=config.diffusion_dropout,
    )
    
    # Replace the score network in the model
    base_model.score_network = enhanced_score_network
    
    return base_model


# Learning rate scheduling for fine-tuning embeddings
class EmbeddingAdaptationScheduler:
    """
    Scheduler for gradually unfreezing and adapting embeddings during training.
    
    This allows the model to first learn with frozen pre-trained embeddings,
    then gradually allow them to adapt to the diffusion task.
    """
    
    def __init__(
        self,
        model,
        warmup_steps: int = 1000,
        start_lr_ratio: float = 0.1,
        embedding_lr_multiplier: float = 0.1,
    ):
        self.model = model
        self.warmup_steps = warmup_steps
        self.start_lr_ratio = start_lr_ratio
        self.embedding_lr_multiplier = embedding_lr_multiplier
        self.current_step = 0
        
    def step(self, optimizer):
        """Update learning rates based on current step."""
        self.current_step += 1
        
        if self.current_step == self.warmup_steps:
            # Unfreeze embeddings after warmup
            if hasattr(self.model.score_network, 'time_adaptive_embeddings'):
                self.model.score_network.time_adaptive_embeddings.base_embeddings.weight.requires_grad = True
                
        # Adjust learning rate for embeddings
        if self.current_step > self.warmup_steps:
            progress = min(1.0, (self.current_step - self.warmup_steps) / self.warmup_steps)
            embedding_lr_scale = self.start_lr_ratio + (1.0 - self.start_lr_ratio) * progress
            
            # Update optimizer param groups
            for param_group in optimizer.param_groups:
                if 'embedding' in param_group.get('name', ''):
                    param_group['lr'] = param_group['initial_lr'] * embedding_lr_scale * self.embedding_lr_multiplier