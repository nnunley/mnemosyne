"""
Adapter for converting pretrained autoregressive models to diffusion models.
Based on DiffuLLaMA and Dream methodologies.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any, Tuple
from transformers import AutoModelForCausalLM, AutoConfig, PreTrainedModel
import logging

logger = logging.getLogger(__name__)


class AttentionMaskAnnealer:
    """Manages the gradual transition from causal to bidirectional attention."""
    
    def __init__(self, anneal_steps: int = 10000):
        self.anneal_steps = anneal_steps
        self.current_step = 0
    
    def get_anneal_attn_mask(
        self, 
        seq_len: int, 
        batch_size: int, 
        dtype: torch.dtype, 
        device: torch.device, 
        attn_mask_ratio: Optional[float] = None
    ) -> torch.Tensor:
        """
        Generate annealed attention mask that transitions from causal to bidirectional.
        
        Args:
            seq_len: Sequence length
            batch_size: Batch size
            dtype: Data type for the mask
            device: Device to place the mask on
            attn_mask_ratio: Override ratio (0=causal, 1=bidirectional)
        
        Returns:
            Attention mask tensor of shape (batch_size, 1, seq_len, seq_len)
        """
        if attn_mask_ratio is None:
            attn_mask_ratio = min(1.0, (self.current_step + 1) / self.anneal_steps)
        
        # Create causal mask (lower triangular)
        mask = torch.full((seq_len, seq_len), 0, device=device)
        mask_cond = torch.arange(mask.size(-1), device=device)
        mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 1)
        causal_mask = mask.to(dtype)
        
        # Add random bidirectional connections based on annealing ratio
        random_mask = torch.bernoulli(
            torch.full((seq_len, seq_len), 0.0, device=device) + attn_mask_ratio
        )
        
        # Combine causal and random masks
        anneal_mask = torch.logical_or(causal_mask, random_mask)
        expanded_mask = anneal_mask[None, None, :, :].expand(batch_size, 1, seq_len, seq_len)
        inverted_mask = 1.0 - expanded_mask.to(dtype)
        
        # Convert to attention mask format (0 for attended, -inf for masked)
        return inverted_mask.masked_fill(inverted_mask.to(torch.bool), torch.finfo(dtype).min)
    
    def step(self):
        """Increment the annealing step counter."""
        self.current_step += 1


class ARToDiffusionAdapter(nn.Module):
    """
    Adapter that converts pretrained autoregressive models to diffusion models.
    Supports GPT-2, LLaMA, and Qwen architectures.
    """
    
    def __init__(
        self,
        model_name_or_path: str,
        tokenizer,
        device: str = "cuda",
        anneal_steps: int = 10000,
        enable_shift: bool = True,
        memory_module: Optional[nn.Module] = None
    ):
        super().__init__()
        
        # Load pretrained AR model
        self.config = AutoConfig.from_pretrained(model_name_or_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            trust_remote_code=True
        )
        
        self.tokenizer = tokenizer
        self.device = device
        self.enable_shift = enable_shift
        self.memory_module = memory_module
        
        # Initialize attention mask annealer
        self.mask_annealer = AttentionMaskAnnealer(anneal_steps)
        
        # Adapt model architecture based on type
        self._adapt_architecture()
        
        # Move to device
        self.to(device)
        
    def _adapt_architecture(self):
        """Adapt the architecture for diffusion modeling."""
        model_type = getattr(self.config, "model_type", None)
        
        if model_type == "gpt2":
            # Remove causal mask for GPT-2
            self.embed_tokens = self.model.transformer.wte
            self.denoise_model = self.model.transformer
            for block in self.model.transformer.h:
                if hasattr(block.attn, 'bias'):
                    block.attn.bias.fill_(True)  # Remove causal mask
            self.lm_head = self.model.lm_head
            # Remove redundant embedding layer
            if hasattr(self.denoise_model, 'wte'):
                del self.denoise_model.wte
                
        elif model_type in ["llama", "qwen2"]:
            # Adapt LLaMA/Qwen architecture
            self.embed_tokens = self.model.model.embed_tokens
            self.denoise_model = self.model.model
            self.lm_head = self.model.lm_head
            # Remove redundant embedding layer
            if hasattr(self.denoise_model, 'embed_tokens'):
                del self.denoise_model.embed_tokens
                
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        # Delete original model to save memory
        del self.model
        
        # Add mask token to vocabulary if not present
        if not hasattr(self.tokenizer, 'mask_token') or self.tokenizer.mask_token is None:
            self.tokenizer.add_special_tokens({'mask_token': '[MASK]'})
            self.embed_tokens.resize(len(self.tokenizer))
            self.lm_head = self._resize_lm_head(self.lm_head, len(self.tokenizer))
    
    def _resize_lm_head(self, lm_head: nn.Linear, new_vocab_size: int) -> nn.Linear:
        """Resize the language model head for new vocabulary size."""
        old_vocab_size = lm_head.out_features
        if old_vocab_size == new_vocab_size:
            return lm_head
        
        # Create new lm_head with correct size
        new_lm_head = nn.Linear(
            lm_head.in_features, 
            new_vocab_size, 
            bias=lm_head.bias is not None
        )
        
        # Copy existing weights
        with torch.no_grad():
            new_lm_head.weight[:old_vocab_size] = lm_head.weight
            if lm_head.bias is not None:
                new_lm_head.bias[:old_vocab_size] = lm_head.bias
        
        return new_lm_head.to(lm_head.weight.device)
    
    def get_embeds(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Get embeddings for input tokens."""
        return self.embed_tokens(input_ids)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        memory_states: Optional[torch.Tensor] = None,
        return_dict: bool = False
    ) -> torch.Tensor:
        """
        Forward pass for diffusion denoising.
        
        Args:
            input_ids: Input token IDs (possibly masked)
            attention_mask: Attention mask (4D tensor for custom attention patterns)
            memory_states: Optional memory states from memory module
            return_dict: Whether to return a dictionary
            
        Returns:
            Logits for denoised tokens
        """
        # Get embeddings
        x_embed = self.get_embeds(input_ids)
        
        # Add memory if available
        if self.memory_module is not None and memory_states is not None:
            x_embed = self.memory_module.integrate_memory(x_embed, memory_states)
        
        # Apply denoising model with custom attention mask
        if hasattr(self.denoise_model, 'forward'):
            outputs = self.denoise_model(
                inputs_embeds=x_embed,
                attention_mask=attention_mask,
                return_dict=True
            )
            hidden_states = outputs.last_hidden_state
        else:
            hidden_states = self.denoise_model(x_embed)
        
        # Get logits
        logits = self.lm_head(hidden_states)
        
        if return_dict:
            return {
                'logits': logits,
                'hidden_states': hidden_states
            }
        return logits
    
    def diffusion_forward(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for diffusion training.
        
        Args:
            x_0: Clean input tokens
            t: Diffusion timestep (normalized to [0, 1])
            attention_mask: Optional attention mask
            src_mask: Source mask (tokens that should not be masked)
            
        Returns:
            Dictionary with loss and auxiliary information
        """
        batch_size, seq_len = x_0.shape
        device = x_0.device
        
        # Apply noise (masking) based on timestep
        if src_mask is None:
            src_mask = torch.zeros_like(x_0, dtype=torch.bool)
        
        # Linear noise schedule
        mask_prob = t.unsqueeze(1)
        noise_mask = (torch.rand_like(x_0, dtype=torch.float) < mask_prob) & ~src_mask
        x_t = x_0.masked_fill(noise_mask, self.tokenizer.mask_token_id)
        
        # Get annealed attention mask
        if attention_mask is None:
            x_embed = self.get_embeds(x_0)
            attention_mask = self.mask_annealer.get_anneal_attn_mask(
                seq_len, batch_size, x_embed.dtype, device
            )
        
        # Forward pass
        logits = self.forward(x_t, attention_mask)
        
        # Apply shift if enabled
        if self.enable_shift:
            logits = logits[:, :-1]
            noise_mask = noise_mask[:, 1:]
            x_0 = x_0[:, 1:]
        
        # Compute loss only on masked positions
        vocab_size = logits.size(-1)
        loss = F.cross_entropy(
            logits.reshape(-1, vocab_size),
            x_0.reshape(-1),
            reduction='none'
        ).reshape(batch_size, -1)
        
        # Mask out non-noised positions
        loss = loss.masked_fill(~noise_mask, 0)
        
        # Weight by noise rate (importance sampling)
        noise_weight = 1.0 / (t.unsqueeze(1) + 1e-8)
        weighted_loss = (noise_weight * loss).sum() / noise_mask.sum()
        
        return {
            'loss': weighted_loss,
            'unweighted_loss': loss.sum() / noise_mask.sum(),
            'noise_mask': noise_mask,
            'logits': logits
        }
    
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        diffusion_steps: int = 100,
        temperature: float = 1.0,
        top_p: float = 0.9,
        src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Generate text using diffusion sampling.
        
        Args:
            input_ids: Input context tokens
            max_new_tokens: Maximum number of new tokens to generate
            diffusion_steps: Number of diffusion steps
            temperature: Sampling temperature
            top_p: Top-p sampling threshold
            src_mask: Mask for source tokens that should not be modified
            
        Returns:
            Generated token IDs
        """
        self.eval()
        device = input_ids.device
        batch_size = input_ids.size(0)
        
        # Prepare initial sequence with masked tokens
        if src_mask is None:
            src_mask = torch.ones_like(input_ids, dtype=torch.bool)
        
        # Extend sequence with mask tokens
        mask_tokens = torch.full(
            (batch_size, max_new_tokens), 
            self.tokenizer.mask_token_id,
            device=device
        )
        x = torch.cat([input_ids, mask_tokens], dim=1)
        extended_src_mask = torch.cat([
            src_mask,
            torch.zeros((batch_size, max_new_tokens), dtype=torch.bool, device=device)
        ], dim=1)
        
        seq_len = x.size(1)
        
        # Get full bidirectional attention mask
        x_embed = self.get_embeds(x)
        attention_mask = self.mask_annealer.get_anneal_attn_mask(
            seq_len, batch_size, x_embed.dtype, device, attn_mask_ratio=1.0
        )
        
        # Sampling loop
        with torch.no_grad():
            for t in range(diffusion_steps-1, -1, -1):
                # Get model predictions
                logits = self.forward(x, attention_mask)
                
                # Apply temperature and top-p sampling
                logits = logits / temperature
                if top_p < 1.0:
                    logits = self._top_p_filtering(logits, top_p)
                
                # Sample new tokens
                probs = F.softmax(logits, dim=-1)
                x_new = torch.multinomial(probs.view(-1, probs.size(-1)), 1)
                x_new = x_new.view(batch_size, seq_len)
                
                # Determine which positions to unmask
                if t > 0:
                    unmask_prob = 1.0 / (t + 1)
                    unmask_positions = (
                        (x == self.tokenizer.mask_token_id) & 
                        (torch.rand_like(x, dtype=torch.float) < unmask_prob) &
                        ~extended_src_mask
                    )
                else:
                    # Final step: unmask all remaining positions
                    unmask_positions = (x == self.tokenizer.mask_token_id) & ~extended_src_mask
                
                # Update tokens
                x = torch.where(unmask_positions, x_new, x)
        
        return x
    
    def _top_p_filtering(self, logits: torch.Tensor, top_p: float) -> torch.Tensor:
        """Apply top-p (nucleus) filtering to logits."""
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        
        # Find cutoff position
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        
        # Create mask and apply
        indices_to_remove = sorted_indices_to_remove.scatter(
            -1, sorted_indices, sorted_indices_to_remove
        )
        logits.masked_fill_(indices_to_remove, float('-inf'))
        
        return logits


def adapt_ar_model_to_diffusion(
    model_name_or_path: str,
    tokenizer,
    device: str = "cuda",
    anneal_steps: int = 10000,
    enable_shift: bool = True,
    memory_module: Optional[nn.Module] = None
) -> ARToDiffusionAdapter:
    """
    Convenience function to create an AR to diffusion adapter.
    
    Args:
        model_name_or_path: Pretrained model name or path
        tokenizer: Tokenizer for the model
        device: Device to use
        anneal_steps: Number of steps for attention mask annealing
        enable_shift: Whether to enable shift operation
        memory_module: Optional memory augmentation module
        
    Returns:
        Configured ARToDiffusionAdapter
    """
    adapter = ARToDiffusionAdapter(
        model_name_or_path=model_name_or_path,
        tokenizer=tokenizer,
        device=device,
        anneal_steps=anneal_steps,
        enable_shift=enable_shift,
        memory_module=memory_module
    )
    
    logger.info(f"Successfully adapted {model_name_or_path} to diffusion model")
    logger.info(f"Model type: {adapter.config.model_type}")
    logger.info(f"Vocabulary size: {len(tokenizer)}")
    logger.info(f"Attention annealing steps: {anneal_steps}")
    
    return adapter