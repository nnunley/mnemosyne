"""
Mercury main diffusion model class.
Combines NoiseSchedule and Transformer for diffusion-based language generation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Union

from .diffusion import NoiseSchedule
from .transformer import MercuryTransformer
from ..config import ModelConfig
from ..utils import (ValidationError, move_to_device, IntelligentTextChunker, 
                     ConversationalContext, TextChunk)


class MercuryModel(nn.Module):
    """
    Main Mercury diffusion language model.
    Combines noise scheduling with transformer architecture for parallel generation.
    """

    def __init__(
        self,
        config: Union[ModelConfig, None] = None,
        vocab_size: int = None,
        d_model: int = None,
        num_layers: int = None,
        num_heads: int = None,
        max_seq_len: int = None,
        timesteps: int = None,
        schedule_type: str = None,
        dropout: float = None,
        beta_start: float = None,
        beta_end: float = None,
    ):
        """
        Initialize Mercury diffusion model.

        Args:
            config: ModelConfig instance (preferred)
            vocab_size: Vocabulary size (fallback)
            d_model: Model dimension (fallback)
            num_layers: Number of transformer layers (fallback)
            num_heads: Number of attention heads (fallback)
            max_seq_len: Maximum sequence length (fallback)
            timesteps: Number of diffusion timesteps (fallback)
            schedule_type: Noise schedule type (fallback)
            dropout: Dropout probability (fallback)
            beta_start: Beta start value (fallback)
            beta_end: Beta end value (fallback)
        """
        super().__init__()
        
        # Use config if provided, otherwise use individual parameters
        if config is not None:
            config.validate()
            self.vocab_size = config.vocab_size
            self.d_model = config.d_model
            self.num_layers = config.num_layers
            self.num_heads = config.num_heads
            self.max_seq_len = config.max_seq_len
            self.timesteps = config.timesteps
            self.schedule_type = config.schedule_type
            self.dropout = config.dropout
            self.beta_start = config.beta_start
            self.beta_end = config.beta_end
        else:
            # Fallback to individual parameters with defaults
            default_config = ModelConfig()
            self.vocab_size = vocab_size or default_config.vocab_size
            self.d_model = d_model or default_config.d_model
            self.num_layers = num_layers or default_config.num_layers
            self.num_heads = num_heads or default_config.num_heads
            self.max_seq_len = max_seq_len or default_config.max_seq_len
            self.timesteps = timesteps or default_config.timesteps
            self.schedule_type = schedule_type or default_config.schedule_type
            self.dropout = dropout or default_config.dropout
            self.beta_start = beta_start or default_config.beta_start
            self.beta_end = beta_end or default_config.beta_end

        # Noise schedule for diffusion process
        self.noise_schedule = NoiseSchedule(
            timesteps=self.timesteps, 
            schedule_type=self.schedule_type,
            beta_start=self.beta_start,
            beta_end=self.beta_end
        )

        # Transformer backbone
        self.transformer = MercuryTransformer(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            max_seq_len=self.max_seq_len,
            dropout=self.dropout,
        )

    def forward(self, input_ids: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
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
            all_embeddings = (
                self.transformer.token_embeddings.weight
            )  # (vocab, d_model)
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
        prompt_tokens: torch.Tensor = None,
        prompt_length: int = None,
    ) -> torch.Tensor:
        """
        Generate samples using diffusion sampling with optional prompt conditioning.

        Args:
            batch_size: Number of samples to generate
            seq_len: Sequence length
            num_steps: Number of denoising steps
            temperature: Sampling temperature
            prompt_tokens: Optional prompt tokens of shape (batch_size, prompt_len)
            prompt_length: Length of the prompt (if None, inferred from prompt_tokens)

        Returns:
            Generated token IDs of shape (batch_size, seq_len)
        """
        device = next(self.parameters()).device

        # Handle prompt conditioning
        if prompt_tokens is not None:
            # Validate prompt
            if prompt_tokens.device != device:
                prompt_tokens = prompt_tokens.to(device)
            
            if prompt_length is None:
                prompt_length = prompt_tokens.shape[1]
            
            # Ensure prompt fits in sequence
            if prompt_length >= seq_len:
                raise ValueError(f"Prompt length ({prompt_length}) must be less than sequence length ({seq_len})")
            
            # Expand prompt to batch size if needed
            if prompt_tokens.shape[0] == 1 and batch_size > 1:
                prompt_tokens = prompt_tokens.expand(batch_size, -1)
            elif prompt_tokens.shape[0] != batch_size:
                raise ValueError(f"Prompt batch size ({prompt_tokens.shape[0]}) must match requested batch size ({batch_size})")

        # Start from random noise (random tokens)
        current_tokens = torch.randint(
            0, self.vocab_size, (batch_size, seq_len), device=device
        )
        
        # Apply prompt conditioning if provided
        if prompt_tokens is not None:
            current_tokens[:, :prompt_length] = prompt_tokens[:, :prompt_length]

        # Denoising schedule
        step_size = max(1, self.timesteps // num_steps)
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
                new_tokens = torch.multinomial(
                    probs.view(-1, self.vocab_size), num_samples=1
                ).view(batch_size, seq_len)
                
                # Preserve prompt conditioning during denoising
                if prompt_tokens is not None:
                    current_tokens = new_tokens.clone()
                    current_tokens[:, :prompt_length] = prompt_tokens[:, :prompt_length]
                else:
                    current_tokens = new_tokens

        return current_tokens

    def continue_text(
        self,
        prompt_text: str,
        tokenizer,
        max_new_tokens: int = 100,
        num_steps: int = 50,
        temperature: float = 1.0,
        batch_size: int = 1,
    ) -> str:
        """
        Continue text from a prompt string.
        
        Args:
            prompt_text: Input text to continue
            tokenizer: Tokenizer instance (must have encode/decode methods)
            max_new_tokens: Maximum number of new tokens to generate
            num_steps: Number of diffusion denoising steps
            temperature: Sampling temperature
            batch_size: Number of completions to generate
            
        Returns:
            Generated continuation text
        """
        # Tokenize prompt
        prompt_tokens = tokenizer.encode(prompt_text, return_tensors="pt")
        prompt_length = prompt_tokens.shape[1]
        
        # Calculate total sequence length
        total_seq_len = prompt_length + max_new_tokens
        
        # Ensure we don't exceed model limits
        if total_seq_len > self.max_seq_len:
            # Truncate prompt if necessary
            max_prompt_len = self.max_seq_len - max_new_tokens
            if max_prompt_len <= 0:
                raise ValueError(f"max_new_tokens ({max_new_tokens}) too large for model max_seq_len ({self.max_seq_len})")
            prompt_tokens = prompt_tokens[:, -max_prompt_len:]
            prompt_length = prompt_tokens.shape[1]
            total_seq_len = prompt_length + max_new_tokens
        
        # Generate continuation
        generated_tokens = self.sample(
            batch_size=batch_size,
            seq_len=total_seq_len,
            num_steps=num_steps,
            temperature=temperature,
            prompt_tokens=prompt_tokens,
            prompt_length=prompt_length,
        )
        
        # Extract only the new tokens (after prompt)
        new_tokens = generated_tokens[:, prompt_length:]
        
        # Decode to text
        if batch_size == 1:
            continuation = tokenizer.decode(new_tokens[0], skip_special_tokens=True)
            return continuation
        else:
            continuations = []
            for i in range(batch_size):
                continuation = tokenizer.decode(new_tokens[i], skip_special_tokens=True)
                continuations.append(continuation)
            return continuations

    def generate_long_text(
        self,
        prompt_text: str,
        tokenizer,
        target_length: int = 2048,
        chunk_size: int = 512,
        overlap_size: int = 64,
        num_steps: int = 50,
        temperature: float = 1.0,
        preserve_context: bool = True,
    ) -> str:
        """
        Generate long text using intelligent chunking with context preservation.
        
        Args:
            prompt_text: Initial prompt text
            tokenizer: Tokenizer instance
            target_length: Target length in tokens
            chunk_size: Size of each generation chunk
            overlap_size: Overlap between chunks for context
            num_steps: Diffusion denoising steps
            temperature: Sampling temperature
            preserve_context: Whether to preserve context between chunks
            
        Returns:
            Generated long text
        """
        if target_length <= self.max_seq_len:
            return self.continue_text(
                prompt_text=prompt_text,
                tokenizer=tokenizer,
                max_new_tokens=target_length,
                num_steps=num_steps,
                temperature=temperature
            )
        
        generated_text = prompt_text
        remaining_tokens = target_length
        
        while remaining_tokens > 0:
            tokens_to_generate = min(remaining_tokens, chunk_size)
            
            if preserve_context:
                context_start = max(0, len(generated_text) - overlap_size * 10)
                context_prompt = generated_text[context_start:]
            else:
                context_prompt = generated_text
            
            chunk_continuation = self.continue_text(
                prompt_text=context_prompt,
                tokenizer=tokenizer,
                max_new_tokens=tokens_to_generate,
                num_steps=num_steps,
                temperature=temperature
            )
            
            if preserve_context and len(generated_text) > len(prompt_text):
                generated_text += chunk_continuation
            else:
                generated_text = context_prompt + chunk_continuation
                
            remaining_tokens -= tokens_to_generate
            
            if len(chunk_continuation.strip()) == 0:
                break
                
        return generated_text
    
    def conversational_generate(
        self,
        user_input: str,
        tokenizer,
        context: ConversationalContext,
        max_response_length: int = 512,
        num_steps: int = 50,
        temperature: float = 1.0,
        use_chunking: bool = True,
    ) -> str:
        """
        Generate conversational response with context awareness.
        
        Args:
            user_input: User's input text
            tokenizer: Tokenizer instance
            context: Conversational context manager
            max_response_length: Maximum response length
            num_steps: Diffusion denoising steps
            temperature: Sampling temperature
            use_chunking: Whether to use chunking for long responses
            
        Returns:
            Generated response text
        """
        contextual_prompt = context.get_context_for_generation(user_input)
        
        if use_chunking and max_response_length > self.max_seq_len:
            response = self.generate_long_text(
                prompt_text=contextual_prompt,
                tokenizer=tokenizer,
                target_length=max_response_length,
                num_steps=num_steps,
                temperature=temperature
            )
            
            response = response[len(contextual_prompt):].strip()
        else:
            response = self.continue_text(
                prompt_text=contextual_prompt,
                tokenizer=tokenizer,
                max_new_tokens=max_response_length,
                num_steps=num_steps,
                temperature=temperature
            )
        
        context.add_turn(user_input, response)
        return response
    
    def chunk_and_generate(
        self,
        text_chunks: list[TextChunk],
        tokenizer,
        generation_length: int = 256,
        num_steps: int = 50,
        temperature: float = 1.0,
    ) -> list[str]:
        """
        Generate text for multiple chunks with context preservation.
        
        Args:
            text_chunks: List of text chunks to process
            tokenizer: Tokenizer instance
            generation_length: Length to generate for each chunk
            num_steps: Diffusion denoising steps
            temperature: Sampling temperature
            
        Returns:
            List of generated texts for each chunk
        """
        generated_chunks = []
        
        for chunk in text_chunks:
            contextual_text = chunk.get_contextual_text()
            
            generated = self.continue_text(
                prompt_text=contextual_text,
                tokenizer=tokenizer,
                max_new_tokens=generation_length,
                num_steps=num_steps,
                temperature=temperature
            )
            
            generated_chunks.append(generated)
            
        return generated_chunks

    def to(self, device):
        """Override to method to ensure noise schedule tensors are moved."""
        super().to(device)
        # Move noise schedule tensors to the same device
        if hasattr(self.noise_schedule, "_betas"):
            self.noise_schedule._betas = self.noise_schedule._betas.to(device)
            self.noise_schedule._alphas = self.noise_schedule._alphas.to(device)
            self.noise_schedule._alpha_bar = self.noise_schedule._alpha_bar.to(device)
        return self
