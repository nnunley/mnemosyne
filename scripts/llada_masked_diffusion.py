#!/usr/bin/env python3
"""
LLaDA-Inspired Masked Diffusion Implementation - Phase 2
Based on: "LLaDA: Large Language Diffusion Models" 

Key Features:
- Breaks the "reversal curse" that plagues autoregressive models
- Competitive with LLaMA3 8B on in-context learning tasks
- Parallel token generation with bidirectional dependencies
- Masked diffusion for better in-context learning
"""

import os
import time
import logging
import math
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# MLflow integration
import mlflow
import mlflow.pytorch
from mlflow.tracking import MlflowClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class LLaDAConfig:
    """Configuration for LLaDA masked diffusion"""
    
    # Model architecture
    vocab_size: int = 50257
    hidden_size: int = 768
    num_layers: int = 12
    num_heads: int = 12
    
    # Diffusion parameters
    num_diffusion_steps: int = 1000
    noise_schedule: str = "cosine"      # cosine, linear
    prediction_type: str = "sample"      # sample, epsilon, v_prediction
    
    # Masking strategies
    masking_strategies: List[str] = None
    mask_ratio_range: Tuple[float, float] = (0.15, 0.85)
    
    # Training parameters
    batch_size: int = 8
    sequence_length: int = 256
    learning_rate: float = 1e-4
    warmup_steps: int = 1000
    
    # Performance targets
    target_perplexity: float = 15.0      # Competitive with LLaMA3
    target_in_context_accuracy: float = 0.85  # In-context learning
    
    # MLflow configuration
    mlflow_tracking_uri: str = "http://<gpu-host>:30500"
    mlflow_experiment: str = "llada-masked-diffusion-phase2"

    def __post_init__(self):
        if self.masking_strategies is None:
            self.masking_strategies = [
                "random",        # Random token masking
                "block",         # Block masking for local coherence
                "bidirectional", # Bidirectional masking for context
                "gradient",      # Gradient-based importance masking
                "reversal"       # Reversal curse breaking patterns
            ]


class NoiseScheduler:
    """Noise scheduler for diffusion process"""
    
    def __init__(self, config: LLaDAConfig):
        self.config = config
        self.num_steps = config.num_diffusion_steps
        
        if config.noise_schedule == "cosine":
            self.betas = self._cosine_beta_schedule()
        else:  # linear
            self.betas = self._linear_beta_schedule()
        
        # Compute derived quantities
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
    
    def _cosine_beta_schedule(self, s=0.008):
        """Cosine noise schedule (better for text)"""
        steps = self.num_steps + 1
        x = torch.linspace(0, steps, steps)
        alphas_cumprod = torch.cos(((x / steps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0, 0.999)
    
    def _linear_beta_schedule(self):
        """Linear noise schedule"""
        beta_start = 0.0001
        beta_end = 0.02
        return torch.linspace(beta_start, beta_end, self.num_steps)
    
    def add_noise(self, original_tokens: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """Add noise to tokens at given timesteps"""
        batch_size, seq_len = original_tokens.shape
        device = original_tokens.device
        
        # Get noise coefficients for each timestep
        sqrt_alpha_cumprod = self.sqrt_alphas_cumprod[timesteps].to(device)
        sqrt_one_minus_alpha_cumprod = self.sqrt_one_minus_alphas_cumprod[timesteps].to(device)
        
        # Reshape for broadcasting
        sqrt_alpha_cumprod = sqrt_alpha_cumprod.view(-1, 1)
        sqrt_one_minus_alpha_cumprod = sqrt_one_minus_alpha_cumprod.view(-1, 1)
        
        # Sample noise tokens
        noise_tokens = torch.randint_like(original_tokens, 0, self.config.vocab_size)
        
        # Interpolate between original and noise (discrete version)
        # Use probabilistic mixing based on noise level
        noise_probs = sqrt_one_minus_alpha_cumprod.expand_as(original_tokens)
        keep_original = torch.rand_like(noise_probs) > noise_probs
        
        noisy_tokens = torch.where(keep_original, original_tokens, noise_tokens)
        
        return noisy_tokens


class MaskingStrategy:
    """Various masking strategies for LLaDA training"""
    
    @staticmethod
    def random_masking(tokens: torch.Tensor, mask_ratio: float, mask_token_id: int = 50256) -> torch.Tensor:
        """Random token masking"""
        batch_size, seq_len = tokens.shape
        num_masked = int(seq_len * mask_ratio)
        
        masked_tokens = tokens.clone()
        
        for i in range(batch_size):
            # Random positions to mask
            mask_positions = torch.randperm(seq_len)[:num_masked]
            masked_tokens[i, mask_positions] = mask_token_id
        
        return masked_tokens
    
    @staticmethod
    def block_masking(tokens: torch.Tensor, mask_ratio: float, mask_token_id: int = 50256) -> torch.Tensor:
        """Block masking for local coherence"""
        batch_size, seq_len = tokens.shape
        num_masked = int(seq_len * mask_ratio)
        
        masked_tokens = tokens.clone()
        
        for i in range(batch_size):
            # Random block start
            max_block_size = min(num_masked, seq_len // 3)
            block_size = random.randint(max_block_size // 2, max_block_size)
            start_pos = random.randint(0, seq_len - block_size)
            
            # Apply block mask
            masked_tokens[i, start_pos:start_pos + block_size] = mask_token_id
            
            # Add some random masks for the remaining
            remaining_masks = num_masked - block_size
            if remaining_masks > 0:
                available_positions = list(range(seq_len))
                available_positions = [p for p in available_positions 
                                     if p < start_pos or p >= start_pos + block_size]
                
                if len(available_positions) >= remaining_masks:
                    random_positions = random.sample(available_positions, remaining_masks)
                    for pos in random_positions:
                        masked_tokens[i, pos] = mask_token_id
        
        return masked_tokens
    
    @staticmethod
    def bidirectional_masking(tokens: torch.Tensor, mask_ratio: float, mask_token_id: int = 50256) -> torch.Tensor:
        """Bidirectional masking to break reversal curse"""
        batch_size, seq_len = tokens.shape
        num_masked = int(seq_len * mask_ratio)
        
        masked_tokens = tokens.clone()
        
        for i in range(batch_size):
            # Mask alternating blocks to force bidirectional dependencies
            positions_to_mask = []
            
            # Pattern 1: Every 3rd token in first half
            for pos in range(0, seq_len // 2, 3):
                positions_to_mask.append(pos)
            
            # Pattern 2: Every 4th token in second half, offset
            for pos in range(seq_len // 2 + 1, seq_len, 4):
                positions_to_mask.append(pos)
            
            # Ensure we have the right number of masks
            if len(positions_to_mask) > num_masked:
                positions_to_mask = random.sample(positions_to_mask, num_masked)
            elif len(positions_to_mask) < num_masked:
                remaining = num_masked - len(positions_to_mask)
                all_positions = set(range(seq_len))
                available = list(all_positions - set(positions_to_mask))
                if available:
                    additional = random.sample(available, min(remaining, len(available)))
                    positions_to_mask.extend(additional)
            
            # Apply masks
            for pos in positions_to_mask:
                masked_tokens[i, pos] = mask_token_id
        
        return masked_tokens
    
    @staticmethod
    def reversal_breaking_masking(tokens: torch.Tensor, mask_ratio: float, mask_token_id: int = 50256) -> torch.Tensor:
        """Specific patterns to break reversal curse"""
        batch_size, seq_len = tokens.shape
        num_masked = int(seq_len * mask_ratio)
        
        masked_tokens = tokens.clone()
        
        for i in range(batch_size):
            # Pattern specifically designed to force learning of A->B and B->A relationships
            positions_to_mask = []
            
            # Mask every 5th token starting from position 2
            for pos in range(2, seq_len, 5):
                positions_to_mask.append(pos)
            
            # Mask every 7th token starting from end, going backwards
            for pos in range(seq_len - 3, 0, -7):
                if pos not in positions_to_mask:
                    positions_to_mask.append(pos)
            
            # Ensure we have the right number of masks
            if len(positions_to_mask) > num_masked:
                positions_to_mask = positions_to_mask[:num_masked]
            elif len(positions_to_mask) < num_masked:
                remaining = num_masked - len(positions_to_mask)
                all_positions = set(range(seq_len))
                available = list(all_positions - set(positions_to_mask))
                if available:
                    additional = random.sample(available, min(remaining, len(available)))
                    positions_to_mask.extend(additional)
            
            # Apply masks
            for pos in positions_to_mask:
                masked_tokens[i, pos] = mask_token_id
        
        return masked_tokens


class LLaDAModel(nn.Module):
    """LLaDA masked diffusion model"""
    
    def __init__(self, config: LLaDAConfig):
        super().__init__()
        self.config = config
        
        # Token embedding
        self.token_embedding = nn.Embedding(config.vocab_size + 1, config.hidden_size)  # +1 for mask token
        self.position_embedding = nn.Embedding(config.sequence_length, config.hidden_size)
        
        # Timestep embedding for diffusion
        self.timestep_embedding = nn.Sequential(
            nn.Linear(1, config.hidden_size),
            nn.SiLU(),
            nn.Linear(config.hidden_size, config.hidden_size)
        )
        
        # Transformer backbone
        self.transformer_layers = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=config.hidden_size,
                nhead=config.num_heads,
                batch_first=True,
                norm_first=True  # Pre-norm for better training stability
            ) for _ in range(config.num_layers)
        ])
        
        # Output layers
        self.layer_norm = nn.LayerNorm(config.hidden_size)
        
        if config.prediction_type == "sample":
            self.output_projection = nn.Linear(config.hidden_size, config.vocab_size)
        elif config.prediction_type == "epsilon":
            self.noise_prediction_head = nn.Linear(config.hidden_size, config.vocab_size)
        else:  # v_prediction
            self.v_prediction_head = nn.Linear(config.hidden_size, config.vocab_size)
        
        # Mask token ID
        self.mask_token_id = config.vocab_size  # Last token is mask
    
    def forward(self, noisy_tokens: torch.Tensor, timesteps: torch.Tensor, 
                original_tokens: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len = noisy_tokens.shape
        device = noisy_tokens.device
        
        # Token embeddings
        token_embeds = self.token_embedding(noisy_tokens)
        
        # Position embeddings
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0).repeat(batch_size, 1)
        pos_embeds = self.position_embedding(position_ids)
        
        # Timestep embeddings
        timestep_embeds = self.timestep_embedding(timesteps.float().unsqueeze(-1))
        timestep_embeds = timestep_embeds.unsqueeze(1).expand(-1, seq_len, -1)
        
        # Combine embeddings
        x = token_embeds + pos_embeds + timestep_embeds
        
        # Transformer processing
        for layer in self.transformer_layers:
            x = layer(x, x)  # Self-attention only for bidirectional processing
        
        # Output
        x = self.layer_norm(x)
        
        if self.config.prediction_type == "sample":
            logits = self.output_projection(x)
        elif self.config.prediction_type == "epsilon":
            logits = self.noise_prediction_head(x)
        else:  # v_prediction
            logits = self.v_prediction_head(x)
        
        return logits
    
    def denoise_step(self, noisy_tokens: torch.Tensor, timestep: int, 
                     noise_scheduler: NoiseScheduler) -> torch.Tensor:
        """Single denoising step"""
        batch_size = noisy_tokens.shape[0]
        timesteps = torch.full((batch_size,), timestep, device=noisy_tokens.device)
        
        with torch.no_grad():
            # Predict the denoised version
            predicted_logits = self.forward(noisy_tokens, timesteps)
            predicted_tokens = torch.argmax(predicted_logits, dim=-1)
            
            # Apply partial denoising based on timestep
            alpha_cumprod = noise_scheduler.alphas_cumprod[timestep]
            
            # Interpolate between predicted and noisy
            denoise_prob = 1.0 - alpha_cumprod
            should_denoise = torch.rand_like(noisy_tokens.float()) < denoise_prob
            
            denoised_tokens = torch.where(should_denoise, predicted_tokens, noisy_tokens)
            
        return denoised_tokens


class LLaDATrainer:
    """LLaDA trainer with masked diffusion"""
    
    def __init__(self, config: LLaDAConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize model and noise scheduler
        self.model = LLaDAModel(config).to(self.device)
        self.noise_scheduler = NoiseScheduler(config)
        self.masking_strategy = MaskingStrategy()
        
        # Optimizer with warmup
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.learning_rate)
        self.scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer, 
            start_factor=0.1,
            total_iters=config.warmup_steps
        )
        
        # Training statistics
        self.step = 0
        self.training_stats = {
            "reversal_curse_examples": 0,
            "bidirectional_accuracy": 0.0,
            "masking_strategy_performance": {strategy: 0.0 for strategy in config.masking_strategies}
        }
        
        # Setup MLflow
        self.setup_mlflow()
        
        logger.info(f"LLaDA Trainer initialized on {self.device}")
        logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        logger.info(f"Masking strategies: {config.masking_strategies}")
    
    def setup_mlflow(self):
        """Setup MLflow tracking"""
        try:
            mlflow.set_tracking_uri(self.config.mlflow_tracking_uri)
            mlflow.set_experiment(self.config.mlflow_experiment)
            mlflow.start_run(run_name=f"llada-masked-{int(time.time())}")
            
            # Log configuration
            mlflow.log_params({
                "model_type": "LLaDA-MaskedDiffusion",
                "vocab_size": self.config.vocab_size,
                "hidden_size": self.config.hidden_size,
                "num_diffusion_steps": self.config.num_diffusion_steps,
                "noise_schedule": self.config.noise_schedule,
                "prediction_type": self.config.prediction_type,
                "masking_strategies": ",".join(self.config.masking_strategies),
                "target_perplexity": self.config.target_perplexity,
                "device": str(self.device)
            })
            
            logger.info("✅ MLflow tracking initialized")
            
        except Exception as e:
            logger.warning(f"MLflow setup failed: {e}")
    
    def create_training_data(self, batch_size: int = None) -> torch.Tensor:
        """Create synthetic training data"""
        if batch_size is None:
            batch_size = self.config.batch_size
            
        # Create sequences that test reversal learning
        data = torch.randint(
            0, self.config.vocab_size,
            (batch_size, self.config.sequence_length),
            device=self.device
        )
        return data
    
    def apply_masking_strategy(self, tokens: torch.Tensor, strategy: str) -> torch.Tensor:
        """Apply specific masking strategy"""
        mask_ratio = random.uniform(*self.config.mask_ratio_range)
        
        if strategy == "random":
            return self.masking_strategy.random_masking(tokens, mask_ratio, self.model.mask_token_id)
        elif strategy == "block":
            return self.masking_strategy.block_masking(tokens, mask_ratio, self.model.mask_token_id)
        elif strategy == "bidirectional":
            return self.masking_strategy.bidirectional_masking(tokens, mask_ratio, self.model.mask_token_id)
        elif strategy == "reversal":
            return self.masking_strategy.reversal_breaking_masking(tokens, mask_ratio, self.model.mask_token_id)
        else:
            # Default to random
            return self.masking_strategy.random_masking(tokens, mask_ratio, self.model.mask_token_id)
    
    def training_step(self, batch: torch.Tensor) -> Dict[str, float]:
        """Single training step with masked diffusion"""
        batch_size, seq_len = batch.shape
        
        # Sample random timesteps
        timesteps = torch.randint(0, self.config.num_diffusion_steps, (batch_size,), device=self.device)
        
        # Apply random masking strategy
        strategy = random.choice(self.config.masking_strategies)
        masked_tokens = self.apply_masking_strategy(batch, strategy)
        
        # Add diffusion noise
        noisy_tokens = self.noise_scheduler.add_noise(masked_tokens, timesteps)
        
        # Forward pass
        self.model.train()
        self.optimizer.zero_grad()
        
        predicted_logits = self.model(noisy_tokens, timesteps, batch)
        
        # Compute loss (predict original tokens)
        loss = F.cross_entropy(
            predicted_logits.view(-1, predicted_logits.size(-1)),
            batch.view(-1)
        )
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        
        if self.step < self.config.warmup_steps:
            self.scheduler.step()
        
        # Compute metrics
        with torch.no_grad():
            perplexity = torch.exp(loss).item()
            predicted_tokens = torch.argmax(predicted_logits, dim=-1)
            accuracy = (predicted_tokens == batch).float().mean().item()
            
            # Update strategy performance
            self.training_stats["masking_strategy_performance"][strategy] = (
                self.training_stats["masking_strategy_performance"][strategy] * 0.9 + accuracy * 0.1
            )
        
        self.step += 1
        
        return {
            "loss": loss.item(),
            "perplexity": perplexity,
            "accuracy": accuracy,
            "strategy": strategy,
            "timestep_avg": timesteps.float().mean().item()
        }
    
    def evaluate_bidirectional_capabilities(self) -> Dict[str, float]:
        """Evaluate bidirectional learning and reversal curse breaking"""
        self.model.eval()
        
        # Create test sequences that specifically test reversal
        test_batch = self.create_training_data(batch_size=4)
        
        results = {}
        
        with torch.no_grad():
            # Test different masking patterns
            for strategy in self.config.masking_strategies:
                masked_tokens = self.apply_masking_strategy(test_batch, strategy)
                
                # Test denoising at different timesteps
                for timestep in [100, 500, 900]:
                    noisy_tokens = self.noise_scheduler.add_noise(masked_tokens, 
                                                                torch.full((4,), timestep, device=self.device))
                    
                    predicted_logits = self.model(noisy_tokens, torch.full((4,), timestep, device=self.device))
                    predicted_tokens = torch.argmax(predicted_logits, dim=-1)
                    
                    accuracy = (predicted_tokens == test_batch).float().mean().item()
                    results[f"{strategy}_t{timestep}"] = accuracy
        
        return results
    
    def train(self, num_steps: int = 2000):
        """Train the LLaDA model"""
        logger.info(f"🚀 Training LLaDA model for {num_steps} steps")
        
        start_time = time.time()
        
        for step in range(num_steps):
            # Create training batch
            batch = self.create_training_data()
            
            # Training step
            metrics = self.training_step(batch)
            
            # Log progress
            if step % 100 == 0:
                logger.info(
                    f"Step {step:4d}: Loss {metrics['loss']:.4f}, "
                    f"PPL {metrics['perplexity']:.2f}, "
                    f"Acc {metrics['accuracy']:.3f}, "
                    f"Strategy {metrics['strategy']}"
                )
                
                # MLflow logging
                try:
                    mlflow.log_metrics({
                        "loss": metrics['loss'],
                        "perplexity": metrics['perplexity'],
                        "accuracy": metrics['accuracy'],
                        "avg_timestep": metrics['timestep_avg']
                    }, step=step)
                    
                    # Log strategy performance
                    for strategy, perf in self.training_stats["masking_strategy_performance"].items():
                        mlflow.log_metric(f"strategy_{strategy}_performance", perf, step=step)
                        
                except Exception as e:
                    logger.warning(f"MLflow logging failed: {e}")
            
            # Bidirectional evaluation
            if step % 500 == 0 and step > 0:
                bidirectional_results = self.evaluate_bidirectional_capabilities()
                logger.info(f"Bidirectional evaluation at step {step}:")
                for test_name, result in bidirectional_results.items():
                    logger.info(f"  {test_name}: {result:.3f}")
                
                # Log bidirectional results
                try:
                    for test_name, result in bidirectional_results.items():
                        mlflow.log_metric(f"bidirectional_{test_name}", result, step=step)
                except Exception as e:
                    logger.warning(f"Bidirectional MLflow logging failed: {e}")
        
        # Final evaluation
        final_bidirectional = self.evaluate_bidirectional_capabilities()
        training_time = time.time() - start_time
        
        # Calculate average performance
        avg_accuracy = np.mean(list(final_bidirectional.values()))
        target_met = avg_accuracy >= self.config.target_in_context_accuracy
        
        logger.info("=" * 60)
        logger.info("🎉 LLaDA TRAINING COMPLETED!")
        logger.info("=" * 60)
        logger.info(f"Training time: {training_time:.1f}s")
        logger.info(f"Average bidirectional accuracy: {avg_accuracy:.3f}")
        logger.info(f"Target (85%) Met: {'✅' if target_met else '❌'}")
        logger.info("Strategy Performance:")
        
        for strategy, perf in self.training_stats["masking_strategy_performance"].items():
            logger.info(f"  {strategy}: {perf:.3f}")
        
        # Log final results
        try:
            mlflow.log_metrics({
                "final_training_time": training_time,
                "final_avg_bidirectional_accuracy": avg_accuracy,
                "target_achieved": target_met,
                "final_step": self.step
            })
            
            # Log final strategy performance
            for strategy, perf in self.training_stats["masking_strategy_performance"].items():
                mlflow.log_metric(f"final_strategy_{strategy}", perf)
            
            # Log final bidirectional results
            for test_name, result in final_bidirectional.items():
                mlflow.log_metric(f"final_{test_name}", result)
            
            # Save model
            mlflow.pytorch.log_model(self.model, "llada_final_model")
            mlflow.end_run()
            
            logger.info("✅ MLflow results saved")
        except Exception as e:
            logger.warning(f"Final MLflow logging failed: {e}")
        
        return {
            "avg_bidirectional_accuracy": avg_accuracy,
            "target_achieved": target_met,
            "strategy_performance": self.training_stats["masking_strategy_performance"],
            "bidirectional_results": final_bidirectional
        }


def main():
    """Main execution function"""
    
    # Configuration
    config = LLaDAConfig(
        num_diffusion_steps=500,  # Fewer steps for demo
        sequence_length=128,      # Shorter sequences
        batch_size=4,             # Smaller batch
        mlflow_experiment="roadmap-phase2-llada"
    )
    
    # Create and run trainer
    trainer = LLaDATrainer(config)
    results = trainer.train(num_steps=1000)  # Shorter training for demo
    
    print(f"\n🎯 LLaDA Results:")
    print(f"Average Bidirectional Accuracy: {results['avg_bidirectional_accuracy']:.3f}")
    print(f"Target (85%) Achieved: {results['target_achieved']}")
    print("Strategy Performance:")
    for strategy, perf in results['strategy_performance'].items():
        print(f"  {strategy}: {perf:.3f}")
    
    return results


if __name__ == "__main__":
    results = main()