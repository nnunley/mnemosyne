"""
Universal SEDD Trainer with Strategy Pattern.

Consolidates all training logic from 16+ training scripts into a single,
maintainable system with pluggable strategies for different execution modes.
"""

import logging
import os
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

from src.config.training_config import TrainingConfigComplete
from src.data.exercism_dataset import ExercismDataset
from src.models.diffusion import NoiseSchedule
from src.models.sedd_losses import ConcreteScoreNetwork
from src.models.sedd_sampling import SEDDSampler

logger = logging.getLogger(__name__)


class TrainingStrategy(ABC):
    """Abstract base class for different training execution strategies."""
    
    @abstractmethod
    def setup_environment(self, config: TrainingConfigComplete) -> Dict[str, Any]:
        """Setup the training environment and return context info."""
        pass
    
    @abstractmethod
    def create_model(self, config: TrainingConfigComplete, device: torch.device) -> torch.nn.Module:
        """Create and configure the model for this strategy."""
        pass
    
    @abstractmethod
    def create_dataloader(self, dataset, config: TrainingConfigComplete, **kwargs) -> DataLoader:
        """Create the appropriate dataloader for this strategy."""
        pass
    
    @abstractmethod
    def setup_monitoring(self, config: TrainingConfigComplete) -> Optional[Any]:
        """Setup monitoring/tracking for this strategy."""
        pass
    
    @abstractmethod
    def report_metrics(self, metrics: Dict[str, Any], step: int) -> None:
        """Report training metrics."""
        pass
    
    @abstractmethod
    def save_checkpoint(self, model, optimizer, scheduler, step: int, epoch: int, config: TrainingConfigComplete) -> None:
        """Save model checkpoint."""
        pass


class SEDDTrainer:
    """Universal SEDD trainer that works with different execution strategies."""
    
    def __init__(self, strategy: TrainingStrategy, config: TrainingConfigComplete):
        self.strategy = strategy
        self.config = config
        self.logger = logging.getLogger(__name__)
        
    def train(self) -> Dict[str, Any]:
        """Main training loop."""
        self.logger.info(f"🚀 Starting SEDD training with {type(self.strategy).__name__}")
        self.logger.info(f"📊 Experiment: {self.config.experiment.name}")
        self.logger.info(f"🔧 Model: {self.config.model.type}")
        self.logger.info(f"📚 Dataset: {self.config.dataset.name}")
        self.logger.info(f"🎯 Training for {self.config.training.max_steps} steps")
        
        # Setup environment (device, distributed context, etc.)
        env_context = self.strategy.setup_environment(self.config)
        device = env_context['device']
        
        # Initialize tokenizer
        tokenizer = GPT2TokenizerFast.from_pretrained(self.config.dataset.tokenizer)
        tokenizer.pad_token = tokenizer.eos_token
        
        # Create dataset
        self.logger.info(f"Loading {self.config.dataset.name} dataset...")
        
        # Use the data path from cache_dir if it points to a file, otherwise use default path
        data_path = self.config.dataset.cache_dir
        if data_path.is_dir():
            data_path = data_path / "exercism_training_data.json"
        
        dataset = ExercismDataset(
            data_path=str(data_path),
            split="train",  # Always use train split for training
            tokenizer_name=self.config.dataset.tokenizer,
            max_length=self.config.dataset.max_length,
            min_length=self.config.dataset.min_length,
            programming_languages=self.config.dataset.programming_languages,
            natural_languages=getattr(self.config.dataset, 'natural_languages', ['en']),
            paradigms=self.config.dataset.paradigms,
            cache_dir=self.config.dataset.cache_dir
        )
        self.logger.info(f"Dataset loaded with {len(dataset)} samples")
        
        # Create dataloader
        train_loader = self.strategy.create_dataloader(dataset, self.config, **env_context)
        
        # Create model
        model = self.strategy.create_model(self.config, device)
        
        # Initialize noise schedule
        noise_schedule = NoiseSchedule(
            schedule_type=self.config.diffusion.schedule_type,
            timesteps=self.config.diffusion.timesteps,
            vocab_size=self.config.model.vocab_size,
        )
        
        # Initialize optimizer
        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.config.training.learning_rate,
            weight_decay=self.config.training.weight_decay,
        )
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.config.training.max_steps,
            eta_min=self.config.training.lr_min,
        )
        
        # Mixed precision scaler
        scaler = (
            torch.cuda.amp.GradScaler()
            if torch.cuda.is_available() and device.type == 'cuda'
            else None
        )
        
        # Setup monitoring
        monitoring = self.strategy.setup_monitoring(self.config)
        
        # Training loop
        global_step = 0
        epoch = 0
        
        while global_step < self.config.training.max_steps:
            epoch += 1
            
            # Set epoch for distributed training
            if hasattr(train_loader.sampler, 'set_epoch'):
                train_loader.sampler.set_epoch(epoch)
            
            for batch_idx, batch in enumerate(
                tqdm(train_loader, desc=f"Epoch {epoch}", disable=env_context.get('rank', 0) != 0)
            ):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch.get("attention_mask", None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(device)
                
                # Sample timesteps
                batch_size = input_ids.shape[0]
                t = torch.randint(
                    0, self.config.diffusion.timesteps, (batch_size,), device=device
                )
                
                # Forward pass
                with torch.cuda.amp.autocast() if scaler else torch.no_grad():
                    # Compute scores
                    scores = model(input_ids, t)
                    
                    # TODO: Replace with full SEDD score entropy loss
                    # Currently using placeholder cross-entropy loss
                    loss = F.cross_entropy(
                        scores.reshape(-1, self.config.model.vocab_size), 
                        input_ids.reshape(-1)
                    )
                
                # Backward pass
                if scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                
                # Gradient accumulation
                if (batch_idx + 1) % self.config.training.gradient_accumulation_steps == 0:
                    # Gradient clipping
                    if scaler:
                        scaler.unscale_(optimizer)
                    
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 
                        self.config.training.grad_clip
                    )
                    
                    if scaler:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    
                    optimizer.zero_grad()
                    scheduler.step()
                    global_step += 1
                    
                    # Logging and metrics
                    if global_step % self.config.training.log_every == 0:
                        metrics = {
                            "loss": loss.item(),
                            "learning_rate": optimizer.param_groups[0]["lr"],
                            "grad_norm": grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm,
                            "epoch": epoch,
                            "global_step": global_step,
                        }
                        
                        # Report metrics via strategy
                        self.strategy.report_metrics(metrics, global_step)
                        
                        if env_context.get('rank', 0) == 0:
                            self.logger.info(
                                f"Step {global_step}: loss={loss.item():.4f}, "
                                f"lr={optimizer.param_groups[0]['lr']:.2e}, "
                                f"grad_norm={grad_norm:.4f}"
                            )
                    
                    # Checkpointing
                    if global_step % self.config.training.save_every == 0:
                        self.strategy.save_checkpoint(
                            model, optimizer, scheduler, global_step, epoch, self.config
                        )
                    
                    # Check if done
                    if global_step >= self.config.training.max_steps:
                        self.logger.info(f"Reached maximum steps!")
                        break
                
                if global_step >= self.config.training.max_steps:
                    break
            
            if global_step >= self.config.training.max_steps:
                break
        
        self.logger.info(f"✅ Training complete!")
        
        return {
            "final_loss": loss.item() if 'loss' in locals() else None,
            "total_steps": global_step,
            "total_epochs": epoch,
        }