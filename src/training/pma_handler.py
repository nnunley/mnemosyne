"""
ByteDance Pre-trained Model Averaging (PMA) Handler
====================================================

Unified PMA implementation for all training modes.
Supports continuous checkpointing, EMA tracking, and scheduled merging.
"""

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class PMAConfig:
    """Configuration for ByteDance Pre-trained Model Averaging."""
    
    # Core PMA settings
    enabled: bool = True
    ema_decay: float = 0.9999
    checkpoint_interval: int = 100
    checkpoint_dir: str = "/tmp/pma_checkpoints"
    
    # Merge schedule: {global_step: [weight_current, weight_previous]}
    merge_schedule: Dict[int, List[float]] = field(default_factory=lambda: {
        2000: [0.5, 0.5],   # Equal weight merge
        4000: [0.6, 0.4],   # Favor recent
        6000: [0.7, 0.3],   # Strong favor recent
        8000: [0.7, 0.3],   # Maintain ratio
    })
    
    # Constant LR periods: [(start_step, end_step, lr)]
    constant_lr_periods: List[Tuple[int, int, float]] = field(default_factory=lambda: [
        (1000, 1500, 0.0005),  # Stage 2 boost
        (3000, 3500, 0.0004),  # Stage 4 boost
        (5000, 5500, 0.0003),  # Stage 6 boost
    ])
    
    # ByteScale optimization
    bytescale_enabled: bool = True
    sequence_aware_partitioning: bool = True
    
    # Memory management
    max_checkpoints_in_memory: int = 10
    
    # Recovery settings
    enable_recovery: bool = True
    recovery_checkpoint_interval: int = 500


class ByteDancePMAHandler:
    """
    Handles ByteDance PMA operations during training.
    
    Features:
    - Continuous EMA tracking
    - Smart checkpoint management
    - Scheduled model merging
    - Constant LR period support
    - Memory-efficient storage
    - Recovery mechanisms
    """
    
    def __init__(self, config: PMAConfig, model: nn.Module, device: torch.device):
        self.config = config
        self.model = model
        self.device = device
        
        # Initialize EMA model
        self.ema_model = None
        if config.enabled:
            self.ema_model = self._create_ema_model()
        
        # Checkpoint management
        self.checkpoints = {}
        self.checkpoint_steps = []
        
        # State tracking
        self.global_step = 0
        self.in_constant_lr_period = False
        self.current_lr = None
        
        # Setup checkpoint directory
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        if config.enabled:
            logger.info("✅ ByteDance PMA Handler initialized")
            logger.info(f"   EMA decay: {config.ema_decay}")
            logger.info(f"   Checkpoint interval: {config.checkpoint_interval}")
            logger.info(f"   Checkpoint dir: {self.checkpoint_dir}")
            logger.info(f"   ByteScale: {'Enabled' if config.bytescale_enabled else 'Disabled'}")
    
    def _create_ema_model(self) -> nn.Module:
        """Create EMA copy of the model."""
        logger.info("Creating EMA model...")
        
        # Create model copy
        ema_model = type(self.model)(self.model.config).to(self.device)
        ema_model.load_state_dict(self.model.state_dict())
        
        # Set to eval mode and disable gradients
        ema_model.eval()
        for param in ema_model.parameters():
            param.requires_grad = False
            
        return ema_model
    
    def step(self, loss: float, lr: float) -> Dict[str, Any]:
        """
        Called after each training step.
        
        Args:
            loss: Current training loss
            lr: Current learning rate
            
        Returns:
            Dictionary with PMA metrics and actions taken
        """
        if not self.config.enabled:
            return {}
        
        self.global_step += 1
        self.current_lr = lr
        
        metrics = {
            "pma/global_step": self.global_step,
            "pma/ema_active": self.ema_model is not None,
        }
        
        # Update EMA
        if self.ema_model is not None:
            self.update_ema()
            metrics["pma/ema_updated"] = True
        
        # Check if we should save checkpoint
        if self.should_save_checkpoint():
            checkpoint_path = self.save_checkpoint(loss)
            metrics["pma/checkpoint_saved"] = checkpoint_path
            logger.info(f"💾 Saved checkpoint at step {self.global_step}")
        
        # Check if we should merge checkpoints
        merged = self.try_merge_checkpoints()
        if merged:
            metrics["pma/checkpoints_merged"] = True
            logger.info(f"🔄 Merged checkpoints at step {self.global_step}")
        
        # Check constant LR period
        lr_override = self.get_lr_override()
        if lr_override is not None:
            metrics["pma/lr_override"] = lr_override
            metrics["pma/in_constant_lr_period"] = True
        
        return metrics
    
    def update_ema(self):
        """Update EMA model with current model weights."""
        if self.ema_model is None:
            return
            
        with torch.no_grad():
            decay = self.config.ema_decay
            for ema_param, param in zip(self.ema_model.parameters(), self.model.parameters()):
                ema_param.mul_(decay).add_(param, alpha=1 - decay)
    
    def should_save_checkpoint(self) -> bool:
        """Determine if checkpoint should be saved."""
        # Regular interval
        if self.global_step % self.config.checkpoint_interval == 0:
            return True
            
        # During constant LR periods
        for start, end, _ in self.config.constant_lr_periods:
            if start <= self.global_step <= end:
                # More frequent saves during constant LR
                if self.global_step % (self.config.checkpoint_interval // 2) == 0:
                    return True
                    
        # Recovery checkpoints
        if self.config.enable_recovery:
            if self.global_step % self.config.recovery_checkpoint_interval == 0:
                return True
                
        return False
    
    def save_checkpoint(self, loss: float) -> str:
        """Save checkpoint to disk and memory."""
        checkpoint = {
            'step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'ema_state_dict': self.ema_model.state_dict() if self.ema_model else None,
            'loss': loss,
            'lr': self.current_lr,
            'config': self.config,
        }
        
        # Save to disk
        checkpoint_path = self.checkpoint_dir / f"checkpoint_step_{self.global_step}.pt"
        torch.save(checkpoint, checkpoint_path)
        
        # Save to memory (with limit)
        self.checkpoints[self.global_step] = checkpoint_path
        self.checkpoint_steps.append(self.global_step)
        
        # Manage memory
        if len(self.checkpoint_steps) > self.config.max_checkpoints_in_memory:
            oldest_step = self.checkpoint_steps.pop(0)
            old_path = self.checkpoints.pop(oldest_step)
            # Optionally delete old checkpoint from disk
            if old_path.exists() and self.global_step - oldest_step > 5000:
                old_path.unlink()
        
        return str(checkpoint_path)
    
    def try_merge_checkpoints(self) -> bool:
        """Attempt to merge checkpoints if scheduled."""
        if self.global_step not in self.config.merge_schedule:
            return False
            
        weights = self.config.merge_schedule[self.global_step]
        logger.info(f"🔄 Merging checkpoints at step {self.global_step} with weights {weights}")
        
        # Get recent checkpoints
        recent_steps = sorted(self.checkpoint_steps, reverse=True)[:2]
        if len(recent_steps) < 2:
            logger.warning("Not enough checkpoints to merge")
            return False
        
        # Load checkpoints
        ckpt1 = torch.load(self.checkpoints[recent_steps[0]], map_location=self.device)
        ckpt2 = torch.load(self.checkpoints[recent_steps[1]], map_location=self.device)
        
        # Merge model weights
        merged_state = {}
        state1 = ckpt1['model_state_dict']
        state2 = ckpt2['model_state_dict']
        
        for key in state1:
            if key in state2:
                merged_state[key] = weights[0] * state1[key] + weights[1] * state2[key]
            else:
                merged_state[key] = state1[key]
        
        # Update model with merged weights
        self.model.load_state_dict(merged_state)
        
        # Update EMA model too
        if self.ema_model is not None:
            # Merge EMA states if available
            if ckpt1.get('ema_state_dict') and ckpt2.get('ema_state_dict'):
                ema_state1 = ckpt1['ema_state_dict']
                ema_state2 = ckpt2['ema_state_dict']
                merged_ema_state = {}
                for key in ema_state1:
                    if key in ema_state2:
                        merged_ema_state[key] = weights[0] * ema_state1[key] + weights[1] * ema_state2[key]
                    else:
                        merged_ema_state[key] = ema_state1[key]
                self.ema_model.load_state_dict(merged_ema_state)
            else:
                # If no EMA states, update from merged model
                self.ema_model.load_state_dict(merged_state)
        
        # Save merged checkpoint
        merged_checkpoint = {
            'step': self.global_step,
            'model_state_dict': merged_state,
            'ema_state_dict': self.ema_model.state_dict() if self.ema_model else None,
            'merge_info': {
                'merged_steps': recent_steps,
                'weights': weights,
            }
        }
        
        merged_path = self.checkpoint_dir / f"merged_checkpoint_step_{self.global_step}.pt"
        torch.save(merged_checkpoint, merged_path)
        logger.info(f"✅ Saved merged checkpoint to {merged_path}")
        
        return True
    
    def get_lr_override(self) -> Optional[float]:
        """Get learning rate override for constant LR periods."""
        for start, end, lr in self.config.constant_lr_periods:
            if start <= self.global_step <= end:
                self.in_constant_lr_period = True
                return lr
        
        self.in_constant_lr_period = False
        return None
    
    def get_best_checkpoint(self) -> Optional[str]:
        """Get path to best checkpoint (usually the EMA model)."""
        if not self.checkpoint_steps:
            return None
            
        # Return latest checkpoint with EMA
        latest_step = max(self.checkpoint_steps)
        return str(self.checkpoints[latest_step])
    
    def cleanup(self):
        """Clean up resources."""
        # Save final checkpoint
        if self.config.enabled and self.global_step > 0:
            self.save_checkpoint(0.0)  # Loss unknown at cleanup
            
        # Clear memory
        self.checkpoints.clear()
        self.checkpoint_steps.clear()
        
        logger.info("✅ PMA handler cleanup complete")