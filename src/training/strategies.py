"""
Training strategies for different execution modes.

Implements the strategy pattern to handle local vs distributed training
without code duplication.
"""

import logging
import os
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from transformers import GPT2Config, GPT2LMHeadModel

from src.config.training_config import TrainingConfigComplete
from src.models.sedd_losses import ConcreteScoreNetwork
from src.training.trainer import TrainingStrategy

logger = logging.getLogger(__name__)


class LocalStrategy(TrainingStrategy):
    """Strategy for local (single-device) training."""
    
    def setup_environment(self, config: TrainingConfigComplete) -> Dict[str, Any]:
        """Setup local training environment."""
        # Determine device
        if torch.cuda.is_available():
            device = torch.device("cuda")
            logger.info(f"🔥 Using GPU: {torch.cuda.get_device_name()}")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device("mps")
            logger.info("🍎 Using Apple MPS")
        else:
            device = torch.device("cpu")
            logger.info("💻 Using CPU")
        
        return {
            'device': device,
            'rank': 0,
            'world_size': 1,
            'local_rank': 0,
        }
    
    def create_model(self, config: TrainingConfigComplete, device: torch.device) -> torch.nn.Module:
        """Create model for local training."""
        # GPT-2 backbone
        gpt2_config = GPT2Config(
            vocab_size=config.model.vocab_size,
            n_positions=config.model.max_position_embeddings,
            n_embd=config.model.hidden_size,
            n_layer=config.model.num_layers,
            n_head=config.model.num_heads,
            n_inner=config.model.intermediate_size,
            resid_pdrop=config.model.dropout,
            embd_pdrop=config.model.dropout,
            attn_pdrop=config.model.dropout,
        )
        
        backbone = GPT2LMHeadModel(gpt2_config)
        
        # Score network
        model = ConcreteScoreNetwork(
            backbone=backbone,
            vocab_size=config.model.vocab_size,
            hidden_size=config.model.hidden_size,
            time_embed_dim=config.sedd.score_network.time_embed_dim,
        ).to(device)
        
        return model
    
    def create_dataloader(self, dataset, config: TrainingConfigComplete, **kwargs) -> DataLoader:
        """Create dataloader for local training."""
        return DataLoader(
            dataset,
            batch_size=config.training.batch_size,
            shuffle=True,
            num_workers=config.dataset.num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=True,
        )
    
    def setup_monitoring(self, config: TrainingConfigComplete) -> Optional[Any]:
        """Setup monitoring for local training."""
        monitoring = {}
        
        # Setup MLflow if configured
        if config.logging.mlflow:
            try:
                import mlflow
                mlflow.set_tracking_uri(config.logging.mlflow.tracking_uri)
                mlflow.set_experiment(config.logging.mlflow.experiment_name)
                mlflow.start_run(run_name=config.logging.mlflow.run_name)
                
                # Log configuration
                mlflow.log_params({
                    "model_type": config.model.type,
                    "vocab_size": config.model.vocab_size,
                    "hidden_size": config.model.hidden_size,
                    "num_layers": config.model.num_layers,
                    "batch_size": config.training.batch_size,
                    "learning_rate": config.training.learning_rate,
                    "execution_mode": "local",
                    "sampling_method": config.sedd.sampling.method,
                    "sampling_schedule": config.sedd.sampling.schedule,
                })
                
                monitoring['mlflow'] = mlflow
                logger.info("✅ MLflow tracking initialized")
                
            except Exception as e:
                logger.warning(f"Failed to initialize MLflow: {e}")
        
        return monitoring
    
    def report_metrics(self, metrics: Dict[str, Any], step: int) -> None:
        """Report training metrics."""
        # Log to console
        logger.info(
            f"Step {step}: loss={metrics['loss']:.4f}, "
            f"lr={metrics['learning_rate']:.2e}"
        )
        
        # Log to MLflow if available
        try:
            import mlflow
            mlflow.log_metrics(metrics, step=step)
        except:
            pass
    
    def save_checkpoint(self, model, optimizer, scheduler, step: int, epoch: int, config: TrainingConfigComplete) -> None:
        """Save model checkpoint."""
        checkpoint_dir = Path(config.checkpoint.save_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint_data = {
            'global_step': step,
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'config': config.to_dict(),
        }
        
        checkpoint_path = checkpoint_dir / f"checkpoint_step_{step}.pt"
        torch.save(checkpoint_data, checkpoint_path)
        logger.info(f"💾 Saved checkpoint: {checkpoint_path}")


class RayStrategy(TrainingStrategy):
    """Strategy for Ray distributed training."""
    
    def setup_environment(self, config: TrainingConfigComplete) -> Dict[str, Any]:
        """Setup Ray distributed training environment."""
        from ray import train
        
        # Get Ray context
        rank = train.get_context().get_world_rank()
        world_size = train.get_context().get_world_size()
        local_rank = train.get_context().get_local_rank()
        
        # Setup device
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        logger.info(f"Worker {rank}/{world_size} using device: {device}")
        
        return {
            'device': device,
            'rank': rank,
            'world_size': world_size,
            'local_rank': local_rank,
        }
    
    def create_model(self, config: TrainingConfigComplete, device: torch.device) -> torch.nn.Module:
        """Create model for Ray distributed training."""
        # GPT-2 backbone
        gpt2_config = GPT2Config(
            vocab_size=config.model.vocab_size,
            n_positions=config.model.max_position_embeddings,
            n_embd=config.model.hidden_size,
            n_layer=config.model.num_layers,
            n_head=config.model.num_heads,
            n_inner=config.model.intermediate_size,
            resid_pdrop=config.model.dropout,
            embd_pdrop=config.model.dropout,
            attn_pdrop=config.model.dropout,
        )
        
        backbone = GPT2LMHeadModel(gpt2_config)
        
        # Score network
        model = ConcreteScoreNetwork(
            backbone=backbone,
            vocab_size=config.model.vocab_size,
            hidden_size=config.model.hidden_size,
            time_embed_dim=config.sedd.score_network.time_embed_dim,
        ).to(device)
        
        # Wrap with DDP for multi-worker training
        if device.type == 'cuda':
            from ray.train.torch import get_device
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[get_device().index] if get_device().type == 'cuda' else None,
            )
        
        return model
    
    def create_dataloader(self, dataset, config: TrainingConfigComplete, **kwargs) -> DataLoader:
        """Create dataloader for Ray distributed training."""
        rank = kwargs['rank']
        world_size = kwargs['world_size']
        
        # Create distributed sampler
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
        )
        
        return DataLoader(
            dataset,
            batch_size=config.training.batch_size,
            sampler=sampler,
            num_workers=config.dataset.num_workers,
            pin_memory=True,
            drop_last=True,
        )
    
    def setup_monitoring(self, config: TrainingConfigComplete) -> Optional[Any]:
        """Setup monitoring for Ray training."""
        from ray import train
        
        monitoring = {}
        rank = train.get_context().get_world_rank()
        
        # Only setup monitoring on rank 0
        if rank == 0 and config.logging.mlflow:
            try:
                import mlflow
                mlflow.set_tracking_uri(config.logging.mlflow.tracking_uri)
                mlflow.set_experiment(config.logging.mlflow.experiment_name)
                mlflow.start_run(run_name=config.logging.mlflow.run_name)
                
                # Log configuration
                mlflow.log_params({
                    "model_type": config.model.type,
                    "vocab_size": config.model.vocab_size,
                    "hidden_size": config.model.hidden_size,
                    "num_layers": config.model.num_layers,
                    "batch_size": config.training.batch_size,
                    "learning_rate": config.training.learning_rate,
                    "execution_mode": "ray_distributed",
                    "num_workers": train.get_context().get_world_size(),
                    "sampling_method": config.sedd.sampling.method,
                    "sampling_schedule": config.sedd.sampling.schedule,
                })
                
                monitoring['mlflow'] = mlflow
                logger.info("✅ MLflow tracking initialized")
                
            except Exception as e:
                logger.warning(f"Failed to initialize MLflow: {e}")
        
        return monitoring
    
    def report_metrics(self, metrics: Dict[str, Any], step: int) -> None:
        """Report training metrics."""
        from ray import train
        
        # Report to Ray
        train.report(metrics)
        
        # Log to MLflow if available and rank 0
        rank = train.get_context().get_world_rank()
        if rank == 0:
            try:
                import mlflow
                mlflow.log_metrics(metrics, step=step)
            except:
                pass
    
    def save_checkpoint(self, model, optimizer, scheduler, step: int, epoch: int, config: TrainingConfigComplete) -> None:
        """Save model checkpoint via Ray."""
        from ray import train
        from ray.train import Checkpoint
        
        rank = train.get_context().get_world_rank()
        
        # Only save on rank 0
        if rank == 0:
            checkpoint_data = {
                'global_step': step,
                'epoch': epoch,
                'model_state_dict': model.module.state_dict() if hasattr(model, 'module') else model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'config': config.to_dict(),
            }
            
            checkpoint = Checkpoint.from_dict(checkpoint_data)
            train.report({}, checkpoint=checkpoint)
            logger.info(f"💾 Saved Ray checkpoint at step {step}")


def create_strategy(mode: str, config: TrainingConfigComplete) -> TrainingStrategy:
    """Factory function to create the appropriate training strategy."""
    if mode == "local":
        return LocalStrategy()
    elif mode == "ray":
        return RayStrategy()
    else:
        raise ValueError(f"Unknown training mode: {mode}. Use 'local' or 'ray'.")