"""
Training strategies for different execution modes.

Implements the strategy pattern to handle local vs distributed training
without code duplication.
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from transformers import GPT2Config, GPT2Model

from src.config.training_config import TrainingConfigComplete
from src.models.sedd_losses import ConcreteScoreNetwork
from src.training.trainer import TrainingStrategy

logger = logging.getLogger(__name__)


class BaseStrategy(TrainingStrategy):
    """Base class with common MLflow tracking functionality."""

    def _get_comprehensive_mlflow_params(self, config: TrainingConfigComplete) -> Dict[str, Any]:
        """Extract comprehensive parameters for MLflow logging."""
        import platform
        import subprocess
        from datetime import datetime

        params = {}

        # Experiment metadata
        params["experiment_name"] = config.experiment.name
        params["experiment_version"] = config.experiment.version
        params["experiment_description"] = config.experiment.description or "N/A"
        params["experiment_tags"] = (
            ",".join(config.experiment.tags) if config.experiment.tags else "none"
        )

        # Model architecture parameters
        params["model_type"] = config.model.type
        params["model_vocab_size"] = config.model.vocab_size
        params["model_max_position_embeddings"] = config.model.max_position_embeddings
        params["model_hidden_size"] = config.model.hidden_size
        params["model_num_layers"] = config.model.num_layers
        params["model_num_heads"] = config.model.num_heads
        params["model_intermediate_size"] = config.model.intermediate_size
        params["model_dropout"] = config.model.dropout
        params["model_head_dim"] = config.model.hidden_size // config.model.num_heads
        params["model_total_params_millions"] = self._estimate_model_params(config.model) / 1e6

        # Diffusion parameters
        params["diffusion_timesteps"] = config.diffusion.timesteps
        params["diffusion_schedule_type"] = config.diffusion.schedule_type
        params["diffusion_parameterization"] = config.diffusion.parameterization

        # SEDD-specific parameters
        params["sedd_time_embed_dim"] = config.sedd.score_network.time_embed_dim
        params["sedd_use_positional_encoding"] = config.sedd.score_network.use_positional_encoding
        params["sedd_use_log_space"] = config.sedd.enhanced_features.use_log_space
        params["sedd_temperature"] = config.sedd.enhanced_features.temperature
        params["sedd_weight_scheme"] = config.sedd.enhanced_features.weight_scheme

        # Sampling configuration
        params["sampling_method"] = config.sedd.sampling.method
        params["sampling_tau_leaping"] = config.sedd.sampling.tau_leaping
        params["sampling_predictor_steps"] = config.sedd.sampling.predictor_steps
        params["sampling_schedule"] = config.sedd.sampling.schedule

        # Dataset configuration
        params["dataset_name"] = config.dataset.name
        params["dataset_type"] = config.dataset.type
        params["dataset_programming_languages"] = ",".join(config.dataset.programming_languages)
        params["dataset_num_languages"] = len(config.dataset.programming_languages)
        params["dataset_natural_languages"] = ",".join(config.dataset.natural_languages)
        params["dataset_paradigms"] = (
            ",".join(config.dataset.paradigms) if config.dataset.paradigms else "all"
        )
        params["dataset_max_length"] = config.dataset.max_length
        params["dataset_min_length"] = config.dataset.min_length
        params["dataset_tokenizer"] = config.dataset.tokenizer
        params["dataset_num_workers"] = config.dataset.num_workers

        # Training parameters
        params["training_batch_size"] = config.training.batch_size
        params["training_learning_rate"] = config.training.learning_rate
        params["training_max_steps"] = config.training.max_steps
        params["training_warmup_steps"] = config.training.warmup_steps
        params["training_gradient_accumulation_steps"] = config.training.gradient_accumulation_steps
        params["training_log_every"] = config.training.log_every
        params["training_save_every"] = config.training.save_every
        params["training_eval_every"] = config.training.eval_every
        params["training_grad_clip"] = config.training.grad_clip
        params["training_schedule"] = config.training.schedule
        params["training_lr_min"] = config.training.lr_min
        params["training_weight_decay"] = config.training.weight_decay

        # Distributed training settings
        params["distributed_enabled"] = config.distributed.enabled
        params["distributed_num_workers"] = (
            config.distributed.num_workers if config.distributed.enabled else 1
        )
        params["distributed_use_gpu"] = config.distributed.use_gpu
        params["distributed_cpus_per_worker"] = config.distributed.resources_per_worker.get(
            "CPU", 0
        )
        params["distributed_gpus_per_worker"] = config.distributed.resources_per_worker.get(
            "GPU", 0
        )
        params["distributed_effective_batch_size"] = (
            config.training.batch_size * config.distributed.num_workers
            if config.distributed.enabled
            else config.training.batch_size
        )

        # Ray cluster configuration (if applicable)
        if hasattr(config, "ray"):
            params["ray_address"] = config.ray.address
            params["ray_dashboard_url"] = config.ray.dashboard_url or "N/A"

        # Checkpoint configuration
        params["checkpoint_save_dir"] = str(config.checkpoint.save_dir)
        params["checkpoint_keep_last_n"] = config.checkpoint.keep_last_n
        params["checkpoint_resume_from"] = (
            str(config.checkpoint.resume_from) if config.checkpoint.resume_from else "none"
        )

        # System information
        params["system_platform"] = platform.system()
        params["system_python_version"] = platform.python_version()
        params["system_hostname"] = platform.node()
        params["system_cpu_count"] = os.cpu_count()

        # GPU information (if available)
        if torch.cuda.is_available():
            params["gpu_count"] = torch.cuda.device_count()
            params["gpu_name"] = torch.cuda.get_device_name(0)
            params["gpu_memory_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1e9, 2
            )
            params["cuda_version"] = torch.version.cuda
        else:
            params["gpu_count"] = 0
            params["gpu_name"] = "N/A"
            params["gpu_memory_gb"] = 0
            params["cuda_version"] = "N/A"

        # Git information for reproducibility
        try:
            git_hash = (
                subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
                .decode()
                .strip()[:8]
            )
            params["git_commit_hash"] = git_hash
        except:
            params["git_commit_hash"] = "unknown"

        try:
            git_branch = (
                subprocess.check_output(
                    ["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL
                )
                .decode()
                .strip()
            )
            params["git_branch"] = git_branch
        except:
            params["git_branch"] = "unknown"

        # Training metadata
        params["training_start_time"] = datetime.now().isoformat()
        params["execution_mode"] = self._get_execution_mode()

        # Additional computed parameters
        params["total_gradient_updates"] = (
            config.training.max_steps // config.training.gradient_accumulation_steps
        )
        params["tokens_per_batch"] = config.training.batch_size * config.dataset.max_length
        params["tokens_per_step"] = (
            params["tokens_per_batch"] * params["distributed_effective_batch_size"]
        )
        params["total_tokens_billions"] = round(
            (params["tokens_per_step"] * config.training.max_steps) / 1e9, 3
        )

        return params

    def _estimate_model_params(self, model_config) -> int:
        """Estimate total number of model parameters."""
        # Embeddings
        vocab_embed = model_config.vocab_size * model_config.hidden_size
        pos_embed = model_config.max_position_embeddings * model_config.hidden_size

        # Transformer layers
        attn_params_per_layer = (
            4 * model_config.hidden_size * model_config.hidden_size
        )  # Q, K, V, O
        ffn_params_per_layer = 2 * model_config.hidden_size * model_config.intermediate_size
        layer_norm_params = 2 * model_config.hidden_size  # Two layer norms per layer

        transformer_params = model_config.num_layers * (
            attn_params_per_layer + ffn_params_per_layer + layer_norm_params
        )

        # Output layer
        output_params = model_config.vocab_size * model_config.hidden_size

        # Score network additional params (approximate)
        score_params = model_config.hidden_size * 128  # time embedding projection

        total = vocab_embed + pos_embed + transformer_params + output_params + score_params
        return total

    def _get_execution_mode(self) -> str:
        """Get execution mode string for this strategy."""
        raise NotImplementedError("Subclasses must implement _get_execution_mode")

    def _save_config_artifact(self, config: TrainingConfigComplete, mlflow):
        """Save full configuration as MLflow artifact."""
        import tempfile

        import yaml

        config_dict = config.to_dict()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)
            mlflow.log_artifact(f.name, "config")
            os.unlink(f.name)


class LocalStrategy(BaseStrategy):
    """Strategy for local (single-device) training."""

    def _get_execution_mode(self) -> str:
        """Get execution mode string for this strategy."""
        return "local"

    def setup_environment(self, config: TrainingConfigComplete) -> Dict[str, Any]:
        """Setup local training environment."""
        # Check if CPU is forced
        force_cpu = getattr(config.distributed, "force_cpu", False)

        # Determine device using centralized utility
        if force_cpu:
            device = torch.device("cpu")
            logger.info("💻 Using CPU (forced)")
        else:
            from ..utils import DeviceManager

            device = DeviceManager.get_device()
            if device.type == "cuda":
                logger.info(f"🔥 Using GPU: {torch.cuda.get_device_name()}")
            elif device.type == "mps":
                logger.info("🍎 Using Apple MPS")
            else:
                logger.info("💻 Using CPU")

        return {
            "device": device,
            "rank": 0,
            "world_size": 1,
            "local_rank": 0,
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

        backbone = GPT2Model(gpt2_config)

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

                # Log comprehensive configuration
                params = self._get_comprehensive_mlflow_params(config)
                mlflow.log_params(params)

                # Save full config as artifact
                self._save_config_artifact(config, mlflow)

                # Log additional tags
                if config.logging.mlflow.tags:
                    mlflow.set_tags(config.logging.mlflow.tags)

                monitoring["mlflow"] = mlflow
                logger.info("✅ MLflow tracking initialized with comprehensive parameter logging")

            except Exception as e:
                logger.warning(f"Failed to initialize MLflow: {e}")

        return monitoring

    def report_metrics(self, metrics: Dict[str, Any], step: int) -> None:
        """Report training metrics."""
        # Log to console
        logger.info(
            f"Step {step}: loss={metrics['loss']:.4f}, " f"lr={metrics['learning_rate']:.2e}"
        )

        # Log to MLflow if available
        try:
            import mlflow

            mlflow.log_metrics(metrics, step=step)
        except:
            pass

    def save_checkpoint(
        self, model, optimizer, scheduler, step: int, epoch: int, config: TrainingConfigComplete
    ) -> None:
        """Save model checkpoint."""
        checkpoint_dir = Path(config.checkpoint.save_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_data = {
            "global_step": step,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "config": config.to_dict(),
        }

        checkpoint_path = checkpoint_dir / f"checkpoint_step_{step}.pt"
        torch.save(checkpoint_data, checkpoint_path)
        logger.info(f"💾 Saved checkpoint: {checkpoint_path}")


class RayStrategy(BaseStrategy):
    """Strategy for Ray distributed training."""

    def _get_execution_mode(self) -> str:
        """Get execution mode string for this strategy."""
        return "ray_distributed"

    def setup_environment(self, config: TrainingConfigComplete) -> Dict[str, Any]:
        """Setup Ray distributed training environment."""
        from ray import train

        # Get Ray context
        rank = train.get_context().get_world_rank()
        world_size = train.get_context().get_world_size()
        local_rank = train.get_context().get_local_rank()

        # Setup device
        from ..utils import DeviceManager

        if torch.cuda.is_available():
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = DeviceManager.get_device()
        logger.info(f"Worker {rank}/{world_size} using device: {device}")

        return {
            "device": device,
            "rank": rank,
            "world_size": world_size,
            "local_rank": local_rank,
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

        backbone = GPT2Model(gpt2_config)

        # Score network
        model = ConcreteScoreNetwork(
            backbone=backbone,
            vocab_size=config.model.vocab_size,
            hidden_size=config.model.hidden_size,
            time_embed_dim=config.sedd.score_network.time_embed_dim,
        ).to(device)

        # Wrap with DDP for multi-worker training
        if device.type == "cuda":
            from ray.train.torch import get_device

            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[get_device().index] if get_device().type == "cuda" else None,
            )

        return model

    def create_dataloader(self, dataset, config: TrainingConfigComplete, **kwargs) -> DataLoader:
        """Create dataloader for Ray distributed training."""
        rank = kwargs["rank"]
        world_size = kwargs["world_size"]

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

                # Log comprehensive configuration
                params = self._get_comprehensive_mlflow_params(config)
                params["ray_world_size"] = train.get_context().get_world_size()
                params["ray_rank"] = rank
                mlflow.log_params(params)

                # Save full config as artifact
                self._save_config_artifact(config, mlflow)

                # Log additional tags
                if config.logging.mlflow.tags:
                    tags = dict(config.logging.mlflow.tags)
                    tags["ray_worker"] = f"rank_{rank}"
                    mlflow.set_tags(tags)

                monitoring["mlflow"] = mlflow
                logger.info("✅ MLflow tracking initialized with comprehensive parameter logging")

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

    def save_checkpoint(
        self, model, optimizer, scheduler, step: int, epoch: int, config: TrainingConfigComplete
    ) -> None:
        """Save model checkpoint via Ray."""
        from ray import train
        from ray.train import Checkpoint

        rank = train.get_context().get_world_rank()

        # Only save on rank 0
        if rank == 0:
            checkpoint_data = {
                "global_step": step,
                "epoch": epoch,
                "model_state_dict": model.module.state_dict()
                if hasattr(model, "module")
                else model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "config": config.to_dict(),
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
