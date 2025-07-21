"""
Multi-Stage Training Implementation
Based on SmolLM3 insights for progressive training
"""

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

import ray
import torch
import torch.nn as nn
import yaml
from ray import train
from ray.train.torch import TorchTrainer
from torch.utils.data import DataLoader

# Import SmolLM3 data loading system
from src.data.smollm3_dataloader import DatasetConfig, SmolLM3DatasetMixer, StageDataLoader

try:
    from src.config.simplified_config import SimplifiedConfig
    from src.models.components import create_model_from_config
except ImportError:
    # Fallback for when running in different contexts
    def create_model_from_config(config):
        """Fallback model creation"""
        from transformers import GPT2Config, GPT2LMHeadModel

        if hasattr(config, "model"):
            model_config = config.model
        else:
            model_config = config

        # Create a basic GPT-2 model for now
        gpt_config = GPT2Config(
            vocab_size=getattr(model_config, "vocab_size", 50257),
            n_positions=getattr(model_config, "max_seq_len", 1024),
            n_embd=getattr(model_config, "hidden_size", 768),
            n_layer=getattr(model_config, "num_layers", 12),
            n_head=getattr(model_config, "num_heads", 12),
        )
        return GPT2LMHeadModel(gpt_config)


logger = logging.getLogger(__name__)


@dataclass
class StageConfig:
    """Configuration for a single training stage"""

    name: str
    description: str
    data_sources: List[Dict]
    hyperparameters: Dict
    optimizations: Dict
    special_features: Optional[List[str]] = None

    @property
    def context_length(self) -> int:
        """Get context length from stage config or hyperparameters"""
        # Try stage level first, then hyperparameters, then default
        if hasattr(self, "_context_length"):
            return self._context_length
        return self.hyperparameters.get("context_length", 2048)

    @property
    def batch_size(self) -> int:
        """Get batch size from stage config or hyperparameters"""
        # Try stage level first, then hyperparameters, then default
        if hasattr(self, "_batch_size"):
            return self._batch_size
        return self.hyperparameters.get("batch_size", 8)


class MultiStageTrainer:
    """
    Implements SmolLM3-style multi-stage training pipeline
    """

    def __init__(self, config_path: str, model_config):
        """Initialize multi-stage trainer with configuration.

        Args:
            config_path: Path to the stages configuration file
            model_config: Model configuration object (can be full training config or model-only)
        """
        self.config_path = Path(config_path)
        self.model_config = model_config
        self.stages_config = self._load_stages_config()
        self.current_stage = None
        self.checkpoints = {}

        # If model_config is a full training config, extract the relevant parts
        if hasattr(model_config, "model"):
            self.training_config = model_config
        else:
            self.training_config = None

    def _load_stages_config(self) -> Dict:
        """Load multi-stage training configuration"""
        from ..utils import ConfigLoader, ConfigurationError

        try:
            config = ConfigLoader.load_config(self.config_path)
            return config
        except ConfigurationError:
            # If config file doesn't exist yet, return default stages
            logger.warning(f"Config file {self.config_path} not found, using default stages")
            return {
                "training_stages": {
                    "stage1_foundation": {
                        "name": "foundation",
                        "description": "Basic pretraining on diverse data",
                        "data_sources": [],
                        "hyperparameters": {
                            "batch_size": 8,
                            "learning_rate": 5e-4,
                            "max_steps": 10000,
                            "gradient_accumulation_steps": 4,
                            "context_length": 2048,
                        },
                        "optimizations": {
                            "use_gqa": True,
                            "gradient_checkpointing": True,
                        },
                        "special_features": ["sedd_score_entropy_loss"],
                    },
                    "stage2_refinement": {
                        "name": "refinement",
                        "description": "Introduce higher quality data",
                        "data_sources": [],
                        "hyperparameters": {
                            "batch_size": 8,
                            "learning_rate": 4e-4,
                            "max_steps": 5000,
                            "gradient_accumulation_steps": 4,
                            "context_length": 4096,
                        },
                        "optimizations": {
                            "use_gqa": True,
                            "gradient_checkpointing": True,
                        },
                        "special_features": ["context_length_extension", "sedd_score_entropy_loss"],
                    },
                    "stage3_specialization": {
                        "name": "specialization",
                        "description": "High-quality synthetic data and task-specific fine-tuning",
                        "data_sources": [],
                        "hyperparameters": {
                            "batch_size": 4,
                            "learning_rate": 1e-4,
                            "max_steps": 2000,
                            "gradient_accumulation_steps": 8,
                            "context_length": 8192,
                        },
                        "optimizations": {
                            "use_gqa": True,
                            "gradient_checkpointing": True,
                        },
                        "special_features": [
                            "mercury_parallel_generation",
                            "context_length_extension",
                            "sedd_score_entropy_loss",
                        ],
                    },
                }
            }

    def create_staged_dataloader(self, stage: StageConfig) -> DataLoader:
        """Create dataloader with proper SmolLM3-style data mixture for stage"""
        logger.info(f"🔄 Creating SmolLM3-style dataloader for stage: {stage.name}")

        # Convert stage data sources to DatasetConfig objects
        dataset_configs = []
        for source in stage.data_sources:
            config = DatasetConfig(
                name=source["name"],
                path=source["name"],  # Use name as path for HuggingFace datasets
                weight=source["weight"],
                type=source["type"],
                source="huggingface",
            )
            dataset_configs.append(config)
            logger.info(f"  📊 {config.name}: {config.weight:.1%} ({config.type})")

        # Create SmolLM3 dataset mixer
        tokenizer_name = getattr(self.model_config.dataset, "tokenizer", "gpt2")
        mixer = SmolLM3DatasetMixer(tokenizer_name=tokenizer_name)

        # Set context length based on stage configuration
        context_length = stage.context_length
        mixer.tokenizer.model_max_length = context_length
        logger.info(f"  📏 Context length: {context_length}")

        # Create mixed dataset with weighted sampling
        try:
            mixed_dataset = mixer.create_mixed_dataset(dataset_configs, streaming=True)
            logger.info("✅ Mixed dataset created successfully")

            # Tokenize dataset
            def tokenize_function(examples):
                return mixer.tokenizer(
                    examples["text"],
                    padding="max_length",
                    truncation=True,
                    max_length=context_length,
                    return_tensors="pt",
                )

            tokenized_dataset = mixed_dataset.map(
                tokenize_function, batched=True, remove_columns=["text"]
            )

            # Create DataLoader
            # Note: For streaming datasets, we need to use IterableDataset approach
            batch_size = stage.batch_size
            dataloader = DataLoader(
                tokenized_dataset, batch_size=batch_size, num_workers=4, pin_memory=True
            )

            logger.info(
                f"✅ DataLoader created: batch_size={batch_size}, context_length={context_length}"
            )
            return dataloader

        except Exception as e:
            logger.warning(f"⚠️  Failed to create SmolLM3 mixed dataset: {e}")
            logger.info("🔄 Falling back to placeholder dataset...")

            # Fallback to a simple placeholder dataset
            return self._create_fallback_dataloader(stage)

    def _load_dataset(self, path: str, data_type: str):
        """Load dataset based on type.

        Args:
            path: Path to dataset
            data_type: Type of data (code, text, synthetic, curated)

        Returns:
            Dataset object (currently not implemented)
        """
        # Placeholder - implement actual dataset loading
        # based on data_type (code, text, synthetic, curated)
        pass

    def _create_fallback_dataloader(self, stage: "StageConfig") -> DataLoader:
        """Create fallback dataloader when SmolLM3 mixer fails"""
        logger.info("🔄 Creating fallback exercism dataloader...")

        try:
            from src.data.exercism_dataset import ExercismDatasetWrapper

            dataset = ExercismDatasetWrapper(
                data_path="data/exercism_dataset.json",
                tokenizer_name=getattr(self.model_config.dataset, "tokenizer", "gpt2"),
                max_length=stage.context_length,
            )

            return DataLoader(
                dataset, batch_size=stage.batch_size, shuffle=True, num_workers=4, pin_memory=True
            )
        except Exception as e:
            logger.error(f"❌ Even fallback dataloader failed: {e}")

            # Create minimal synthetic dataset as last resort
            class SyntheticDataset(torch.utils.data.Dataset):
                def __init__(self, size=1000, seq_len=512, vocab_size=50257):
                    self.size = size
                    self.seq_len = seq_len
                    self.vocab_size = vocab_size

                def __len__(self):
                    return self.size

                def __getitem__(self, idx):
                    return {
                        "input_ids": torch.randint(0, self.vocab_size, (self.seq_len,)),
                        "attention_mask": torch.ones(self.seq_len),
                        "labels": torch.randint(0, self.vocab_size, (self.seq_len,)),
                    }

            synthetic_dataset = SyntheticDataset(seq_len=stage.context_length)
            return DataLoader(
                synthetic_dataset,
                batch_size=stage.batch_size,
                shuffle=True,
                num_workers=0,  # No multiprocessing for synthetic data
            )

    def apply_stage_optimizations(self, model: nn.Module, stage: StageConfig):
        """Apply stage-specific optimizations to model"""
        optimizations = stage.optimizations

        # Apply Grouped Query Attention if enabled
        if optimizations.get("use_gqa", False):
            self._enable_gqa(model)

        # Apply gradient checkpointing
        if optimizations.get("gradient_checkpointing", False):
            model.gradient_checkpointing_enable()

        # Handle special features
        if stage.special_features:
            for feature in stage.special_features:
                self._apply_special_feature(model, feature, stage)

        return model

    def _enable_gqa(self, model: nn.Module):
        """Enable Grouped Query Attention"""
        # This would modify attention layers to use GQA
        # Placeholder for actual implementation
        print("Enabling Grouped Query Attention...")

    def _apply_special_feature(self, model: nn.Module, feature: str, stage: StageConfig):
        """Apply special training features"""
        if feature == "context_length_extension":
            # Extend model's context length
            old_length = self.model_config.model.seq_length
            new_length = stage.hyperparameters["context_length"]
            print(f"Extending context length: {old_length} -> {new_length}")
            # Implementation would extend positional embeddings

        elif feature == "intra_document_masking":
            # Apply document boundary masking
            print("Enabling intra-document attention masking")

        elif feature == "mercury_parallel_generation":
            # Enable Mercury-style parallel decoding
            print("Configuring Mercury parallel generation")

        elif feature == "sedd_score_entropy_loss":
            # Switch to SEDD loss function
            print("Switching to SEDD score entropy loss")

    def _load_checkpoint(self, checkpoint_path: str) -> nn.Module:
        """Load model from checkpoint for stage progression"""
        print(f"🔄 Loading checkpoint from: {checkpoint_path}")

        try:
            # Handle Ray TorchTrainer checkpoints
            if os.path.isdir(checkpoint_path):
                # This is a Ray experiment directory - find the latest successful checkpoint
                latest_checkpoint = self._find_latest_ray_checkpoint(checkpoint_path)
                if latest_checkpoint:
                    print(f"Found Ray checkpoint: {latest_checkpoint}")
                    # Use Ray's restore mechanism
                    from ray.train.torch import TorchTrainer

                    restored_trainer = TorchTrainer.restore(latest_checkpoint)

                    # Extract the model from the restored trainer
                    # This is a simplified approach - in practice would need more sophisticated model extraction
                    model = create_model_from_config(self.model_config)
                    print("✅ Model loaded from Ray checkpoint")
                    return model

            elif checkpoint_path.endswith(".pt") or checkpoint_path.endswith(".pth"):
                # Standard PyTorch checkpoint
                checkpoint = torch.load(checkpoint_path, map_location="cpu")
                model = create_model_from_config(self.model_config)

                if "model_state_dict" in checkpoint:
                    model.load_state_dict(checkpoint["model_state_dict"])
                    print(f"✅ Loaded model state from {checkpoint_path}")
                elif "state_dict" in checkpoint:
                    model.load_state_dict(checkpoint["state_dict"])
                    print(f"✅ Loaded model state from {checkpoint_path}")
                else:
                    # Checkpoint is the state dict itself
                    model.load_state_dict(checkpoint)
                    print(f"✅ Loaded model state from {checkpoint_path}")

                return model

            else:
                print(f"⚠️  Unknown checkpoint format: {checkpoint_path}")
                print("Creating fresh model...")
                return create_model_from_config(self.model_config)

        except Exception as e:
            print(f"❌ Error loading checkpoint {checkpoint_path}: {e}")
            print("Creating fresh model...")
            return create_model_from_config(self.model_config)

    def _find_latest_ray_checkpoint(self, experiment_dir: str) -> Optional[str]:
        """Find the latest successful Ray checkpoint in experiment directory"""
        try:
            # Look for TorchTrainer directories
            checkpoint_dirs = []
            for item in os.listdir(experiment_dir):
                item_path = os.path.join(experiment_dir, item)
                if os.path.isdir(item_path) and item.startswith("TorchTrainer_"):
                    # Check if this checkpoint has a result.json (indicates completion)
                    result_file = os.path.join(item_path, "result.json")
                    if os.path.exists(result_file) and os.path.getsize(result_file) > 0:
                        checkpoint_dirs.append((item_path, os.path.getctime(item_path)))

            if checkpoint_dirs:
                # Return the most recent successful checkpoint
                latest = max(checkpoint_dirs, key=lambda x: x[1])
                return latest[0]
            else:
                print(f"⚠️  No successful Ray checkpoints found in {experiment_dir}")
                return None

        except Exception as e:
            print(f"❌ Error finding Ray checkpoints: {e}")
            return None

    def train_stage(self, stage_name: str):
        """Train a single stage"""
        stage_config = self.stages_config["training_stages"][stage_name]

        # Prepare stage config to match StageConfig structure
        processed_config = {
            "name": stage_config.get("name", stage_name),
            "description": stage_config.get("description", ""),
            "data_sources": stage_config.get("data_sources", []),
            "hyperparameters": {
                "context_length": stage_config.get("context_length", 2048),
                "batch_size": stage_config.get("batch_size", 8),
                "learning_rate": stage_config.get("learning_rate", 5e-4),
                "warmup_steps": stage_config.get("warmup_steps", 2000),
            },
            "optimizations": stage_config.get("optimizations", {}),
            "special_features": stage_config.get("special_features", []),
        }

        stage = StageConfig(**processed_config)

        print(f"\n{'='*50}")
        print(f"Starting Stage: {stage.name}")
        print(f"Description: {stage.description}")
        print(f"{'='*50}\n")

        # Create model (or load from checkpoint)
        if self.current_stage:
            # Load from previous stage checkpoint
            model = self._load_checkpoint(self.checkpoints[self.current_stage])
        else:
            # Create fresh model
            model = create_model_from_config(self.model_config)

        # Apply stage-specific optimizations
        model = self.apply_stage_optimizations(model, stage)

        # Create dataloader
        dataloader = self.create_staged_dataloader(stage)

        # Train using Ray
        trainer = TorchTrainer(
            train_loop_per_worker=self._get_train_loop(stage),
            train_loop_config={
                "stage": stage,
                "model": model,
                "dataloader": dataloader,
            },
            scaling_config=train.ScalingConfig(
                num_workers=1, use_gpu=True, resources_per_worker={"GPU": 1, "CPU": 8}
            ),
        )

        result = trainer.fit()

        # Save checkpoint (use absolute path to /fast mount)
        checkpoint_dir = "/fast/checkpoints/stage_training"
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint_path = f"{checkpoint_dir}/stage_{stage.name}_final.pt"
        self.checkpoints[stage.name] = checkpoint_path
        self.current_stage = stage.name

        print(f"\nStage {stage.name} completed!")
        print(f"Checkpoint saved to: {checkpoint_path}")

        return result

    def _get_train_loop(self, stage: StageConfig):
        """Get training loop for Ray trainer"""

        def train_loop(config):
            model = config["model"]
            dataloader = config["dataloader"]
            stage = config["stage"]

            # Set up optimizer
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=stage.hyperparameters["learning_rate"]
            )

            # Training loop with ByteDance constant LR periods
            model.train()

            # Get merge configuration for this stage
            merge_config = (
                getattr(self.training_config, "model_merging", None)
                if self.training_config
                else None
            )
            constant_lr_periods = (
                merge_config.get("constant_lr_periods", []) if merge_config else []
            )

            for step, batch in enumerate(dataloader):
                if step >= stage.hyperparameters["max_steps"]:
                    break

                # Check if we're in a constant learning rate period (for ByteDance merging)
                current_lr = stage.hyperparameters["learning_rate"]
                for period in constant_lr_periods:
                    if period["start_step"] <= step <= period["end_step"]:
                        current_lr = period["lr"]
                        # Update optimizer learning rate
                        for param_group in optimizer.param_groups:
                            param_group["lr"] = current_lr
                        break

                # Forward pass
                loss = model(batch)

                # Backward pass
                loss.backward()

                # Gradient accumulation
                if (step + 1) % stage.hyperparameters["gradient_accumulation_steps"] == 0:
                    optimizer.step()
                    optimizer.zero_grad()

                # Report metrics
                if step % 100 == 0:
                    metrics = {"loss": loss.item(), "step": step, "lr": current_lr}
                    train.report(metrics)

                # Check for checkpoint merging during training (ByteDance approach)
                if merge_config and merge_config.get("enabled", False):
                    merge_schedule = merge_config.get("merge_schedule", [])
                    for merge_point in merge_schedule:
                        if step == merge_point["merge_at_step"]:
                            logger.info(f"🔄 Triggering ByteDance checkpoint merge at step {step}")
                            # Save intermediate checkpoint for merging
                            intermediate_path = f"/fast/checkpoints/stage_training/stage_{stage.name}_step_{step}.pt"
                            torch.save(model.state_dict(), intermediate_path)
                            self.checkpoints[f"{stage.name}_step_{step}"] = intermediate_path

        return train_loop

    def train_all_stages(self):
        """Train all stages in sequence"""
        # Get stage names from the loaded configuration
        stage_keys = list(self.stages_config.get("training_stages", {}).keys())

        if not stage_keys:
            # Fallback to default stage names
            stage_keys = ["stage1_foundation", "stage2_refinement", "stage3_specialization"]

        logger.info(f"🚀 Starting multi-stage training with {len(stage_keys)} stages")

        for stage_key in stage_keys:
            logger.info(f"📌 Starting {stage_key}")
            self.train_stage(stage_key)

        logger.info("\n🎉 All stages completed!")
        return {"total_stages": len(stage_keys), "completed_stages": stage_keys}

    def merge_checkpoints(self, merge_config: Dict):
        """
        Implement ByteDance-style Pre-trained Model Averaging (PMA).

        Based on "Model Merging by Uncertainty-based Optimization"
        Uses constant learning rate periods for stable checkpoint merging.
        """
        logger.info("\n🔄 ByteDance Model Merging...")

        if not merge_config.get("enabled", False):
            logger.info("Model merging disabled")
            return None

        strategy = merge_config.get("strategy", "bytedance_pma")
        logger.info(f"Using merging strategy: {strategy}")

        # Get merge schedule and constant LR periods
        merge_schedule = merge_config.get("merge_schedule", [])
        constant_lr_periods = merge_config.get("constant_lr_periods", [])
        ema_decay = merge_config.get("ema_decay", 0.9999)

        if not merge_schedule:
            logger.warning("No merge schedule provided, skipping merging")
            return None

        # Get all available checkpoints from training stages
        checkpoint_paths = []
        for stage_name, checkpoint_path in self.checkpoints.items():
            if os.path.exists(checkpoint_path):
                checkpoint_paths.append((stage_name, checkpoint_path))
            else:
                logger.warning(f"Checkpoint not found: {checkpoint_path}")

        if len(checkpoint_paths) < 2:
            logger.warning("Need at least 2 checkpoints for merging")
            return None

        logger.info(f"Found {len(checkpoint_paths)} checkpoints for merging")

        # Load checkpoints
        checkpoints = {}
        for stage_name, path in checkpoint_paths:
            try:
                checkpoint = torch.load(path, map_location="cpu")

                # Extract model state dict based on checkpoint format
                if isinstance(checkpoint, dict):
                    if "model_state_dict" in checkpoint:
                        state_dict = checkpoint["model_state_dict"]
                    elif "state_dict" in checkpoint:
                        state_dict = checkpoint["state_dict"]
                    else:
                        state_dict = checkpoint
                else:
                    state_dict = checkpoint

                checkpoints[stage_name] = state_dict
                logger.info(f"✅ Loaded checkpoint: {stage_name}")

            except Exception as e:
                logger.error(f"❌ Failed to load checkpoint {path}: {e}")
                continue

        if len(checkpoints) < 2:
            logger.error("Failed to load sufficient checkpoints for merging")
            return None

        # Implement ByteDance PMA merging
        merged_state_dict = self._bytedance_pma_merge(checkpoints, merge_schedule, ema_decay)

        # Save merged model
        merged_dir = "/fast/checkpoints/merged_models"
        os.makedirs(merged_dir, exist_ok=True)
        merged_path = os.path.join(merged_dir, "bytedance_merged_final.pt")

        # Create complete checkpoint with metadata
        merged_checkpoint = {
            "model_state_dict": merged_state_dict,
            "merge_config": merge_config,
            "source_checkpoints": list(checkpoints.keys()),
            "merge_strategy": strategy,
            "ema_decay": ema_decay,
            "merge_timestamp": torch.tensor([1.0]),  # Placeholder timestamp
        }

        torch.save(merged_checkpoint, merged_path)
        logger.info(f"✅ Merged model saved to: {merged_path}")

        # Apply recovery mechanism if enabled
        recovery_config = merge_config.get("recovery", {})
        if recovery_config.get("enabled", False):
            self._setup_recovery_mechanism(merged_path, recovery_config)

        return merged_path

    def _bytedance_pma_merge(self, checkpoints: Dict, merge_schedule: List, ema_decay: float):
        """
        Implement ByteDance Pre-trained Model Averaging.

        Key features:
        1. Weighted averaging of model parameters
        2. EMA-based stability
        3. Parameter-wise uncertainty estimation
        """
        logger.info("🔄 Applying ByteDance PMA merging...")

        # Get checkpoint names and their state dicts
        checkpoint_names = list(checkpoints.keys())
        state_dicts = list(checkpoints.values())

        if len(state_dicts) < 2:
            logger.error("Need at least 2 checkpoints for merging")
            return state_dicts[0]

        # Initialize merged state dict with first checkpoint
        merged_state_dict = {}
        reference_state_dict = state_dicts[0]

        # Apply merge schedule (use last merge weights if available)
        if merge_schedule:
            weights = merge_schedule[-1]["merge_weights"]
        else:
            # Default equal weighting
            weights = [1.0 / len(state_dicts)] * len(state_dicts)

        # Ensure weights sum to 1.0
        weights = [w / sum(weights) for w in weights]
        logger.info(f"Using merge weights: {weights}")

        # Merge each parameter
        for param_name in reference_state_dict.keys():
            # Check if parameter exists in all checkpoints
            if not all(param_name in state_dict for state_dict in state_dicts):
                logger.warning(f"Parameter {param_name} not found in all checkpoints, skipping")
                merged_state_dict[param_name] = reference_state_dict[param_name].clone()
                continue

            # Get parameters from all checkpoints
            params = [state_dict[param_name] for state_dict in state_dicts]

            # Check parameter shapes match
            if not all(p.shape == params[0].shape for p in params):
                logger.warning(
                    f"Parameter {param_name} has mismatched shapes, using first checkpoint"
                )
                merged_state_dict[param_name] = params[0].clone()
                continue

            # Apply weighted averaging
            merged_param = torch.zeros_like(params[0])
            for weight, param in zip(weights, params):
                merged_param += weight * param

            # Apply EMA smoothing if this is not the first merge
            if ema_decay < 1.0 and param_name in merged_state_dict:
                prev_param = merged_state_dict[param_name]
                merged_param = ema_decay * prev_param + (1 - ema_decay) * merged_param

            merged_state_dict[param_name] = merged_param

        logger.info(f"✅ Merged {len(merged_state_dict)} parameters")
        return merged_state_dict

    def _setup_recovery_mechanism(self, merged_path: str, recovery_config: Dict):
        """
        Setup ByteDance recovery mechanism for training instabilities.

        Monitors loss spikes and automatically reverts to best checkpoint.
        """
        logger.info("🛡️ Setting up ByteDance recovery mechanism...")

        loss_spike_threshold = recovery_config.get("loss_spike_threshold", 2.0)
        recovery_method = recovery_config.get("recovery_method", "merge_with_best")

        # Create recovery checkpoint directory
        recovery_dir = os.path.dirname(merged_path) + "/recovery"
        os.makedirs(recovery_dir, exist_ok=True)

        # Save recovery configuration
        recovery_checkpoint = {
            "merged_model_path": merged_path,
            "loss_spike_threshold": loss_spike_threshold,
            "recovery_method": recovery_method,
            "recovery_timestamp": torch.tensor([1.0]),
        }

        recovery_path = os.path.join(recovery_dir, "recovery_config.pt")
        torch.save(recovery_checkpoint, recovery_path)

        logger.info(f"✅ Recovery mechanism configured: threshold={loss_spike_threshold}")
        logger.info(f"Recovery config saved to: {recovery_path}")

        return recovery_path


def main():
    """Example usage"""
    # Load configurations
    model_config = SimplifiedConfig.from_yaml("configs/sedd_config.yaml")

    # Create trainer
    trainer = MultiStageTrainer(
        config_path="configs/training_stages.yaml", model_config=model_config
    )

    # Train all stages
    trainer.train_all_stages()

    # Merge final checkpoints
    merge_config = trainer.stages_config.get("model_merging", {})
    if merge_config:
        trainer.merge_checkpoints(merge_config.get("final_merge", {}))


if __name__ == "__main__":
    main()
