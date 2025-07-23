"""
Universal SEDD Trainer with Strategy Pattern.

Consolidates all training logic from 16+ training scripts into a single,
maintainable system with pluggable strategies for different execution modes.
"""

import contextlib
import logging
import os
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional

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

try:
    from .pma_handler import ByteDancePMAHandler, PMAConfig
    from .perplexity_monitor import PerplexityMonitor, PerplexityMonitorConfig
    PMA_AVAILABLE = True
except ImportError:
    PMA_AVAILABLE = False
    logger.warning("PMA handler and perplexity monitor not available")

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
    def save_checkpoint(
        self, model, optimizer, scheduler, step: int, epoch: int, config: TrainingConfigComplete
    ) -> None:
        """Save model checkpoint."""
        pass


class SEDDTrainer:
    """Universal SEDD trainer that works with different execution strategies."""

    def __init__(self, strategy: TrainingStrategy, config: TrainingConfigComplete):
        self.strategy = strategy
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Initialize handlers
        self.pma_handler = None
        self.perplexity_monitor = None

    def train(self) -> Dict[str, Any]:
        """Main training loop."""
        self.logger.info(f"🚀 Starting SEDD training with {type(self.strategy).__name__}")
        self.logger.info(f"📊 Experiment: {self.config.experiment.name}")
        self.logger.info(f"🔧 Model: {self.config.model.type}")
        self.logger.info(f"📚 Dataset: {self.config.dataset.name}")
        self.logger.info(f"🎯 Training for {self.config.training.max_steps} steps")

        # Setup environment (device, distributed context, etc.)
        env_context = self.strategy.setup_environment(self.config)
        device = env_context["device"]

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
            natural_languages=getattr(self.config.dataset, "natural_languages", ["en"]),
            paradigms=self.config.dataset.paradigms,
            cache_dir=self.config.dataset.cache_dir,
        )

        # For testing with smaller models, limit vocabulary size
        if self.config.model.vocab_size < 50257:  # GPT-2 vocab size
            dataset._vocab_size_limit = self.config.model.vocab_size
        self.logger.info(f"Dataset loaded with {len(dataset)} samples")

        # Create dataloader
        train_loader = self.strategy.create_dataloader(dataset, self.config, **env_context)

        # Create model
        model = self.strategy.create_model(self.config, device)
        
        # Initialize PMA handler if enabled
        if PMA_AVAILABLE:
            pma_config = self._create_pma_config()
            if pma_config.enabled:
                self.pma_handler = ByteDancePMAHandler(pma_config, model, device)
                self.logger.info("✅ ByteDance PMA handler initialized")
        
        # Initialize perplexity monitor if enabled
        if PMA_AVAILABLE:
            perplexity_config = self._create_perplexity_config()
            if perplexity_config.enabled:
                self.perplexity_monitor = PerplexityMonitor(perplexity_config)
                self.logger.info("✅ Perplexity monitor initialized")

        # Initialize discrete forward process with transition matrix
        from src.models.discrete_diffusion import DiscreteForwardProcess, UniformTransitionMatrix

        # Create transition matrix (uniform for now, can switch to absorbing later)
        transition_matrix = UniformTransitionMatrix(
            vocab_size=self.config.model.vocab_size, device=device
        )

        # Create forward diffusion process
        forward_process = DiscreteForwardProcess(
            transition_matrix=transition_matrix,
            schedule_type=self.config.diffusion.schedule_type,
            num_timesteps=self.config.diffusion.timesteps,
        )

        # Initialize SEDD loss function
        from src.models.sedd_losses import ScoreEntropyLoss

        criterion = ScoreEntropyLoss(
            vocab_size=self.config.model.vocab_size,
            weight_scheme=self.config.sedd.enhanced_features.weight_scheme,
            temperature=self.config.sedd.enhanced_features.temperature,
            use_log_space=self.config.sedd.enhanced_features.use_log_space,
        ).to(device)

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
            if torch.cuda.is_available() and device.type == "cuda"
            else None
        )

        # Setup monitoring
        monitoring = self.strategy.setup_monitoring(self.config)

        # Initialize sampling quality tracker
        from src.training.sampling_quality_metrics import SamplingQualityTracker

        sampling_tracker = SamplingQualityTracker(
            vocab_size=self.config.model.vocab_size,
            num_timesteps=self.config.diffusion.timesteps,
            use_mlflow=bool(monitoring and "mlflow" in monitoring),
            use_tensorboard=False,  # Can be enabled if needed
        )

        # Initialize SEDD-specific MLflow tracker
        from src.training.sedd_mlflow_metrics import SEDDMetrics, SEDDMLflowTracker

        sedd_tracker = None
        if monitoring and "mlflow" in monitoring:
            sedd_tracker = SEDDMLflowTracker(
                vocab_size=self.config.model.vocab_size,
                num_timesteps=self.config.diffusion.timesteps,
                track_rare_tokens=True,
                compute_mixing_time=True,
            )

        # Training loop
        global_step = 0
        epoch = 0

        while global_step < self.config.training.max_steps:
            epoch += 1

            # Set epoch for distributed training
            if hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)

            for batch_idx, batch in enumerate(
                tqdm(train_loader, desc=f"Epoch {epoch}", disable=env_context.get("rank", 0) != 0)
            ):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch.get("attention_mask", None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(device)

                # Sample timesteps
                batch_size = input_ids.shape[0]
                t = torch.randint(0, self.config.diffusion.timesteps, (batch_size,), device=device)

                # Forward pass
                with torch.cuda.amp.autocast() if scaler else contextlib.nullcontext():
                    # Apply forward diffusion to get noisy input
                    x_noisy = forward_process.q_sample(input_ids, t)

                    # Get transition probabilities for the loss
                    # This gives us p(x_t | x_0) needed for score entropy loss
                    continuous_t = (
                        t.float() / forward_process.num_timesteps
                    )  # Convert to continuous time
                    full_transition_probs = forward_process.transition_matrix(
                        continuous_t
                    )  # [batch_size, vocab_size, vocab_size]

                    # Extract transition probabilities for actual tokens
                    # full_transition_probs[b, :, input_ids[b, s]] gives p(y | x_0 = input_ids[b, s])
                    batch_size, seq_len = input_ids.shape
                    transition_probs = torch.zeros(
                        batch_size, seq_len, self.config.model.vocab_size, device=device
                    )
                    for b in range(batch_size):
                        for s in range(seq_len):
                            clean_token = input_ids[b, s]
                            transition_probs[b, s, :] = full_transition_probs[b, :, clean_token]

                    # Compute scores from the model
                    scores = model(x_noisy, t)

                    # Compute proper SEDD score entropy loss
                    loss = criterion(
                        score_pred=scores,
                        x_noisy=x_noisy,
                        x_clean=input_ids,
                        transition_probs=transition_probs,
                        mask=attention_mask,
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
                        model.parameters(), self.config.training.grad_clip
                    )

                    if scaler:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()

                    optimizer.zero_grad()
                    
                    # Update PMA handler
                    pma_metrics = {}
                    if self.pma_handler:
                        current_lr = optimizer.param_groups[0]['lr']
                        
                        # Check for LR override from PMA
                        lr_override = self.pma_handler.get_lr_override()
                        if lr_override is not None:
                            # Apply constant LR period
                            for param_group in optimizer.param_groups:
                                param_group['lr'] = lr_override
                            current_lr = lr_override
                        
                        # Step PMA handler
                        pma_metrics = self.pma_handler.step(loss.item(), current_lr)
                    
                    # Update perplexity monitor
                    perplexity_metrics = {}
                    early_exit = False
                    if self.perplexity_monitor:
                        perplexity_metrics = self.perplexity_monitor.update(loss.item())
                        
                        # Check for early exit
                        if perplexity_metrics.get("perplexity/should_exit", False):
                            reason = perplexity_metrics.get("perplexity/exit_reason", "unknown")
                            self.logger.warning(f"🛑 Early exit triggered: {reason}")
                            early_exit = True
                    
                    scheduler.step()
                    global_step += 1

                    # Logging and metrics
                    if global_step % self.config.training.log_every == 0:
                        metrics = {
                            "loss": loss.item(),
                            "learning_rate": optimizer.param_groups[0]["lr"],
                            "grad_norm": grad_norm.item()
                            if isinstance(grad_norm, torch.Tensor)
                            else grad_norm,
                            "epoch": epoch,
                            "global_step": global_step,
                        }

                        # Compute and log SEDD-specific metrics
                        if not sedd_tracker or env_context.get("rank", 0) != 0:
                            # Skip SEDD metrics if no tracker or not rank 0
                            pass
                        else:
                            # Score entropy metrics
                            score_metrics = sedd_tracker.compute_score_entropy_metrics(
                                scores=scores,
                                targets=input_ids,
                                transition_probs=transition_probs,
                                timesteps=t,
                            )

                            # Transition matrix metrics
                            transition_metrics = sedd_tracker.compute_transition_matrix_metrics(
                                transition_matrix=transition_matrix.Q,
                                stationary_dist=transition_matrix.get_stationary_distribution(),
                            )

                            # Discrete-specific metrics
                            discrete_metrics = sedd_tracker.compute_discrete_specific_metrics(
                                generated_samples=x_noisy,
                                scores=scores,
                                reference_samples=input_ids,
                            )

                            # Create SEDDMetrics object
                            sedd_metrics = SEDDMetrics(
                                score_entropy=score_metrics["score_entropy"],
                                score_magnitude=score_metrics["score_magnitude"],
                                ratio_accuracy=score_metrics["ratio_accuracy"],
                                entropy_reduction=score_metrics["entropy_reduction"],
                                transition_entropy=transition_metrics["transition_entropy"],
                                stationary_distance=transition_metrics["stationary_distance"],
                                mixing_time_estimate=transition_metrics["mixing_time_estimate"],
                                effective_sample_size=1.0,  # Placeholder
                                acceptance_rate=1.0,  # Placeholder
                                tau_leaping_efficiency=1.0,  # Placeholder
                                vocabulary_coverage=discrete_metrics["vocabulary_coverage"],
                                rare_token_score_accuracy=discrete_metrics[
                                    "rare_token_score_accuracy"
                                ],
                                position_wise_entropy=discrete_metrics["position_wise_entropy"],
                                forward_kl_divergence=0.0,  # Computed during evaluation
                                reverse_kl_divergence=0.0,  # Computed during evaluation
                                path_straightness=1.0,  # Computed during evaluation
                            )

                            # Log to MLflow
                            sedd_tracker.log_metrics(sedd_metrics, step=global_step)

                            # Add key SEDD metrics to main metrics
                            metrics.update(
                                {
                                    "sedd_score_entropy": sedd_metrics.score_entropy,
                                    "sedd_ratio_accuracy": sedd_metrics.ratio_accuracy,
                                    "sedd_vocab_coverage": sedd_metrics.vocabulary_coverage,
                                }
                            )
                        
                        # Add PMA metrics if available
                        if pma_metrics:
                            metrics.update(pma_metrics)
                        
                        # Add perplexity metrics if available
                        if perplexity_metrics:
                            metrics.update(perplexity_metrics)

                        # Report metrics via strategy
                        self.strategy.report_metrics(metrics, global_step)

                        if env_context.get("rank", 0) == 0:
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

                    # Evaluation with sampling metrics
                    if global_step % self.config.training.eval_every == 0 and global_step > 0:
                        if env_context.get("rank", 0) == 0:
                            self._evaluate_sampling(
                                model,
                                sampling_tracker,
                                tokenizer,
                                device,
                                global_step,
                                sedd_tracker=sedd_tracker,
                                forward_process=forward_process,
                            )

                    # Check if done
                    if global_step >= self.config.training.max_steps or early_exit:
                        if early_exit:
                            self.logger.info(f"Training stopped due to early exit")
                        else:
                            self.logger.info(f"Reached maximum steps!")
                        break

                if global_step >= self.config.training.max_steps or early_exit:
                    break

            if global_step >= self.config.training.max_steps or early_exit:
                break

        self.logger.info(f"✅ Training complete!")
        
        # Get best checkpoint from PMA if available
        best_checkpoint_path = None
        if self.pma_handler:
            best_checkpoint_path = self.pma_handler.get_best_checkpoint()
            if best_checkpoint_path:
                self.logger.info(f"📦 Best PMA checkpoint: {best_checkpoint_path}")
        
        # Get perplexity summary
        perplexity_summary = {}
        if self.perplexity_monitor:
            perplexity_summary = self.perplexity_monitor.get_summary()
            if perplexity_summary:
                self.logger.info(f"📊 Best perplexity: {perplexity_summary.get('best_perplexity', 'N/A'):.2f}")
                self.logger.info(f"📊 Final perplexity: {perplexity_summary.get('final_perplexity', 'N/A'):.2f}")
        
        # Cleanup
        if self.pma_handler:
            self.pma_handler.cleanup()

        return {
            "final_loss": loss.item() if "loss" in locals() else None,
            "total_steps": global_step,
            "total_epochs": epoch,
            "best_checkpoint": best_checkpoint_path,
            "perplexity_summary": perplexity_summary,
            "early_exit": early_exit,
        }

    def _evaluate_sampling(
        self,
        model,
        sampling_tracker,
        tokenizer,
        device,
        step,
        sedd_tracker=None,
        forward_process=None,
    ):
        """Evaluate model with sampling quality metrics."""
        model.eval()

        try:
            # Generate a small batch of samples for evaluation
            batch_size = min(4, self.config.training.batch_size)
            seq_length = min(128, self.config.dataset.max_length)

            # Start from random noise
            x_T = torch.randint(
                0, self.config.model.vocab_size, (batch_size, seq_length), device=device
            )

            # Track denoising path for metrics
            denoising_path = []
            forward_path = []
            reverse_trajectory = []

            # Forward diffusion path (for SEDD metrics)
            if not sedd_tracker or not forward_process:
                # Skip forward path if no SEDD tracker
                pass
            else:
                x_0 = torch.randint(
                    0, self.config.model.vocab_size, (batch_size, seq_length), device=device
                )
                for t_fwd in range(
                    0, self.config.diffusion.timesteps, self.config.diffusion.timesteps // 10
                ):
                    t_batch_fwd = torch.full((batch_size,), t_fwd, device=device)
                    x_t_fwd = forward_process.q_sample(x_0, t_batch_fwd)
                    forward_path.append(x_t_fwd.clone())

            # Simple reverse diffusion (placeholder - should use proper sampler)
            x_t = x_T
            reverse_trajectory.append(x_t.clone())

            for t in reversed(range(self.config.diffusion.timesteps)):
                t_batch = torch.full((batch_size,), t, device=device)

                with torch.no_grad():
                    # Get model predictions
                    scores = model(x_t, t_batch)

                    # Simple deterministic sampling (argmax)
                    x_t = torch.argmax(scores, dim=-1)

                    if t % (self.config.diffusion.timesteps // 10) == 0:
                        denoising_path.append(
                            {"timestep": t, "tokens": x_t.clone(), "scores": scores.clone()}
                        )
                        reverse_trajectory.append(x_t.clone())

            # Convert to text for logging
            generated_texts = tokenizer.batch_decode(x_t, skip_special_tokens=True)

            # Compute sampling metrics (simplified)
            sampling_time = 1.0  # Placeholder
            metrics = sampling_tracker.compute_sampling_metrics(
                denoising_path=denoising_path,
                generated_samples=x_t,
                reference_samples=None,  # Would need validation data
                sampling_time=sampling_time,
                compute_advanced=False,  # Skip expensive metrics during training
            )

            # Log metrics
            sampling_tracker.log_metrics(metrics, step=step)

            # Log sample generations
            if hasattr(sampling_tracker, "mlflow") and sampling_tracker.mlflow:
                import mlflow

                for i, text in enumerate(generated_texts[:2]):  # Log first 2 samples
                    mlflow.log_text(text, f"samples/step_{step}_sample_{i}.txt")

            # Compute SEDD path metrics during evaluation
            if not sedd_tracker or len(forward_path) == 0 or len(reverse_trajectory) == 0:
                # Skip SEDD path metrics if missing components
                pass
            else:
                # Compute sampling efficiency metrics
                sampling_times = [0.001] * len(reverse_trajectory)  # Placeholder times
                efficiency_metrics = sedd_tracker.compute_sampling_efficiency_metrics(
                    sampling_trajectory=reverse_trajectory,
                    sampling_times=sampling_times,
                )

                # Compute diffusion path metrics
                path_metrics = sedd_tracker.compute_diffusion_path_metrics(
                    forward_trajectory=forward_path,
                    reverse_trajectory=reverse_trajectory,
                    target_distribution=torch.ones(self.config.model.vocab_size, device=device)
                    / self.config.model.vocab_size,
                )

                # Create full SEDD metrics for evaluation
                eval_sedd_metrics = SEDDMetrics(
                    score_entropy=0.0,  # Not computed during eval
                    score_magnitude=0.0,
                    ratio_accuracy=0.0,
                    entropy_reduction=0.0,
                    transition_entropy=0.0,
                    stationary_distance=0.0,
                    mixing_time_estimate=0.0,
                    effective_sample_size=efficiency_metrics["effective_sample_size"],
                    acceptance_rate=efficiency_metrics["acceptance_rate"],
                    tau_leaping_efficiency=efficiency_metrics["tau_leaping_efficiency"],
                    vocabulary_coverage=metrics.token_coverage,
                    rare_token_score_accuracy=0.0,
                    position_wise_entropy={},
                    forward_kl_divergence=path_metrics["forward_kl_divergence"],
                    reverse_kl_divergence=path_metrics["reverse_kl_divergence"],
                    path_straightness=path_metrics["path_straightness"],
                )

                # Log evaluation SEDD metrics
                sedd_tracker.log_metrics(eval_sedd_metrics, step=step, log_artifacts=True)

            self.logger.info(
                f"Evaluation at step {step}: "
                f"denoising_acc={metrics.denoising_accuracy:.3f}, "
                f"diversity={metrics.sampling_diversity:.3f}"
            )

        except Exception as e:
            self.logger.warning(f"Evaluation failed: {e}")
        finally:
            model.train()
    
    def _create_pma_config(self) -> "PMAConfig":
        """Create PMA configuration from training config."""
        # Default config
        config_dict = {
            "enabled": True,
            "ema_decay": 0.9999,
            "checkpoint_interval": 100,
            "bytescale_enabled": True,
        }
        
        # Check if PMA is configured in training config
        if hasattr(self.config, 'training') and hasattr(self.config.training, 'pma'):
            pma_settings = self.config.training.pma
            if isinstance(pma_settings, dict):
                config_dict.update(pma_settings)
            else:
                # Handle object-style config
                for key in ['enabled', 'ema_decay', 'checkpoint_interval', 'bytescale_enabled']:
                    if hasattr(pma_settings, key):
                        config_dict[key] = getattr(pma_settings, key)
        
        # Override with environment variables if present
        if os.environ.get('PMA_ENABLED'):
            config_dict['enabled'] = os.environ.get('PMA_ENABLED', '').lower() == 'true'
        if os.environ.get('PMA_CHECKPOINT_DIR'):
            config_dict['checkpoint_dir'] = os.environ.get('PMA_CHECKPOINT_DIR')
        
        # Create config object
        from .pma_handler import PMAConfig
        return PMAConfig(**config_dict)
    
    def _create_perplexity_config(self) -> "PerplexityMonitorConfig":
        """Create perplexity monitor configuration from training config."""
        # Default config
        config_dict = {
            "enabled": True,
            "window_size": 10,
            "patience": 5,
            "threshold_percent": 15.0,
            "enable_early_exit": True,
        }
        
        # Check if perplexity monitoring is configured
        if hasattr(self.config, 'training') and hasattr(self.config.training, 'perplexity_monitor'):
            perplexity_settings = self.config.training.perplexity_monitor
            if isinstance(perplexity_settings, dict):
                config_dict.update(perplexity_settings)
            else:
                # Handle object-style config
                for key in ['enabled', 'window_size', 'patience', 'threshold_percent', 'enable_early_exit']:
                    if hasattr(perplexity_settings, key):
                        config_dict[key] = getattr(perplexity_settings, key)
        
        # Override with environment variables
        if os.environ.get('PERPLEXITY_MONITOR_ENABLED'):
            config_dict['enabled'] = os.environ.get('PERPLEXITY_MONITOR_ENABLED', '').lower() == 'true'
        if os.environ.get('PERPLEXITY_THRESHOLD'):
            config_dict['threshold_percent'] = float(os.environ.get('PERPLEXITY_THRESHOLD', '15.0'))
        
        # Create config object
        from .perplexity_monitor import PerplexityMonitorConfig
        return PerplexityMonitorConfig(**config_dict)
