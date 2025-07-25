#!/usr/bin/env python3
"""
Checkpoint loading utilities for Stage 3 training.
"""

import logging
import os
from typing import Dict, Optional, Tuple

import mlflow
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def load_stage2_checkpoint(checkpoint_path: Optional[str] = None) -> Tuple[Dict, Dict]:
    """
    Load Stage 2 checkpoint and adapt it for Stage 3.

    Returns:
        Tuple of (model_state_dict, metadata)
    """
    if checkpoint_path is None:
        checkpoint_path = "/tmp/stage2_checkpoint.pt"

    if not os.path.exists(checkpoint_path):
        logger.warning(f"Stage 2 checkpoint not found at {checkpoint_path}")
        logger.info("Starting Stage 3 from scratch")
        return None, {"source": "scratch"}

    logger.info(f"Loading Stage 2 checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    metadata = {
        "source": "stage2",
        "stage2_loss": checkpoint.get("final_loss", "unknown"),
        "stage2_steps": checkpoint.get("training_steps", 0),
        "stage2_config": checkpoint.get("config", {}),
    }

    return checkpoint["model_state_dict"], metadata


def adapt_checkpoint_for_stage3(stage2_state: Dict, stage2_config: Dict, stage3_config) -> Dict:
    """
    Adapt Stage 2 checkpoint for Stage 3's larger architecture.

    Stage 2: hidden_size=256, num_layers=4
    Stage 3: hidden_size=512, num_layers=6
    """
    logger.info("Adapting Stage 2 checkpoint for Stage 3 architecture")

    # Create a mapping strategy
    adapted_state = {}

    for key, value in stage2_state.items():
        if "token_embedding" in key:
            # Token embeddings need to be expanded
            if value.shape[1] == 256:  # Stage 2 hidden size
                # Initialize larger embedding with Stage 2 values + random extension
                new_value = torch.zeros(value.shape[0], 512)
                new_value[:, :256] = value  # Copy Stage 2 embeddings
                new_value[:, 256:] = (
                    torch.randn(value.shape[0], 256) * 0.02
                )  # Random init for new dims
                adapted_state[key] = new_value
                logger.info(f"Expanded {key} from {value.shape} to {new_value.shape}")
            else:
                adapted_state[key] = value

        elif "pos_embedding" in key:
            # Position embeddings also need expansion
            if value.shape[1] == 256:
                new_value = torch.zeros(value.shape[0], 512)
                new_value[:, :256] = value
                new_value[:, 256:] = torch.randn(value.shape[0], 256) * 0.02
                adapted_state[key] = new_value
                logger.info(f"Expanded {key} from {value.shape} to {new_value.shape}")
            else:
                adapted_state[key] = value

        elif "transformer.layers" in key:
            # Only copy first 4 layers (Stage 2 had 4, Stage 3 has 6)
            layer_num = int(key.split(".")[2])
            if layer_num < 4:
                # Need to handle dimension changes in attention/FFN layers
                if any(
                    substr in key
                    for substr in [
                        "linear1.weight",
                        "linear2.weight",
                        "self_attn.in_proj_weight",
                        "self_attn.out_proj.weight",
                    ]
                ):
                    # These need dimension adaptation
                    logger.info(f"Skipping {key} - needs reinitialization for new dimensions")
                else:
                    adapted_state[key] = value

        elif "output_proj" in key:
            # Output projection needs to map from new hidden size
            logger.info(f"Skipping {key} - needs reinitialization for new hidden size")

        else:
            # Layer norm and other parameters
            if value.shape[0] == 256:
                # Expand normalization parameters
                new_value = torch.ones(512) if "weight" in key else torch.zeros(512)
                new_value[:256] = value
                adapted_state[key] = new_value
                logger.info(f"Expanded {key} from {value.shape} to {new_value.shape}")
            else:
                adapted_state[key] = value

    logger.info(f"Adapted {len(adapted_state)} parameters from Stage 2")
    logger.info("Remaining parameters will be randomly initialized")

    return adapted_state


def save_checkpoint(
    model_state: Dict,
    optimizer_state: Dict,
    epoch: int,
    step: int,
    loss: float,
    metadata: Dict,
    checkpoint_dir: str = "/tmp/checkpoints",
) -> str:
    """
    Save training checkpoint with all necessary information.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint_path = os.path.join(checkpoint_dir, f"stage3_checkpoint_epoch{epoch}_step{step}.pt")

    checkpoint = {
        "model_state_dict": model_state,
        "optimizer_state_dict": optimizer_state,
        "epoch": epoch,
        "step": step,
        "loss": loss,
        "metadata": metadata,
    }

    torch.save(checkpoint, checkpoint_path)
    logger.info(f"Saved checkpoint to {checkpoint_path}")

    # Also log to MLFlow
    if mlflow.active_run():
        mlflow.log_artifact(checkpoint_path, "checkpoints")
        mlflow.log_metric("checkpoint_loss", loss, step=step)

    return checkpoint_path


def load_checkpoint(checkpoint_path: str) -> Dict:
    """
    Load a training checkpoint.
    """
    logger.info(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    return checkpoint
