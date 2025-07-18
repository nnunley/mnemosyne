"""
SeaweedFS Checkpoint Manager for SEDD Training

Provides checkpoint saving and loading functionality with S3-compatible storage.
Integrates with Ray distributed training and MLflow tracking.
"""

import hashlib
import json
import logging
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union

import boto3
import mlflow
import ray
import torch
import torch.nn as nn
from botocore.config import Config
from dotenv import load_dotenv

# Load environment variables
load_dotenv(".env.cluster")


logger = logging.getLogger(__name__)


@dataclass
class CheckpointMetadata:
    """Metadata for a model checkpoint."""

    # Training info
    epoch: int
    global_step: int
    train_loss: float
    val_loss: Optional[float] = None

    # Model info
    model_config: Dict[str, Any] = None
    model_class: str = "SEDDModel"
    total_parameters: int = 0

    # Training state
    optimizer_state_included: bool = True
    learning_rate: float = 1e-4

    # Versioning
    checkpoint_version: str = "1.0"
    created_at: str = ""
    mlflow_run_id: Optional[str] = None

    # SmolLM phase info
    training_phase: str = "foundation"  # foundation, refinement, specialization
    phase_step: int = 0

    def __post_init__(self):
        if not self.created_at:
            self.created_at = datetime.now().isoformat()


class SeaweedFSCheckpointManager:
    """Manages model checkpoints using SeaweedFS S3-compatible storage."""

    def __init__(
        self,
        bucket_name: str = "sedd-checkpoints",
        endpoint_url: str = None,
        aws_access_key_id: str = None,
        aws_secret_access_key: str = None,
        region_name: str = "us-east-1",
        use_kubernetes_service: bool = True,
    ):
        """
        Initialize checkpoint manager with SeaweedFS connection.

        Args:
            bucket_name: S3 bucket name for checkpoints
            endpoint_url: S3 endpoint URL (auto-detected if None)
            aws_access_key_id: S3 access key (from env if None)
            aws_secret_access_key: S3 secret key (from env if None)
            region_name: AWS region (ignored by SeaweedFS but required)
            use_kubernetes_service: Use internal k8s service name
        """
        self.bucket_name = bucket_name

        # Get credentials from environment if not provided
        if aws_access_key_id is None:
            aws_access_key_id = os.getenv("SEAWEEDFS_ACCESS_KEY", "mnemosyne")
        if aws_secret_access_key is None:
            aws_secret_access_key = os.getenv(
                "SEAWEEDFS_SECRET_KEY", "<S3_SECRET>"
            )

        # Auto-detect endpoint based on environment
        if endpoint_url is None:
            if use_kubernetes_service and self._in_kubernetes():
                # Use internal service name when running in k8s
                endpoint_url = os.getenv(
                    "SEAWEEDFS_S3_ENDPOINT",
                    "http://seaweedfs-s3-external.seaweedfs.svc.cluster.local:8333",
                )
            else:
                # Use external NodePort for local development
                endpoint_url = os.getenv("SEAWEEDFS_S3_EXTERNAL", "http://<gpu-host>:30833")

        self.endpoint_url = endpoint_url
        logger.info(f"Connecting to SeaweedFS at {self.endpoint_url}")

        # Create S3 client with custom config for SeaweedFS
        self.s3_client = boto3.client(
            "s3",
            endpoint_url=self.endpoint_url,
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            region_name=region_name,
            config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
        )

        # Ensure bucket exists
        self._ensure_bucket_exists()

    def _in_kubernetes(self) -> bool:
        """Check if running inside a Kubernetes pod."""
        return os.path.exists("/var/run/secrets/kubernetes.io")

    def _ensure_bucket_exists(self):
        """Create bucket if it doesn't exist."""
        try:
            self.s3_client.head_bucket(Bucket=self.bucket_name)
            logger.info(f"Bucket '{self.bucket_name}' exists")
        except:
            try:
                self.s3_client.create_bucket(Bucket=self.bucket_name)
                logger.info(f"Created bucket '{self.bucket_name}'")
            except Exception as e:
                logger.warning(f"Could not create bucket: {e}")

    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        metadata: CheckpointMetadata,
        checkpoint_name: Optional[str] = None,
        save_optimizer: bool = True,
    ) -> str:
        """
        Save model checkpoint to SeaweedFS.

        Args:
            model: PyTorch model to save
            optimizer: Optimizer state to save
            metadata: Checkpoint metadata
            checkpoint_name: Custom checkpoint name (auto-generated if None)
            save_optimizer: Whether to save optimizer state

        Returns:
            S3 key of saved checkpoint
        """
        # Generate checkpoint name if not provided
        if checkpoint_name is None:
            checkpoint_name = self._generate_checkpoint_name(metadata)

        # Prepare checkpoint data
        checkpoint_data = {"model_state_dict": model.state_dict(), "metadata": asdict(metadata)}

        if save_optimizer and optimizer is not None:
            checkpoint_data["optimizer_state_dict"] = optimizer.state_dict()

        # Add MLflow run ID if available
        try:
            run = mlflow.active_run()
            if run:
                checkpoint_data["metadata"]["mlflow_run_id"] = run.info.run_id
        except:
            pass

        # Save checkpoint to temporary file
        temp_path = f"/tmp/{checkpoint_name}"
        torch.save(checkpoint_data, temp_path)

        # Upload to SeaweedFS
        s3_key = f"checkpoints/{checkpoint_name}"
        try:
            with open(temp_path, "rb") as f:
                self.s3_client.upload_fileobj(
                    f,
                    self.bucket_name,
                    s3_key,
                    ExtraArgs={
                        "Metadata": {
                            "epoch": str(metadata.epoch),
                            "global_step": str(metadata.global_step),
                            "train_loss": str(metadata.train_loss),
                            "training_phase": metadata.training_phase,
                            "model_class": metadata.model_class,
                        }
                    },
                )
            logger.info(f"Saved checkpoint to s3://{self.bucket_name}/{s3_key}")

            # Log to MLflow if active
            if mlflow.active_run():
                mlflow.log_metric("checkpoint_saved", 1.0, step=metadata.global_step)
                mlflow.log_text(
                    json.dumps(asdict(metadata), indent=2),
                    f"checkpoint_metadata_{metadata.epoch}.json",
                )

            return s3_key

        finally:
            # Clean up temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def load_checkpoint(
        self,
        checkpoint_key: str,
        model: Optional[nn.Module] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        map_location: Union[str, torch.device] = "cpu",
    ) -> Dict[str, Any]:
        """
        Load checkpoint from SeaweedFS.

        Args:
            checkpoint_key: S3 key of checkpoint to load
            model: Model to load state into (optional)
            optimizer: Optimizer to load state into (optional)
            map_location: Device to load tensors to

        Returns:
            Dictionary containing checkpoint data and metadata
        """
        # Ensure checkpoint_key includes the prefix
        if not checkpoint_key.startswith("checkpoints/"):
            checkpoint_key = f"checkpoints/{checkpoint_key}"

        # Download checkpoint to temporary file
        temp_path = f"/tmp/{Path(checkpoint_key).name}"
        try:
            self.s3_client.download_file(self.bucket_name, checkpoint_key, temp_path)
            logger.info(f"Downloaded checkpoint from s3://{self.bucket_name}/{checkpoint_key}")

            # Load checkpoint data
            checkpoint_data = torch.load(temp_path, map_location=map_location)

            # Load model state if model provided
            if model is not None:
                model.load_state_dict(checkpoint_data["model_state_dict"])
                logger.info("Loaded model state dict")

            # Load optimizer state if optimizer provided
            if optimizer is not None and "optimizer_state_dict" in checkpoint_data:
                optimizer.load_state_dict(checkpoint_data["optimizer_state_dict"])
                logger.info("Loaded optimizer state dict")

            return checkpoint_data

        finally:
            # Clean up temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def list_checkpoints(
        self,
        prefix: str = "checkpoints/",
        training_phase: Optional[str] = None,
    ) -> list:
        """
        List available checkpoints in SeaweedFS.

        Args:
            prefix: S3 prefix to search under
            training_phase: Filter by SmolLM training phase

        Returns:
            List of checkpoint metadata dictionaries
        """
        checkpoints = []

        try:
            paginator = self.s3_client.get_paginator("list_objects_v2")
            pages = paginator.paginate(Bucket=self.bucket_name, Prefix=prefix)

            for page in pages:
                if "Contents" in page:
                    for obj in page["Contents"]:
                        # Get object metadata
                        try:
                            head = self.s3_client.head_object(
                                Bucket=self.bucket_name, Key=obj["Key"]
                            )
                            metadata = head.get("Metadata", {})

                            # Filter by training phase if specified
                            if training_phase and metadata.get("training_phase") != training_phase:
                                continue

                            checkpoints.append(
                                {
                                    "key": obj["Key"],
                                    "size": obj["Size"],
                                    "last_modified": obj["LastModified"].isoformat(),
                                    "metadata": metadata,
                                }
                            )
                        except:
                            pass

            # Sort by last modified date
            checkpoints.sort(key=lambda x: x["last_modified"], reverse=True)
            logger.info(f"Found {len(checkpoints)} checkpoints")

        except Exception as e:
            logger.error(f"Error listing checkpoints: {e}")

        return checkpoints

    def get_latest_checkpoint(
        self,
        training_phase: Optional[str] = None,
    ) -> Optional[str]:
        """
        Get the most recent checkpoint key.

        Args:
            training_phase: Filter by SmolLM training phase

        Returns:
            S3 key of latest checkpoint or None
        """
        checkpoints = self.list_checkpoints(training_phase=training_phase)
        if checkpoints:
            return checkpoints[0]["key"]
        return None

    def _generate_checkpoint_name(self, metadata: CheckpointMetadata) -> str:
        """Generate checkpoint filename from metadata."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        phase_abbr = metadata.training_phase[:3]  # fou, ref, spe

        name = f"sedd_{phase_abbr}_epoch{metadata.epoch}_step{metadata.global_step}_{timestamp}.pt"
        return name

    def delete_checkpoint(self, checkpoint_key: str):
        """Delete a checkpoint from SeaweedFS."""
        try:
            self.s3_client.delete_object(Bucket=self.bucket_name, Key=checkpoint_key)
            logger.info(f"Deleted checkpoint: {checkpoint_key}")
        except Exception as e:
            logger.error(f"Error deleting checkpoint: {e}")


# Ray-compatible checkpoint manager
@ray.remote
class RayCheckpointManager:
    """Ray actor for distributed checkpoint management."""

    def __init__(self, **kwargs):
        self.manager = SeaweedFSCheckpointManager(**kwargs)

    def save_checkpoint(self, *args, **kwargs):
        return self.manager.save_checkpoint(*args, **kwargs)

    def load_checkpoint(self, *args, **kwargs):
        return self.manager.load_checkpoint(*args, **kwargs)

    def list_checkpoints(self, *args, **kwargs):
        return self.manager.list_checkpoints(*args, **kwargs)

    def get_latest_checkpoint(self, *args, **kwargs):
        return self.manager.get_latest_checkpoint(*args, **kwargs)


def create_checkpoint_manager(
    distributed: bool = False, **kwargs
) -> Union[SeaweedFSCheckpointManager, ray.actor.ActorHandle]:
    """
    Create checkpoint manager instance.

    Args:
        distributed: Whether to create Ray actor for distributed training
        **kwargs: Arguments passed to SeaweedFSCheckpointManager

    Returns:
        Checkpoint manager instance
    """
    if distributed and ray.is_initialized():
        return RayCheckpointManager.remote(**kwargs)
    else:
        return SeaweedFSCheckpointManager(**kwargs)
