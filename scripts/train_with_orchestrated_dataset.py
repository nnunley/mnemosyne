#!/usr/bin/env python3
"""
Training Script with Orchestrated Code Dataset

Integrates the orchestrated code dataset with the existing Mnemosyne training pipeline.
Automatically downloads and uses the latest orchestrated dataset for training.
"""

import argparse
import json
import logging
import os

# Set up paths for imports
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import boto3
import mlflow
import ray
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.train_production_mnemosyne import ProductionTrainer
from src.config.hyperparameters import get_hyperparameter_config
from src.training.ray_datasets import MnemosyneDataModule

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class OrchestratedCodeDataset(Dataset):
    """Dataset class for orchestrated code data."""

    def __init__(
        self, dataset_path: str, s3_config: Dict[str, str], max_length: int = 512, tokenizer=None
    ):
        self.dataset_path = dataset_path
        self.s3_config = s3_config
        self.max_length = max_length
        self.tokenizer = tokenizer

        # Load dataset index
        self.dataset_index = self._load_dataset_index()
        self.file_list = self.dataset_index["files"]

        logger.info(f"📚 Loaded orchestrated dataset with {len(self.file_list)} files")
        logger.info(f"📊 Dataset metadata: {self.dataset_index['metadata']}")

    def _load_dataset_index(self) -> Dict[str, Any]:
        """Load dataset index from S3."""
        s3_client = boto3.client(
            "s3",
            endpoint_url=self.s3_config["endpoint_url"],
            aws_access_key_id=self.s3_config["aws_access_key_id"],
            aws_secret_access_key=self.s3_config["aws_secret_access_key"],
        )

        # Parse S3 path
        if self.dataset_path.startswith("s3://"):
            bucket, key = self.dataset_path[5:].split("/", 1)
        else:
            raise ValueError(f"Invalid S3 path: {self.dataset_path}")

        # Download index file
        response = s3_client.get_object(Bucket=bucket, Key=key)
        index_data = json.loads(response["Body"].read().decode("utf-8"))

        return index_data

    def __len__(self) -> int:
        return len(self.file_list)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a single item from the dataset."""
        file_info = self.file_list[idx]

        # Load file content from S3
        content = self._load_file_content(file_info["s3_key"])

        # Tokenize if tokenizer is available
        if self.tokenizer:
            encoding = self.tokenizer(
                content["content"],
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
                return_tensors="pt",
            )

            return {
                "input_ids": encoding["input_ids"].squeeze(),
                "attention_mask": encoding["attention_mask"].squeeze(),
                "language": content["language"],
                "quality_score": content["quality_score"],
                "file_id": content["id"],
            }
        else:
            return {
                "content": content["content"],
                "language": content["language"],
                "quality_score": content["quality_score"],
                "file_id": content["id"],
            }

    def _load_file_content(self, s3_key: str) -> Dict[str, Any]:
        """Load file content from S3."""
        s3_client = boto3.client(
            "s3",
            endpoint_url=self.s3_config["endpoint_url"],
            aws_access_key_id=self.s3_config["aws_access_key_id"],
            aws_secret_access_key=self.s3_config["aws_secret_access_key"],
        )

        # Extract bucket from dataset path
        bucket = self.dataset_path.split("/")[2]

        response = s3_client.get_object(Bucket=bucket, Key=s3_key)
        content_data = json.loads(response["Body"].read().decode("utf-8"))

        return content_data

    def get_language_distribution(self) -> Dict[str, int]:
        """Get distribution of languages in the dataset."""
        language_counts = {}
        for file_info in self.file_list:
            lang = file_info.get("language", "unknown")
            language_counts[lang] = language_counts.get(lang, 0) + 1
        return language_counts

    def get_quality_stats(self) -> Dict[str, float]:
        """Get quality score statistics."""
        quality_scores = [file_info["quality_score"] for file_info in self.file_list]

        return {
            "mean": sum(quality_scores) / len(quality_scores),
            "min": min(quality_scores),
            "max": max(quality_scores),
            "std": (
                sum((x - sum(quality_scores) / len(quality_scores)) ** 2 for x in quality_scores)
                / len(quality_scores)
            )
            ** 0.5,
        }


class OrchestratedDataModule(MnemosyneDataModule):
    """Enhanced data module for orchestrated datasets."""

    def __init__(
        self,
        dataset_path: str,
        s3_config: Dict[str, str],
        batch_size: int = 32,
        num_workers: int = 4,
        max_length: int = 512,
        train_split: float = 0.8,
        val_split: float = 0.1,
        test_split: float = 0.1,
        tokenizer=None,
    ):
        super().__init__(
            bucket_name=s3_config.get("bucket_name", "mnemosyne-data"),
            s3_config=s3_config,
            batch_size=batch_size,
            num_workers=num_workers,
        )

        self.dataset_path = dataset_path
        self.max_length = max_length
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = test_split
        self.tokenizer = tokenizer

        # Load full dataset
        self.full_dataset = OrchestratedCodeDataset(
            dataset_path=dataset_path,
            s3_config=s3_config,
            max_length=max_length,
            tokenizer=tokenizer,
        )

        # Split dataset
        self._split_dataset()

        logger.info(f"📊 Dataset splits:")
        logger.info(f"  Train: {len(self.train_dataset)} samples")
        logger.info(f"  Validation: {len(self.val_dataset)} samples")
        logger.info(f"  Test: {len(self.test_dataset)} samples")

    def _split_dataset(self):
        """Split dataset into train/val/test."""
        total_size = len(self.full_dataset)

        train_size = int(total_size * self.train_split)
        val_size = int(total_size * self.val_split)
        test_size = total_size - train_size - val_size

        # Use stratified sampling to maintain language balance
        indices = list(range(total_size))

        # Simple random split (could be enhanced with stratification)
        import random

        random.shuffle(indices)

        train_indices = indices[:train_size]
        val_indices = indices[train_size : train_size + val_size]
        test_indices = indices[train_size + val_size :]

        # Create subset datasets
        self.train_dataset = torch.utils.data.Subset(self.full_dataset, train_indices)
        self.val_dataset = torch.utils.data.Subset(self.full_dataset, val_indices)
        self.test_dataset = torch.utils.data.Subset(self.full_dataset, test_indices)

    def train_dataloader(self) -> DataLoader:
        """Create training dataloader."""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader:
        """Create validation dataloader."""
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=False,
        )

    def test_dataloader(self) -> DataLoader:
        """Create test dataloader."""
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=False,
        )

    def get_dataset_info(self) -> Dict[str, Any]:
        """Get comprehensive dataset information."""
        return {
            "total_samples": len(self.full_dataset),
            "train_samples": len(self.train_dataset),
            "val_samples": len(self.val_dataset),
            "test_samples": len(self.test_dataset),
            "language_distribution": self.full_dataset.get_language_distribution(),
            "quality_stats": self.full_dataset.get_quality_stats(),
            "dataset_metadata": self.full_dataset.dataset_index["metadata"],
        }


class EnhancedProductionTrainer(ProductionTrainer):
    """Enhanced trainer for orchestrated datasets."""

    def __init__(
        self,
        config_name: str = "full",
        ray_address: Optional[str] = None,
        num_workers: int = 4,
        experiment_name: str = "mnemosyne_orchestrated_training",
        s3_endpoint: str = "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333",
        s3_access_key: str = "admin",
        s3_secret_key: str = "admin_secret",
        dataset_path: Optional[str] = None,
    ):
        super().__init__(
            config_name=config_name,
            ray_address=ray_address,
            num_workers=num_workers,
            experiment_name=experiment_name,
            s3_endpoint=s3_endpoint,
            s3_access_key=s3_access_key,
            s3_secret_key=s3_secret_key,
        )

        # Find latest orchestrated dataset if not specified
        if dataset_path is None:
            dataset_path = self._find_latest_orchestrated_dataset()

        self.dataset_path = dataset_path

        # Replace data module with orchestrated version
        self.data_module = OrchestratedDataModule(
            dataset_path=self.dataset_path,
            s3_config=self.s3_config,
            batch_size=self.config.training.batch_size,
            num_workers=num_workers,
            max_length=self.config.data.max_length
            if hasattr(self.config.data, "max_length")
            else 512,
        )

        logger.info(f"🎯 Using orchestrated dataset: {self.dataset_path}")

        # Log dataset information
        dataset_info = self.data_module.get_dataset_info()
        logger.info(f"📊 Dataset info: {dataset_info}")

    def _find_latest_orchestrated_dataset(self) -> str:
        """Find the latest orchestrated dataset in S3."""
        s3_client = boto3.client(
            "s3",
            endpoint_url=self.s3_config["endpoint_url"],
            aws_access_key_id=self.s3_config["aws_access_key_id"],
            aws_secret_access_key=self.s3_config["aws_secret_access_key"],
        )

        bucket_name = "mnemosyne-data"
        prefix = "code-datasets/"

        # List all index files
        response = s3_client.list_objects_v2(Bucket=bucket_name, Prefix=prefix, Delimiter="/")

        index_files = []
        for obj in response.get("Contents", []):
            if obj["Key"].endswith("index.json"):
                index_files.append(obj)

        if not index_files:
            raise FileNotFoundError("No orchestrated datasets found in S3")

        # Find the most recent dataset
        latest_file = max(index_files, key=lambda x: x["LastModified"])
        latest_path = f"s3://{bucket_name}/{latest_file['Key']}"

        logger.info(f"📅 Found latest orchestrated dataset: {latest_path}")
        logger.info(f"🕒 Created: {latest_file['LastModified']}")

        return latest_path

    def train_with_orchestrated_data(
        self,
        max_steps: int = 50000,
        eval_steps: int = 1000,
        save_steps: int = 5000,
        gradient_accumulation_steps: int = 4,
        resume_from_checkpoint: Optional[str] = None,
        use_curriculum_learning: bool = True,
    ):
        """Train with orchestrated data including curriculum learning."""

        with mlflow.start_run():
            # Log enhanced parameters
            dataset_info = self.data_module.get_dataset_info()

            mlflow.log_params(
                {
                    **{
                        "config_name": self.config_name,
                        "max_steps": max_steps,
                        "eval_steps": eval_steps,
                        "save_steps": save_steps,
                        "num_workers": self.num_workers,
                        "gradient_accumulation_steps": gradient_accumulation_steps,
                        "dataset_path": self.dataset_path,
                        "use_curriculum_learning": use_curriculum_learning,
                    },
                    **{
                        f"dataset_{k}": v
                        for k, v in dataset_info.items()
                        if not isinstance(v, dict)
                    },
                }
            )

            # Log dataset statistics
            for lang, count in dataset_info["language_distribution"].items():
                mlflow.log_metric(f"dataset_lang_{lang}", count)

            for stat, value in dataset_info["quality_stats"].items():
                mlflow.log_metric(f"dataset_quality_{stat}", value)

            # Run training with curriculum learning if enabled
            if use_curriculum_learning:
                return self._train_with_curriculum(
                    max_steps=max_steps,
                    eval_steps=eval_steps,
                    save_steps=save_steps,
                    gradient_accumulation_steps=gradient_accumulation_steps,
                    resume_from_checkpoint=resume_from_checkpoint,
                )
            else:
                return self.train(
                    max_steps=max_steps,
                    eval_steps=eval_steps,
                    save_steps=save_steps,
                    gradient_accumulation_steps=gradient_accumulation_steps,
                    resume_from_checkpoint=resume_from_checkpoint,
                )

    def _train_with_curriculum(
        self,
        max_steps: int,
        eval_steps: int,
        save_steps: int,
        gradient_accumulation_steps: int,
        resume_from_checkpoint: Optional[str] = None,
    ) -> str:
        """Train with curriculum learning strategy."""
        logger.info("🎓 Starting curriculum learning training")

        # Curriculum phases based on quality scores
        curriculum_phases = [
            {"name": "high_quality", "min_quality": 0.8, "steps_ratio": 0.3},
            {"name": "medium_quality", "min_quality": 0.6, "steps_ratio": 0.4},
            {"name": "all_quality", "min_quality": 0.0, "steps_ratio": 0.3},
        ]

        total_trained_steps = 0

        for phase_idx, phase in enumerate(curriculum_phases):
            phase_steps = int(max_steps * phase["steps_ratio"])
            logger.info(f"📚 Curriculum Phase {phase_idx + 1}: {phase['name']}")
            logger.info(f"   Quality threshold: {phase['min_quality']}")
            logger.info(f"   Steps: {phase_steps}")

            # Filter dataset for this phase
            # Note: This would require implementing quality-based filtering in the dataset

            # Train for this phase
            phase_checkpoint = self.train(
                max_steps=phase_steps,
                eval_steps=eval_steps,
                save_steps=save_steps,
                gradient_accumulation_steps=gradient_accumulation_steps,
                resume_from_checkpoint=resume_from_checkpoint,
            )

            total_trained_steps += phase_steps
            resume_from_checkpoint = phase_checkpoint

            # Log curriculum progress
            mlflow.log_metrics(
                {
                    f"curriculum_phase": phase_idx + 1,
                    f"curriculum_steps_completed": total_trained_steps,
                },
                step=total_trained_steps,
            )

        logger.info("🎓 Curriculum learning completed!")
        return resume_from_checkpoint


def main():
    """Main training entry point."""
    parser = argparse.ArgumentParser(description="Train Mnemosyne with Orchestrated Code Dataset")
    parser.add_argument("--config", default="full", help="Configuration name")
    parser.add_argument("--ray-address", help="Ray cluster address")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of workers")
    parser.add_argument("--max-steps", type=int, default=50000, help="Maximum training steps")
    parser.add_argument("--eval-steps", type=int, default=1000, help="Evaluation frequency")
    parser.add_argument("--save-steps", type=int, default=5000, help="Checkpoint frequency")
    parser.add_argument(
        "--gradient-accumulation", type=int, default=4, help="Gradient accumulation steps"
    )
    parser.add_argument("--resume", help="Resume from checkpoint")
    parser.add_argument(
        "--experiment", default="mnemosyne_orchestrated_training", help="Experiment name"
    )
    parser.add_argument(
        "--dataset-path", help="Path to orchestrated dataset (auto-detected if not provided)"
    )
    parser.add_argument(
        "--curriculum-learning", action="store_true", help="Use curriculum learning"
    )
    parser.add_argument("--evaluate-only", help="Only evaluate this checkpoint")

    args = parser.parse_args()

    # Initialize enhanced trainer
    trainer = EnhancedProductionTrainer(
        config_name=args.config,
        ray_address=args.ray_address,
        num_workers=args.num_workers,
        experiment_name=args.experiment,
        dataset_path=args.dataset_path,
    )

    if args.evaluate_only:
        # Evaluation only
        metrics = trainer.evaluate_model(args.evaluate_only)
        print("📊 Evaluation Results:")
        for key, value in metrics.items():
            print(f"  {key}: {value:.4f}")
    else:
        # Training
        final_checkpoint = trainer.train_with_orchestrated_data(
            max_steps=args.max_steps,
            eval_steps=args.eval_steps,
            save_steps=args.save_steps,
            gradient_accumulation_steps=args.gradient_accumulation,
            resume_from_checkpoint=args.resume,
            use_curriculum_learning=args.curriculum_learning,
        )

        print(f"✅ Training completed! Final checkpoint: {final_checkpoint}")


if __name__ == "__main__":
    main()
