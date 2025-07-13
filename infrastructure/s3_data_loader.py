"""
S3-Compatible Data Loader for Ray Training

Provides high-performance, distributed data loading from MinIO S3 storage
with Ray Data integration for seamless distributed training.
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import boto3
import ray
import torch
from torch.utils.data import IterableDataset
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


@ray.remote
class S3DatasetShard:
    """Ray actor for loading data shards from S3."""

    def __init__(self, s3_config: Dict):
        self.s3_client = boto3.client(
            "s3",
            endpoint_url=s3_config["endpoint_url"],
            aws_access_key_id=s3_config["access_key"],
            aws_secret_access_key=s3_config["secret_key"],
            region_name=s3_config.get("region", "us-east-1"),
        )
        self.bucket = s3_config["bucket"]

    def load_shard(self, shard_key: str) -> List[Dict]:
        """Load a data shard from S3."""
        try:
            response = self.s3_client.get_object(Bucket=self.bucket, Key=shard_key)
            data = json.loads(response["Body"].read().decode("utf-8"))
            return data
        except Exception as e:
            logger.error(f"Failed to load shard {shard_key}: {e}")
            return []

    def list_shards(self, prefix: str) -> List[str]:
        """List available data shards with given prefix."""
        try:
            response = self.s3_client.list_objects_v2(Bucket=self.bucket, Prefix=prefix)
            return [obj["Key"] for obj in response.get("Contents", [])]
        except Exception as e:
            logger.error(f"Failed to list shards: {e}")
            return []


class RayS3DataLoader:
    """High-performance S3 data loader integrated with Ray."""

    def __init__(self, s3_config: Dict, tokenizer_name: str = "microsoft/DialoGPT-medium"):
        self.s3_config = s3_config
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Initialize Ray if not already done
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True)

        # Create S3 data shard actors
        self.num_actors = 4  # Adjust based on your needs
        self.shard_actors = [S3DatasetShard.remote(s3_config) for _ in range(self.num_actors)]

    def create_ray_dataset(
        self, dataset_name: str, stage_composition: Dict[str, float]
    ) -> ray.data.Dataset:
        """Create a Ray Dataset from S3 data with proper composition."""

        print(f"📊 Creating Ray dataset for {dataset_name} with composition: {stage_composition}")

        # Get all available shards for each category
        category_shards = {}
        for category in stage_composition.keys():
            prefix = f"{category}/"
            shards = ray.get(self.shard_actors[0].list_shards.remote(prefix))
            category_shards[category] = shards
            print(f"📦 Found {len(shards)} shards for {category}")

        # Create weighted sampling based on composition
        all_data = []
        for category, proportion in stage_composition.items():
            if category not in category_shards:
                continue

            shards = category_shards[category]
            num_shards_to_use = max(1, int(len(shards) * proportion))
            selected_shards = shards[:num_shards_to_use]

            print(
                f"🎯 Using {num_shards_to_use}/{len(shards)} shards for {category} ({proportion:.1%})"
            )

            # Load shards in parallel using Ray
            shard_futures = []
            for i, shard_key in enumerate(selected_shards):
                actor = self.shard_actors[i % self.num_actors]
                future = actor.load_shard.remote(shard_key)
                shard_futures.append(future)

            # Collect results
            category_data = []
            for future in shard_futures:
                shard_data = ray.get(future)
                category_data.extend(shard_data)

            # Add category label
            for item in category_data:
                item["category"] = category

            all_data.extend(category_data)

        print(f"✅ Loaded {len(all_data)} samples total")

        # Create Ray Dataset
        dataset = ray.data.from_items(all_data)

        # Shuffle for training
        dataset = dataset.random_shuffle()

        return dataset

    def create_training_iterator(
        self,
        dataset_name: str,
        stage_composition: Dict[str, float],
        batch_size: int = 32,
        max_length: int = 2048,
    ) -> Iterator[Dict[str, torch.Tensor]]:
        """Create a training data iterator."""

        # Create Ray dataset
        ray_dataset = self.create_ray_dataset(dataset_name, stage_composition)

        # Process and tokenize
        def tokenize_batch(batch):
            texts = []
            for item in batch:
                # Extract text based on category
                if item["category"] == "web":
                    text = item.get("text", "")
                elif item["category"] == "code":
                    text = item.get("code", item.get("content", ""))
                elif item["category"] == "math":
                    problem = item.get("problem", item.get("question", ""))
                    solution = item.get("solution", item.get("answer", ""))
                    text = (
                        f"Problem: {problem}\nSolution: {solution}"
                        if problem and solution
                        else problem or solution
                    )
                else:
                    text = str(item)

                texts.append(text)

            # Tokenize batch
            encoding = self.tokenizer(
                texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt"
            )

            return {
                "input_ids": encoding["input_ids"],
                "attention_mask": encoding["attention_mask"],
            }

        # Create iterator with batching and preprocessing
        return ray_dataset.iter_batches(
            batch_size=batch_size,
            batch_format="dict",
            prefetch_batches=2,  # Prefetch for performance
            local_shuffle_buffer_size=1000,
        ).map_batches(tokenize_batch)


class S3CheckpointManager:
    """Manages model checkpoints in S3 storage."""

    def __init__(self, s3_config: Dict):
        self.s3_client = boto3.client(
            "s3",
            endpoint_url=s3_config["endpoint_url"],
            aws_access_key_id=s3_config["access_key"],
            aws_secret_access_key=s3_config["secret_key"],
            region_name=s3_config.get("region", "us-east-1"),
        )
        self.bucket = s3_config["checkpoints_bucket"]

    def save_checkpoint(self, checkpoint_path: str, model_state: Dict, step: int):
        """Save checkpoint to S3."""
        try:
            # Save locally first
            local_path = f"/tmp/checkpoint_step_{step}.pt"
            torch.save(model_state, local_path)

            # Upload to S3
            s3_key = f"checkpoints/step_{step}/model.pt"
            self.s3_client.upload_file(local_path, self.bucket, s3_key)

            # Save metadata
            metadata = {"step": step, "timestamp": time.time(), "model_path": s3_key}
            self.s3_client.put_object(
                Bucket=self.bucket,
                Key=f"checkpoints/step_{step}/metadata.json",
                Body=json.dumps(metadata),
                ContentType="application/json",
            )

            logger.info(f"✅ Checkpoint saved to S3: {s3_key}")

            # Cleanup local file
            os.unlink(local_path)

        except Exception as e:
            logger.error(f"Failed to save checkpoint: {e}")

    def load_checkpoint(self, step: int) -> Optional[Dict]:
        """Load checkpoint from S3."""
        try:
            s3_key = f"checkpoints/step_{step}/model.pt"
            local_path = f"/tmp/checkpoint_step_{step}.pt"

            self.s3_client.download_file(self.bucket, s3_key, local_path)
            checkpoint = torch.load(local_path)

            os.unlink(local_path)
            return checkpoint

        except Exception as e:
            logger.error(f"Failed to load checkpoint: {e}")
            return None

    def list_checkpoints(self) -> List[int]:
        """List available checkpoint steps."""
        try:
            response = self.s3_client.list_objects_v2(
                Bucket=self.bucket, Prefix="checkpoints/", Delimiter="/"
            )

            steps = []
            for prefix in response.get("CommonPrefixes", []):
                prefix_name = prefix["Prefix"]
                if "step_" in prefix_name:
                    step = int(prefix_name.split("step_")[1].rstrip("/"))
                    steps.append(step)

            return sorted(steps)

        except Exception as e:
            logger.error(f"Failed to list checkpoints: {e}")
            return []


def get_s3_config_from_env() -> Dict:
    """Get S3 configuration from environment variables."""
    return {
        "endpoint_url": os.getenv("AWS_ENDPOINT_URL", "http://localhost:9000"),
        "access_key": os.getenv("AWS_ACCESS_KEY_ID", "sedd-trainer"),
        "secret_key": os.getenv("AWS_SECRET_ACCESS_KEY", "sedd-trainer-password-2024"),
        "region": os.getenv("AWS_REGION", "us-east-1"),
        "bucket": os.getenv("S3_BUCKET_DATASETS", "sedd-datasets"),
        "checkpoints_bucket": os.getenv("S3_BUCKET_CHECKPOINTS", "sedd-checkpoints"),
    }


# Example usage for Ray Train integration
def create_ray_train_dataset(stage_id: int = 1):
    """Create Ray dataset for training with proper stage composition."""

    # Stage compositions (from SmolLM3)
    stage_compositions = {
        1: {"web": 0.85, "code": 0.12, "math": 0.03},
        2: {"web": 0.75, "code": 0.15, "math": 0.10},
        3: {"web": 0.63, "code": 0.24, "math": 0.13},
    }

    composition = stage_compositions.get(stage_id, stage_compositions[1])

    # Create data loader
    s3_config = get_s3_config_from_env()
    data_loader = RayS3DataLoader(s3_config)

    # Create Ray dataset
    ray_dataset = data_loader.create_ray_dataset(f"stage_{stage_id}", composition)

    return ray_dataset


if __name__ == "__main__":
    # Test the S3 data loader
    import time

    print("🧪 Testing S3 Data Loader with Ray...")

    s3_config = get_s3_config_from_env()
    data_loader = RayS3DataLoader(s3_config)

    # Test creating a dataset
    composition = {"web": 0.5, "code": 0.3, "math": 0.2}

    try:
        ray_dataset = data_loader.create_ray_dataset("test", composition)
        print(f"✅ Created Ray dataset with {ray_dataset.count()} samples")

        # Test iterator
        iterator = data_loader.create_training_iterator("test", composition, batch_size=4)
        batch = next(iterator)
        print(f"✅ Got training batch: {batch['input_ids'].shape}")

    except Exception as e:
        print(f"❌ Error: {e}")

    print("🎉 S3 Data Loader test complete!")
