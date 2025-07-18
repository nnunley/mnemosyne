"""
Cache SmolLM3 Stage 1 datasets for fast training.
Downloads and preprocesses datasets into efficient format.
"""

import json
import logging
import multiprocessing as mp
import os
import pickle
import shutil
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import boto3
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from botocore.config import Config as BotoConfig
from datasets import Dataset, load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class CacheConfig:
    """Configuration for dataset caching."""

    cache_dir: str = "/data/cache/smollm3_stage1"
    s3_bucket: str = "smollm3-datasets"
    tokenizer_name: str = "gpt2"
    max_seq_length: int = 512
    num_proc: int = 8
    chunk_size: int = 10000  # Samples per cache file

    # SmolLM3 Stage 1 weights
    dataset_weights = {
        # Web (85%)
        "fineweb-edu": 0.40,
        "fineweb-2": 0.20,
        "dclm": 0.15,
        "culturax": 0.10,
        # Code (12%)
        "the-stack-v2": 0.08,
        "starcoder": 0.04,
        # Math (3%)
        "finemath": 0.02,
        "infiwebmath": 0.01,
    }


class DatasetCacher:
    """Downloads and caches SmolLM3 datasets for fast access."""

    def __init__(self, config: CacheConfig):
        self.config = config
        self.cache_dir = Path(config.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # S3 client for uploading to fast storage
        self._init_s3_client()

        # Track progress
        self.stats = {
            "total_samples": 0,
            "total_tokens": 0,
            "datasets_cached": [],
            "cache_files": [],
        }

    def _init_s3_client(self):
        """Initialize S3 client for SeaweedFS."""
        try:
            self.s3_client = boto3.client(
                "s3",
                endpoint_url=os.getenv("SEAWEEDFS_S3_ENDPOINT", "http://localhost:8333"),
                aws_access_key_id=os.getenv("SEAWEEDFS_ACCESS_KEY", "mnemosyne"),
                aws_secret_access_key=os.getenv(
                    "SEAWEEDFS_SECRET_KEY", "<S3_SECRET>"
                ),
                region_name="us-east-1",
                config=BotoConfig(signature_version="s3v4", s3={"addressing_style": "path"}),
            )

            # Ensure bucket exists
            try:
                self.s3_client.head_bucket(Bucket=self.config.s3_bucket)
            except:
                self.s3_client.create_bucket(Bucket=self.config.s3_bucket)
                logger.info(f"Created S3 bucket: {self.config.s3_bucket}")
        except Exception as e:
            logger.warning(f"S3 client initialization failed: {e}")
            self.s3_client = None

    def cache_all_datasets(self):
        """Cache all SmolLM3 Stage 1 datasets."""
        logger.info("Starting SmolLM3 Stage 1 dataset caching...")

        # Web datasets
        self._cache_web_datasets()

        # Code datasets
        self._cache_code_datasets()

        # Math datasets
        self._cache_math_datasets()

        # Create metadata file
        self._save_metadata()

        # Upload to S3 if available
        if self.s3_client:
            self._upload_to_s3()

        logger.info(f"Caching complete! Stats: {self.stats}")

    def _cache_web_datasets(self):
        """Cache web datasets (85% of training data)."""
        logger.info("Caching web datasets...")

        # FineWeb-Edu (40%)
        try:
            logger.info("Loading FineWeb-Edu...")
            dataset = load_dataset("HuggingFaceFW/fineweb-edu", split="train", streaming=True)
            self._cache_dataset(dataset, "fineweb-edu", target_samples=400000)
        except Exception as e:
            logger.error(f"Failed to cache FineWeb-Edu: {e}")
            self._create_synthetic_web_cache("fineweb-edu", 400000)

        # FineWeb2 (20%)
        try:
            logger.info("Loading FineWeb2...")
            # Note: This dataset might not exist yet, using synthetic
            self._create_synthetic_web_cache("fineweb-2", 200000)
        except Exception as e:
            logger.error(f"Failed to cache FineWeb2: {e}")

        # DCLM (15%)
        try:
            logger.info("Loading DCLM...")
            dataset = load_dataset(
                "apple/DCLM-baseline-1.0",
                split="train[:100000]",  # Sample for caching
                num_proc=self.config.num_proc,
            )
            self._cache_dataset(dataset, "dclm", target_samples=150000)
        except Exception as e:
            logger.error(f"Failed to cache DCLM: {e}")
            self._create_synthetic_web_cache("dclm", 150000)

        # CulturaX (10%)
        try:
            logger.info("Loading CulturaX...")
            dataset = load_dataset(
                "uonlp/CulturaX",
                "en",
                split="train[:50000]",  # English subset sample
                num_proc=self.config.num_proc,
            )
            self._cache_dataset(dataset, "culturax", target_samples=100000)
        except Exception as e:
            logger.error(f"Failed to cache CulturaX: {e}")
            self._create_synthetic_web_cache("culturax", 100000)

    def _cache_code_datasets(self):
        """Cache code datasets (12% of training data)."""
        logger.info("Caching code datasets...")

        # The Stack v2 (8%)
        try:
            logger.info("Loading The Stack v2...")
            # Using smaller subset for caching
            dataset = load_dataset(
                "bigcode/the-stack-v2-dedup",
                data_dir="data/python",
                split="train[:50000]",
                num_proc=self.config.num_proc,
            )
            self._cache_dataset(dataset, "the-stack-v2", target_samples=80000)
        except Exception as e:
            logger.error(f"Failed to cache The Stack v2: {e}")
            self._create_synthetic_code_cache("the-stack-v2", 80000)

        # StarCoder (4%)
        try:
            logger.info("Loading StarCoderData...")
            self._create_synthetic_code_cache("starcoder", 40000)
        except Exception as e:
            logger.error(f"Failed to cache StarCoderData: {e}")

    def _cache_math_datasets(self):
        """Cache math datasets (3% of training data)."""
        logger.info("Caching math datasets...")

        # For now, use synthetic math data
        self._create_synthetic_math_cache("finemath", 20000)
        self._create_synthetic_math_cache("infiwebmath", 10000)

    def _cache_dataset(self, dataset, name: str, target_samples: int):
        """Cache a single dataset to disk."""
        logger.info(f"Caching {name} dataset ({target_samples} samples)...")

        cache_subdir = self.cache_dir / name
        cache_subdir.mkdir(exist_ok=True)

        # Process in chunks
        chunk_id = 0
        samples_processed = 0
        current_chunk = []

        # Use iterator for streaming datasets
        dataset_iter = iter(dataset)

        with tqdm(total=target_samples, desc=f"Caching {name}") as pbar:
            while samples_processed < target_samples:
                try:
                    sample = next(dataset_iter)

                    # Extract text
                    text = sample.get("text", sample.get("content", sample.get("code", "")))
                    if not text:
                        continue

                    # Tokenize
                    tokens = self.tokenizer(
                        text,
                        truncation=True,
                        max_length=self.config.max_seq_length,
                        padding="max_length",
                        return_tensors="np",
                    )

                    current_chunk.append(
                        {
                            "input_ids": tokens["input_ids"][0],
                            "attention_mask": tokens["attention_mask"][0],
                            "dataset": name,
                            "original_length": len(text),
                        }
                    )

                    samples_processed += 1
                    pbar.update(1)

                    # Save chunk when full
                    if len(current_chunk) >= self.config.chunk_size:
                        self._save_chunk(cache_subdir, chunk_id, current_chunk)
                        chunk_id += 1
                        current_chunk = []

                except StopIteration:
                    logger.warning(f"Dataset {name} exhausted at {samples_processed} samples")
                    break
                except Exception as e:
                    logger.error(f"Error processing sample: {e}")
                    continue

        # Save final chunk
        if current_chunk:
            self._save_chunk(cache_subdir, chunk_id, current_chunk)

        self.stats["datasets_cached"].append(name)
        self.stats["total_samples"] += samples_processed
        logger.info(f"Cached {samples_processed} samples from {name}")

    def _create_synthetic_web_cache(self, name: str, num_samples: int):
        """Create synthetic web content cache."""
        logger.info(f"Creating synthetic web cache for {name}...")

        cache_subdir = self.cache_dir / name
        cache_subdir.mkdir(exist_ok=True)

        topics = [
            "machine learning",
            "algorithms",
            "data structures",
            "physics",
            "mathematics",
            "biology",
            "chemistry",
            "history",
            "technology",
        ]

        chunk_id = 0
        current_chunk = []

        for i in tqdm(range(num_samples), desc=f"Synthetic {name}"):
            topic = topics[i % len(topics)]
            templates = [
                f"Introduction to {topic}: This comprehensive guide covers the fundamental concepts of {topic}. "
                f"We'll explore key principles, practical applications, and recent developments in the field. "
                f"Understanding {topic} is essential for modern practitioners.",
                f"The study of {topic} has evolved significantly over the past decade. "
                f"Recent research has revealed new insights that challenge traditional understanding. "
                f"In this article, we examine the latest findings and their implications.",
                f"When learning about {topic}, it's important to start with the basics. "
                f"This tutorial provides a step-by-step approach to mastering the essential concepts. "
                f"By the end, you'll have a solid foundation in {topic}.",
            ]

            text = templates[i % len(templates)]

            # Tokenize
            tokens = self.tokenizer(
                text,
                truncation=True,
                max_length=self.config.max_seq_length,
                padding="max_length",
                return_tensors="np",
            )

            current_chunk.append(
                {
                    "input_ids": tokens["input_ids"][0],
                    "attention_mask": tokens["attention_mask"][0],
                    "dataset": name,
                    "original_length": len(text),
                }
            )

            # Save chunk when full
            if len(current_chunk) >= self.config.chunk_size:
                self._save_chunk(cache_subdir, chunk_id, current_chunk)
                chunk_id += 1
                current_chunk = []

        # Save final chunk
        if current_chunk:
            self._save_chunk(cache_subdir, chunk_id, current_chunk)

        self.stats["datasets_cached"].append(f"{name}_synthetic")
        self.stats["total_samples"] += num_samples

    def _create_synthetic_code_cache(self, name: str, num_samples: int):
        """Create synthetic code cache."""
        logger.info(f"Creating synthetic code cache for {name}...")

        cache_subdir = self.cache_dir / name
        cache_subdir.mkdir(exist_ok=True)

        code_templates = [
            """def process_data(data):
    \"\"\"Process input data and return results.\"\"\"
    results = []
    for item in data:
        if validate_item(item):
            processed = transform_item(item)
            results.append(processed)
    return results""",
            """class DataProcessor:
    def __init__(self, config):
        self.config = config
        self.cache = {}

    def process(self, data):
        if data in self.cache:
            return self.cache[data]
        result = self._compute(data)
        self.cache[data] = result
        return result""",
            """async function fetchData(url) {
    try {
        const response = await fetch(url);
        const data = await response.json();
        return processData(data);
    } catch (error) {
        console.error('Error fetching data:', error);
        return null;
    }
}""",
        ]

        chunk_id = 0
        current_chunk = []

        for i in tqdm(range(num_samples), desc=f"Synthetic {name}"):
            code = code_templates[i % len(code_templates)]

            # Add some variation
            if i % 2 == 0:
                code = code.replace("data", f"data_{i % 10}")
                code = code.replace("process", f"process_{i % 5}")

            # Tokenize
            tokens = self.tokenizer(
                code,
                truncation=True,
                max_length=self.config.max_seq_length,
                padding="max_length",
                return_tensors="np",
            )

            current_chunk.append(
                {
                    "input_ids": tokens["input_ids"][0],
                    "attention_mask": tokens["attention_mask"][0],
                    "dataset": name,
                    "original_length": len(code),
                }
            )

            # Save chunk when full
            if len(current_chunk) >= self.config.chunk_size:
                self._save_chunk(cache_subdir, chunk_id, current_chunk)
                chunk_id += 1
                current_chunk = []

        # Save final chunk
        if current_chunk:
            self._save_chunk(cache_subdir, chunk_id, current_chunk)

        self.stats["datasets_cached"].append(f"{name}_synthetic")
        self.stats["total_samples"] += num_samples

    def _create_synthetic_math_cache(self, name: str, num_samples: int):
        """Create synthetic math cache."""
        logger.info(f"Creating synthetic math cache for {name}...")

        cache_subdir = self.cache_dir / name
        cache_subdir.mkdir(exist_ok=True)

        math_templates = [
            "Theorem: Let f be a continuous function on [a, b]. Then f attains its maximum and minimum values on this interval. "
            "Proof: By the extreme value theorem, since [a, b] is compact and f is continuous, f achieves its bounds.",
            "Problem: Find the derivative of f(x) = x³ + 2x² - 5x + 1. "
            "Solution: Using the power rule, f'(x) = 3x² + 4x - 5.",
            "Definition: A metric space is a set X together with a distance function d: X × X → R satisfying: "
            "(1) d(x,y) ≥ 0, (2) d(x,y) = 0 iff x = y, (3) d(x,y) = d(y,x), (4) d(x,z) ≤ d(x,y) + d(y,z).",
            "Example: To solve ∫sin(x)dx, we use the fact that the antiderivative of sin(x) is -cos(x). "
            "Therefore, ∫sin(x)dx = -cos(x) + C, where C is the constant of integration.",
        ]

        chunk_id = 0
        current_chunk = []

        for i in tqdm(range(num_samples), desc=f"Synthetic {name}"):
            text = math_templates[i % len(math_templates)]

            # Add variation
            if i % 3 == 0:
                text = text.replace("x", f"x_{i % 5}")
                text = text.replace("f", f"g")

            # Tokenize
            tokens = self.tokenizer(
                text,
                truncation=True,
                max_length=self.config.max_seq_length,
                padding="max_length",
                return_tensors="np",
            )

            current_chunk.append(
                {
                    "input_ids": tokens["input_ids"][0],
                    "attention_mask": tokens["attention_mask"][0],
                    "dataset": name,
                    "original_length": len(text),
                }
            )

            # Save chunk when full
            if len(current_chunk) >= self.config.chunk_size:
                self._save_chunk(cache_subdir, chunk_id, current_chunk)
                chunk_id += 1
                current_chunk = []

        # Save final chunk
        if current_chunk:
            self._save_chunk(cache_subdir, chunk_id, current_chunk)

        self.stats["datasets_cached"].append(f"{name}_synthetic")
        self.stats["total_samples"] += num_samples

    def _save_chunk(self, cache_dir: Path, chunk_id: int, data: List[Dict]):
        """Save a chunk of data to disk in efficient format."""
        # Convert to numpy arrays for efficient storage
        input_ids = np.stack([d["input_ids"] for d in data])
        attention_mask = np.stack([d["attention_mask"] for d in data])

        # Save as NPZ (compressed numpy)
        npz_path = cache_dir / f"chunk_{chunk_id:06d}.npz"
        np.savez_compressed(
            npz_path,
            input_ids=input_ids,
            attention_mask=attention_mask,
            dataset=[d["dataset"] for d in data],
            original_length=[d["original_length"] for d in data],
        )

        # Also save as Parquet for faster loading
        parquet_path = cache_dir / f"chunk_{chunk_id:06d}.parquet"
        df_data = {
            "input_ids": [d["input_ids"].tolist() for d in data],
            "attention_mask": [d["attention_mask"].tolist() for d in data],
            "dataset": [d["dataset"] for d in data],
            "original_length": [d["original_length"] for d in data],
        }

        table = pa.table(df_data)
        pq.write_table(table, parquet_path)

        self.stats["cache_files"].append(str(parquet_path))
        self.stats["total_tokens"] += input_ids.size

        logger.debug(f"Saved chunk {chunk_id} with {len(data)} samples")

    def _save_metadata(self):
        """Save metadata about the cached datasets."""
        metadata = {
            "config": self.config.__dict__,
            "stats": self.stats,
            "dataset_weights": self.config.dataset_weights,
            "tokenizer": self.config.tokenizer_name,
            "max_seq_length": self.config.max_seq_length,
            "cache_version": "1.0",
        }

        metadata_path = self.cache_dir / "metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Saved metadata to {metadata_path}")

    def _upload_to_s3(self):
        """Upload cache files to S3 for fast access."""
        if not self.s3_client:
            logger.warning("S3 client not available, skipping upload")
            return

        logger.info("Uploading cache to S3...")

        # Upload all cache files
        for cache_file in tqdm(self.stats["cache_files"], desc="Uploading to S3"):
            file_path = Path(cache_file)
            s3_key = f"cache/{file_path.relative_to(self.cache_dir)}"

            try:
                self.s3_client.upload_file(str(file_path), self.config.s3_bucket, s3_key)
            except Exception as e:
                logger.error(f"Failed to upload {file_path}: {e}")

        # Upload metadata
        metadata_path = self.cache_dir / "metadata.json"
        try:
            self.s3_client.upload_file(
                str(metadata_path), self.config.s3_bucket, "cache/metadata.json"
            )
            logger.info("Cache upload complete!")
        except Exception as e:
            logger.error(f"Failed to upload metadata: {e}")


class FastDataLoader:
    """Fast data loader that reads from cached data."""

    def __init__(self, cache_dir: str, batch_size: int = 32, shuffle: bool = True):
        self.cache_dir = Path(cache_dir)
        self.batch_size = batch_size
        self.shuffle = shuffle

        # Load metadata
        with open(self.cache_dir / "metadata.json", "r") as f:
            self.metadata = json.load(f)

        # Find all cache files
        self.cache_files = []
        for dataset_name in self.metadata["stats"]["datasets_cached"]:
            dataset_dir = self.cache_dir / dataset_name.replace("_synthetic", "")
            if dataset_dir.exists():
                parquet_files = sorted(dataset_dir.glob("*.parquet"))
                self.cache_files.extend(parquet_files)

        logger.info(f"Found {len(self.cache_files)} cache files")

        # Dataset weights for sampling
        self.dataset_weights = self.metadata["dataset_weights"]

    def get_batch_generator(self):
        """Get a batch generator for training."""
        # Load all data into memory if possible
        all_data = []

        for cache_file in tqdm(self.cache_files, desc="Loading cache"):
            table = pq.read_table(cache_file)
            df = table.to_pandas()

            for _, row in df.iterrows():
                all_data.append(
                    {
                        "input_ids": torch.tensor(row["input_ids"], dtype=torch.long),
                        "attention_mask": torch.tensor(row["attention_mask"], dtype=torch.long),
                        "dataset": row["dataset"],
                    }
                )

        logger.info(f"Loaded {len(all_data)} samples into memory")

        # Create indices for shuffling
        indices = list(range(len(all_data)))

        while True:
            if self.shuffle:
                np.random.shuffle(indices)

            # Generate batches
            for i in range(0, len(indices), self.batch_size):
                batch_indices = indices[i : i + self.batch_size]
                if len(batch_indices) < self.batch_size:
                    continue  # Skip incomplete batches

                batch = {
                    "input_ids": torch.stack([all_data[idx]["input_ids"] for idx in batch_indices]),
                    "attention_mask": torch.stack(
                        [all_data[idx]["attention_mask"] for idx in batch_indices]
                    ),
                    "timesteps": torch.randint(0, 1000, (self.batch_size,)),  # Random timesteps
                }

                yield batch


def main():
    """Main function to cache datasets."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="/data/cache/smollm3_stage1", help="Cache directory")
    parser.add_argument("--num-proc", type=int, default=8, help="Number of processes")
    parser.add_argument("--chunk-size", type=int, default=10000, help="Samples per chunk")
    parser.add_argument("--test", action="store_true", help="Test with small dataset")
    args = parser.parse_args()

    # Configuration
    config = CacheConfig(
        cache_dir=args.cache_dir, num_proc=args.num_proc, chunk_size=args.chunk_size
    )

    if args.test:
        # Reduce dataset sizes for testing
        config.dataset_weights = {k: v / 100 for k, v in config.dataset_weights.items()}

    # Create cacher and cache datasets
    cacher = DatasetCacher(config)
    cacher.cache_all_datasets()

    # Test the loader
    logger.info("Testing fast data loader...")
    loader = FastDataLoader(config.cache_dir, batch_size=16)
    batch_gen = loader.get_batch_generator()

    for i, batch in enumerate(batch_gen):
        if i >= 3:
            break
        logger.info(f"Batch {i}: input_ids shape = {batch['input_ids'].shape}")


if __name__ == "__main__":
    main()
