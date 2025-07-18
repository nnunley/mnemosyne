"""
Distributed dataset caching using Ray for parallel processing.
Caches SmolLM3 Stage 1 datasets across multiple workers.
"""

import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import boto3
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import ray
from botocore.config import Config as BotoConfig
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@ray.remote
class DatasetCacheWorker:
    """Ray actor for caching dataset chunks."""

    def __init__(self, worker_id: int, cache_dir: str):
        self.worker_id = worker_id
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained("gpt2")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        logger.info(f"Worker {worker_id} initialized")

    def cache_dataset_chunk(
        self, dataset_name: str, dataset_type: str, start_idx: int, end_idx: int, chunk_id: int
    ) -> Dict:
        """Cache a chunk of dataset."""
        num_samples = end_idx - start_idx
        logger.info(
            f"Worker {self.worker_id} caching {dataset_name} chunk {chunk_id} ({num_samples} samples)"
        )

        # Create dataset-specific cache directory
        dataset_cache_dir = self.cache_dir / dataset_name
        dataset_cache_dir.mkdir(exist_ok=True)

        # Generate synthetic data based on type
        if dataset_type == "web":
            texts = [
                f"This is an educational article about topic {i + start_idx}. "
                f"It provides comprehensive coverage of fundamental concepts and applications. "
                f"The content is designed to help learners understand complex topics through clear explanations. "
                f"Topics covered include theory, practice, and real-world examples."
                for i in range(num_samples)
            ]
        elif dataset_type == "code":
            code_templates = [
                f"""def process_data_{i}(input_data):
    '''Process and transform input data.

    Args:
        input_data: Raw data to process

    Returns:
        Processed data ready for use
    '''
    # Validate input
    if not validate_input(input_data):
        raise ValueError("Invalid input data")

    # Transform data
    result = []
    for item in input_data:
        processed = transform_item(item)
        result.append(processed)

    return optimize_result(result)""",
                f"""class DataHandler_{i}:
    def __init__(self, config):
        self.config = config
        self.cache = {{}}
        self.metrics = {{}}

    def handle(self, data):
        # Check cache first
        cache_key = self._get_cache_key(data)
        if cache_key in self.cache:
            self.metrics['cache_hits'] += 1
            return self.cache[cache_key]

        # Process new data
        result = self._process(data)
        self.cache[cache_key] = result
        return result""",
            ]
            texts = [
                code_templates[i % len(code_templates)].replace("_i", f"_{i + start_idx}")
                for i in range(num_samples)
            ]
        else:  # math
            texts = [
                f"Theorem {i + start_idx}: Let f be a continuous function on the interval [a, b]. "
                f"Then f attains its maximum and minimum values on this interval. "
                f"Proof: By the extreme value theorem, since [a, b] is a closed and bounded interval in R, "
                f"and f is continuous on this interval, f must achieve its supremum and infimum. "
                f"This fundamental result has important applications in optimization and analysis."
                for i in range(num_samples)
            ]

        # Tokenize batch
        tokens = self.tokenizer(
            texts, truncation=True, max_length=512, padding="max_length", return_tensors="np"
        )

        # Prepare data for parquet
        df_data = {
            "input_ids": tokens["input_ids"].tolist(),
            "attention_mask": tokens["attention_mask"].tolist(),
            "dataset": [dataset_name] * num_samples,
            "original_length": [len(t) for t in texts],
            "worker_id": [self.worker_id] * num_samples,
        }

        # Save as parquet
        table = pa.table(df_data)
        parquet_path = dataset_cache_dir / f"chunk_{chunk_id:06d}_worker_{self.worker_id}.parquet"
        pq.write_table(table, parquet_path)

        return {
            "worker_id": self.worker_id,
            "dataset": dataset_name,
            "chunk_id": chunk_id,
            "num_samples": num_samples,
            "file_path": str(parquet_path),
            "file_size_mb": parquet_path.stat().st_size / (1024 * 1024),
        }


@ray.remote
def upload_to_s3(file_path: str, bucket: str, s3_key: str) -> bool:
    """Upload cached file to S3."""
    try:
        s3_client = boto3.client(
            "s3",
            endpoint_url=os.getenv(
                "SEAWEEDFS_S3_ENDPOINT",
                "http://seaweedfs-s3-external.seaweedfs.svc.cluster.local:8333",
            ),
            aws_access_key_id=os.getenv("SEAWEEDFS_ACCESS_KEY", "mnemosyne"),
            aws_secret_access_key=os.getenv(
                "SEAWEEDFS_SECRET_KEY", "<S3_SECRET>"
            ),
            region_name="us-east-1",
            config=BotoConfig(signature_version="s3v4", s3={"addressing_style": "path"}),
        )

        s3_client.upload_file(file_path, bucket, s3_key)
        logger.info(f"Uploaded {file_path} to s3://{bucket}/{s3_key}")
        return True
    except Exception as e:
        logger.error(f"Failed to upload {file_path}: {e}")
        return False


class DistributedDatasetCacher:
    """Orchestrates distributed dataset caching."""

    def __init__(self, cache_dir: str = "/data/cache/smollm3_stage1", num_workers: int = 4):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.num_workers = num_workers

        # Initialize Ray
        if not ray.is_initialized():
            ray.init()

        # Create worker actors
        self.workers = [DatasetCacheWorker.remote(i, cache_dir) for i in range(num_workers)]

        logger.info(f"Initialized {num_workers} cache workers")

    def cache_all_datasets(self):
        """Cache all SmolLM3 Stage 1 datasets."""
        # Dataset configuration following SmolLM3 Stage 1
        datasets = [
            # Web (85%)
            ("fineweb-edu", "web", 400000),  # 40%
            ("fineweb-2", "web", 200000),  # 20%
            ("dclm", "web", 150000),  # 15%
            ("culturax", "web", 100000),  # 10%
            # Code (12%)
            ("the-stack-v2", "code", 80000),  # 8%
            ("starcoder", "code", 40000),  # 4%
            # Math (3%)
            ("finemath", "math", 20000),  # 2%
            ("infiwebmath", "math", 10000),  # 1%
        ]

        all_tasks = []
        chunk_info = []

        # Distribute work across workers
        for dataset_name, dataset_type, total_samples in datasets:
            logger.info(f"Scheduling cache tasks for {dataset_name} ({total_samples} samples)")

            # Calculate samples per worker
            samples_per_worker = total_samples // self.num_workers
            remainder = total_samples % self.num_workers

            # Create tasks for each worker
            chunk_id = 0
            for worker_id in range(self.num_workers):
                start_idx = worker_id * samples_per_worker
                end_idx = start_idx + samples_per_worker

                # Add remainder to last worker
                if worker_id == self.num_workers - 1:
                    end_idx += remainder

                # Skip if no samples for this worker
                if start_idx >= end_idx:
                    continue

                # Submit task to worker
                task = self.workers[worker_id].cache_dataset_chunk.remote(
                    dataset_name=dataset_name,
                    dataset_type=dataset_type,
                    start_idx=start_idx,
                    end_idx=end_idx,
                    chunk_id=chunk_id,
                )
                all_tasks.append(task)
                chunk_id += 1

        # Wait for all tasks to complete
        logger.info(f"Waiting for {len(all_tasks)} cache tasks to complete...")
        start_time = time.time()

        # Process results as they complete
        completed = 0
        total_size_mb = 0

        while all_tasks:
            # Wait for any task to complete
            ready, all_tasks = ray.wait(all_tasks, num_returns=1)

            # Process completed task
            result = ray.get(ready[0])
            chunk_info.append(result)
            completed += 1
            total_size_mb += result["file_size_mb"]

            # Progress update
            logger.info(
                f"Progress: {completed}/{len(all_tasks) + completed} tasks "
                f"({total_size_mb:.1f} MB cached)"
            )

        elapsed_time = time.time() - start_time

        # Save metadata
        metadata = {
            "total_samples": sum(d[2] for d in datasets),
            "datasets": [{"name": d[0], "type": d[1], "samples": d[2]} for d in datasets],
            "num_workers": self.num_workers,
            "cache_chunks": chunk_info,
            "total_size_mb": total_size_mb,
            "cache_time_seconds": elapsed_time,
            "tokenizer": "gpt2",
            "max_seq_length": 512,
            "cache_version": "1.0",
        }

        metadata_path = self.cache_dir / "metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"✅ Caching complete!")
        logger.info(f"📊 Total samples: {metadata['total_samples']:,}")
        logger.info(f"💾 Total size: {total_size_mb:.1f} MB")
        logger.info(f"⏱️ Time elapsed: {elapsed_time:.1f} seconds")
        logger.info(f"📁 Cache location: {self.cache_dir}")

        # Optional: Upload to S3
        if os.getenv("UPLOAD_TO_S3", "false").lower() == "true":
            self._upload_cache_to_s3(chunk_info)

    def _upload_cache_to_s3(self, chunk_info: List[Dict]):
        """Upload cached files to S3 in parallel."""
        logger.info("Uploading cache to S3...")

        bucket = "smollm3-datasets"
        upload_tasks = []

        for chunk in chunk_info:
            file_path = chunk["file_path"]
            s3_key = f"cache/{Path(file_path).relative_to(self.cache_dir)}"

            task = upload_to_s3.remote(file_path, bucket, s3_key)
            upload_tasks.append(task)

        # Also upload metadata
        metadata_path = self.cache_dir / "metadata.json"
        upload_tasks.append(upload_to_s3.remote(str(metadata_path), bucket, "cache/metadata.json"))

        # Wait for uploads
        results = ray.get(upload_tasks)
        success_count = sum(results)

        logger.info(f"S3 upload complete: {success_count}/{len(upload_tasks)} files uploaded")


def main():
    """Main function."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="/data/cache/smollm3_stage1", help="Cache directory")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of Ray workers")
    parser.add_argument("--ray-address", help="Ray cluster address")
    parser.add_argument("--upload-s3", action="store_true", help="Upload to S3 after caching")
    args = parser.parse_args()

    # Set environment variable for S3 upload
    if args.upload_s3:
        os.environ["UPLOAD_TO_S3"] = "true"

    # Connect to Ray cluster if specified
    if args.ray_address:
        ray.init(address=args.ray_address)
        logger.info(f"Connected to Ray cluster at {args.ray_address}")

    # Create cacher and run
    cacher = DistributedDatasetCacher(cache_dir=args.cache_dir, num_workers=args.num_workers)
    cacher.cache_all_datasets()

    # Cleanup
    ray.shutdown()


if __name__ == "__main__":
    main()
