#!/usr/bin/env python3
"""
Advanced PWA Coordinator with Performance-Weighted Averaging and Data Sharding

Key improvements:
1. Performance-weighted averaging based on loss/perplexity
2. Data sharding with deterministic assignment
3. Adaptive weight calculation based on worker performance
"""

import hashlib
import json
import logging
import os
import pickle
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import mlflow
import numpy as np
import redis
import torch
import torch.nn as nn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class WorkUnit:
    id: str
    batch_start: int
    batch_end: int
    stage: str
    data_shard_id: int  # Deterministic shard assignment
    checkpoint_id: Optional[str] = None
    assigned_to: Optional[str] = None
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    metrics: Optional[Dict] = None


@dataclass
class CheckpointMetadata:
    checkpoint_id: str
    worker_id: str
    loss: float
    perplexity: float
    memory_score: float
    training_time: float
    batches_processed: int
    created_at: float


class DataShardManager:
    """Manages data sharding across workers"""

    def __init__(self, total_shards: int = 16, shard_size: int = 10000):
        self.total_shards = total_shards
        self.shard_size = shard_size
        self.shard_assignments = {}  # worker_id -> list of shard_ids

    def assign_shards_to_workers(self, worker_ids: List[str]):
        """Distribute shards evenly across workers"""
        shards_per_worker = self.total_shards // len(worker_ids)
        remainder = self.total_shards % len(worker_ids)

        shard_idx = 0
        for i, worker_id in enumerate(worker_ids):
            num_shards = shards_per_worker + (1 if i < remainder else 0)
            self.shard_assignments[worker_id] = list(range(shard_idx, shard_idx + num_shards))
            shard_idx += num_shards

        logger.info(f"Shard assignments: {self.shard_assignments}")

    def get_shard_for_batch(self, batch_idx: int) -> int:
        """Deterministically assign batch to shard"""
        return batch_idx % self.total_shards

    def get_data_indices(self, shard_id: int, epoch: int) -> List[int]:
        """Get data indices for a specific shard and epoch"""
        # Deterministic shuffling based on shard_id and epoch
        rng = np.random.RandomState(seed=shard_id * 1000 + epoch)
        start_idx = shard_id * self.shard_size
        end_idx = start_idx + self.shard_size
        indices = np.arange(start_idx, end_idx)
        rng.shuffle(indices)
        return indices.tolist()


class PerformanceWeightedAverager:
    """Implements sophisticated PWA algorithms"""

    @staticmethod
    def calculate_weights(
        checkpoints: List[CheckpointMetadata], method: str = "loss_inverse"
    ) -> Dict[str, float]:
        """
        Calculate weights for each checkpoint based on performance metrics

        Methods:
        - loss_inverse: Weight inversely proportional to loss
        - perplexity_inverse: Weight inversely proportional to perplexity
        - combined: Combination of multiple metrics
        - exponential_loss: Exponential weighting based on loss
        - adaptive: Adaptive weighting based on relative improvement
        """

        if method == "loss_inverse":
            # Lower loss = higher weight
            losses = np.array([cp.loss for cp in checkpoints])
            weights = 1.0 / (losses + 1e-6)  # Add epsilon to avoid division by zero
            weights = weights / weights.sum()  # Normalize

        elif method == "perplexity_inverse":
            # Lower perplexity = higher weight
            perplexities = np.array([cp.perplexity for cp in checkpoints])
            weights = 1.0 / (perplexities + 1e-6)
            weights = weights / weights.sum()

        elif method == "exponential_loss":
            # Exponential weighting: exp(-loss)
            losses = np.array([cp.loss for cp in checkpoints])
            weights = np.exp(-losses)
            weights = weights / weights.sum()

        elif method == "combined":
            # Combine multiple metrics
            losses = np.array([cp.loss for cp in checkpoints])
            perplexities = np.array([cp.perplexity for cp in checkpoints])
            memory_scores = np.array([cp.memory_score for cp in checkpoints])

            # Normalize each metric
            loss_weights = 1.0 / (losses + 1e-6)
            perp_weights = 1.0 / (perplexities + 1e-6)
            mem_weights = memory_scores  # Higher is better for memory

            # Combine with equal importance
            weights = (loss_weights + perp_weights + mem_weights) / 3
            weights = weights / weights.sum()

        elif method == "adaptive":
            # Adaptive weighting based on relative improvement
            losses = np.array([cp.loss for cp in checkpoints])

            # Calculate improvement rate (lower is better)
            baseline_loss = losses.mean()
            improvements = baseline_loss - losses

            # Positive improvements get higher weights
            weights = np.maximum(improvements, 0)

            # Add base weight to ensure all checkpoints contribute
            weights = weights + 0.1
            weights = weights / weights.sum()

        else:
            # Default: equal weights
            weights = np.ones(len(checkpoints)) / len(checkpoints)

        # Return as dictionary
        return {cp.checkpoint_id: float(w) for cp, w in zip(checkpoints, weights)}

    @staticmethod
    def weighted_average_state_dicts(state_dicts: List[Dict], weights: List[float]) -> Dict:
        """Perform weighted averaging of model state dictionaries"""
        averaged_state = {}

        for key in state_dicts[0].keys():
            if key.endswith(".num_batches_tracked"):
                # Skip batch norm tracking stats
                averaged_state[key] = state_dicts[0][key]
            else:
                # Weighted average of parameters
                tensors = [sd[key] * w for sd, w in zip(state_dicts, weights)]
                averaged_state[key] = sum(tensors)

        return averaged_state


class AdvancedPWACoordinator:
    """Enhanced coordinator with performance-weighted averaging"""

    def __init__(
        self,
        redis_host: str = "redis-service",
        pwa_interval: int = 10,
        pwa_method: str = "combined",
    ):
        self.redis_client = redis.Redis(host=redis_host, port=6379, decode_responses=False)
        self.pwa_interval = pwa_interval
        self.pwa_method = pwa_method
        self.completed_count = 0
        self.shard_manager = DataShardManager()
        self.averager = PerformanceWeightedAverager()

    def create_work_units(
        self, total_batches: int, batch_size: int = 5, stage: str = "pre-training", epoch: int = 0
    ) -> List[WorkUnit]:
        """Create work units with deterministic shard assignment"""
        work_units = []

        for i in range(0, total_batches, batch_size):
            # Determine shard for this batch range
            shard_id = self.shard_manager.get_shard_for_batch(i)

            work_id = f"{stage}_e{epoch}_b{i}_{i+batch_size}_s{shard_id}"
            work = WorkUnit(
                id=work_id,
                batch_start=i,
                batch_end=min(i + batch_size, total_batches),
                stage=stage,
                data_shard_id=shard_id,
            )

            # Push to Redis queue
            self.redis_client.lpush("work_queue", pickle.dumps(work))
            work_units.append(work)

        logger.info(f"Created {len(work_units)} work units for {stage} epoch {epoch}")
        return work_units

    def register_checkpoint(self, work: WorkUnit, checkpoint_path: str):
        """Register checkpoint with metadata for PWA"""
        metadata = CheckpointMetadata(
            checkpoint_id=work.id,
            worker_id=work.assigned_to,
            loss=work.metrics.get("loss", float("inf")),
            perplexity=work.metrics.get("perplexity", float("inf")),
            memory_score=work.metrics.get("memory_score", 0.0),
            training_time=work.completed_at - work.started_at,
            batches_processed=work.batch_end - work.batch_start,
            created_at=time.time(),
        )

        # Store metadata
        self.redis_client.hset("checkpoint_metadata", work.id, pickle.dumps(asdict(metadata)))

    def perform_advanced_pwa(self, checkpoint_ids: List[str]) -> str:
        """Perform performance-weighted averaging"""
        logger.info(f"Performing advanced PWA on {len(checkpoint_ids)} checkpoints")

        # Load checkpoint metadata
        metadata_list = []
        for cp_id in checkpoint_ids:
            meta_data = self.redis_client.hget("checkpoint_metadata", cp_id)
            if meta_data:
                metadata_list.append(CheckpointMetadata(**pickle.loads(meta_data)))

        if not metadata_list:
            logger.warning("No metadata found for checkpoints")
            return None

        # Calculate weights based on performance
        weights_dict = self.averager.calculate_weights(metadata_list, self.pwa_method)

        # Log weight distribution
        logger.info(f"PWA weights ({self.pwa_method}):")
        for cp_id, weight in weights_dict.items():
            logger.info(f"  {cp_id}: {weight:.4f}")

        mlflow.log_metrics({f"pwa_weight_{i}": w for i, w in enumerate(weights_dict.values())})

        # Load actual checkpoints
        state_dicts = []
        weights = []
        for metadata in metadata_list:
            checkpoint_data = self.redis_client.get(f"checkpoint:{metadata.checkpoint_id}")
            if checkpoint_data:
                state_dict = pickle.loads(checkpoint_data)
                state_dicts.append(state_dict)
                weights.append(weights_dict[metadata.checkpoint_id])

        if not state_dicts:
            logger.error("No checkpoints found")
            return None

        # Perform weighted averaging
        averaged_state = self.averager.weighted_average_state_dicts(state_dicts, weights)

        # Save averaged checkpoint
        pwa_id = f"pwa_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{self.pwa_method}"
        self.redis_client.set(f"checkpoint:{pwa_id}", pickle.dumps(averaged_state))

        # Log PWA metrics
        avg_loss = sum(m.loss * weights_dict[m.checkpoint_id] for m in metadata_list)
        avg_perplexity = sum(m.perplexity * weights_dict[m.checkpoint_id] for m in metadata_list)

        mlflow.log_metrics(
            {
                "pwa_avg_loss": avg_loss,
                "pwa_avg_perplexity": avg_perplexity,
                "pwa_checkpoints_merged": len(checkpoint_ids),
                "pwa_method": hash(self.pwa_method) % 1000,  # Numeric representation
            }
        )

        # Clean up old checkpoints
        for cp_id in checkpoint_ids:
            self.redis_client.delete(f"checkpoint:{cp_id}")
            self.redis_client.hdel("checkpoint_metadata", cp_id)

        logger.info(f"PWA complete: {pwa_id}")
        return pwa_id

    def monitor_and_merge(self):
        """Enhanced monitoring with advanced PWA"""
        mlflow.set_tracking_uri("http://<gpu-host>:30500")
        mlflow.set_experiment("scatter-gather-advanced-pwa")

        # Log configuration
        mlflow.log_params(
            {
                "pwa_method": self.pwa_method,
                "pwa_interval": self.pwa_interval,
                "total_shards": self.shard_manager.total_shards,
                "shard_size": self.shard_manager.shard_size,
            }
        )

        epoch = 0
        while True:
            # Check completed work
            completed_keys = self.redis_client.keys("completed:*")
            pending_checkpoints = []

            for key in completed_keys:
                work_data = self.redis_client.get(key)
                if work_data:
                    work = pickle.loads(work_data)

                    # Register checkpoint with metadata
                    self.register_checkpoint(work, f"checkpoint:{work.id}")
                    pending_checkpoints.append(work.id)

                    # Log metrics with shard info
                    if work.metrics:
                        metrics = work.metrics.copy()
                        metrics["data_shard"] = work.data_shard_id
                        mlflow.log_metrics(metrics, step=self.completed_count)
                        self.completed_count += 1

                    # Clean up
                    self.redis_client.delete(key)

            # Perform PWA if enough checkpoints
            if len(pending_checkpoints) >= self.pwa_interval:
                pwa_checkpoint_id = self.perform_advanced_pwa(pending_checkpoints)

                if pwa_checkpoint_id:
                    # Create new work units from PWA checkpoint
                    epoch += 1
                    new_work_units = self.create_work_units(
                        total_batches=50, batch_size=5, stage="pwa_continuation", epoch=epoch
                    )

                    # Assign PWA checkpoint to new work units
                    for work in new_work_units:
                        work.checkpoint_id = pwa_checkpoint_id
                        self.redis_client.lpush("work_queue", pickle.dumps(work))

            time.sleep(5)


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pwa-method",
        default="combined",
        choices=["loss_inverse", "perplexity_inverse", "exponential_loss", "combined", "adaptive"],
        help="PWA weighting method",
    )
    parser.add_argument(
        "--pwa-interval", type=int, default=10, help="Number of checkpoints before PWA merge"
    )
    parser.add_argument("--redis-host", default="redis-service", help="Redis host address")
    args = parser.parse_args()

    coordinator = AdvancedPWACoordinator(
        redis_host=args.redis_host, pwa_interval=args.pwa_interval, pwa_method=args.pwa_method
    )

    # Initialize worker shard assignments
    # In production, this would be based on registered workers
    worker_ids = ["gpu-0", "gpu-1"]
    coordinator.shard_manager.assign_shards_to_workers(worker_ids)

    # Create initial work units
    coordinator.create_work_units(100, batch_size=5, stage="pre-training", epoch=0)
    coordinator.create_work_units(50, batch_size=3, stage="titans-memory", epoch=0)

    # Start monitoring
    coordinator.monitor_and_merge()


if __name__ == "__main__":
    main()
