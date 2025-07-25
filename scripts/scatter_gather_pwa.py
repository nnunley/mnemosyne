#!/usr/bin/env python3
"""
Scatter-Gather Training with Periodic Weight Averaging (PWA)

Architecture:
1. CPU workers handle pre-training stages (can run anywhere)
2. GPU workers pull work dynamically when available
3. Periodic Weight Averaging merges progress
4. Checkpoint-based continuation for fault tolerance
"""

import asyncio
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import aioredis
import mlflow
import numpy as np
import torch
import torch.nn as nn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class WorkUnit:
    """Represents a unit of work for training"""

    id: str
    batch_start: int
    batch_end: int
    data_shard: str
    checkpoint_id: Optional[str] = None
    assigned_to: Optional[str] = None
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    metrics: Optional[Dict] = None


class WorkQueue:
    """Redis-backed work queue for distributed coordination"""

    def __init__(self, redis_url: str = "redis://localhost:6379"):
        self.redis_url = redis_url
        self.redis = None

    async def connect(self):
        self.redis = await aioredis.from_url(self.redis_url)

    async def push_work(self, work_unit: WorkUnit):
        """Add work to the queue"""
        await self.redis.lpush("work_queue", json.dumps(work_unit.__dict__))

    async def pull_work(self, worker_id: str) -> Optional[WorkUnit]:
        """Pull work from queue and assign to worker"""
        work_data = await self.redis.rpop("work_queue")
        if work_data:
            work = WorkUnit(**json.loads(work_data))
            work.assigned_to = worker_id
            work.started_at = time.time()
            await self.redis.hset(f"active_work:{work.id}", mapping=work.__dict__)
            return work
        return None

    async def complete_work(self, work_id: str, metrics: Dict):
        """Mark work as complete with metrics"""
        work_data = await self.redis.hgetall(f"active_work:{work_id}")
        if work_data:
            work = WorkUnit(**work_data)
            work.completed_at = time.time()
            work.metrics = metrics
            await self.redis.hset(f"completed_work:{work_id}", mapping=work.__dict__)
            await self.redis.delete(f"active_work:{work_id}")


class CheckpointManager:
    """Manages model checkpoints and PWA merging"""

    def __init__(self, checkpoint_dir: str = "/shared/checkpoints"):
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

    def save_checkpoint(
        self, model: nn.Module, optimizer, epoch: int, metrics: Dict, checkpoint_id: str
    ):
        """Save model checkpoint"""
        checkpoint_path = os.path.join(self.checkpoint_dir, f"{checkpoint_id}.pt")
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "metrics": metrics,
                "timestamp": datetime.now().isoformat(),
            },
            checkpoint_path,
        )
        logger.info(f"Saved checkpoint: {checkpoint_id}")
        return checkpoint_path

    def load_checkpoint(self, checkpoint_id: str) -> Dict:
        """Load checkpoint data"""
        checkpoint_path = os.path.join(self.checkpoint_dir, f"{checkpoint_id}.pt")
        return torch.load(checkpoint_path)

    def periodic_weight_average(self, checkpoint_ids: List[str], output_id: str) -> str:
        """Perform PWA on multiple checkpoints"""
        logger.info(f"Performing PWA on {len(checkpoint_ids)} checkpoints")

        # Load all checkpoints
        checkpoints = [self.load_checkpoint(cid) for cid in checkpoint_ids]

        # Average the weights
        averaged_state = {}
        state_dicts = [cp["model_state_dict"] for cp in checkpoints]

        for key in state_dicts[0].keys():
            # Average parameters across all checkpoints
            tensors = [sd[key] for sd in state_dicts]
            averaged_state[key] = torch.stack(tensors).mean(dim=0)

        # Create new checkpoint with averaged weights
        avg_metrics = {
            "pwa_checkpoints": checkpoint_ids,
            "pwa_count": len(checkpoint_ids),
            "timestamp": datetime.now().isoformat(),
        }

        # Use the optimizer state from the first checkpoint
        optimizer_state = checkpoints[0]["optimizer_state_dict"]
        epoch = max(cp["epoch"] for cp in checkpoints)

        output_path = os.path.join(self.checkpoint_dir, f"{output_id}.pt")
        torch.save(
            {
                "model_state_dict": averaged_state,
                "optimizer_state_dict": optimizer_state,
                "epoch": epoch,
                "metrics": avg_metrics,
                "is_pwa": True,
            },
            output_path,
        )

        logger.info(f"PWA complete: {output_id}")
        return output_path


class ScatterGatherCoordinator:
    """Coordinates the scatter-gather training process"""

    def __init__(
        self,
        model_class,
        work_queue: WorkQueue,
        checkpoint_manager: CheckpointManager,
        pwa_interval: int = 100,
    ):  # PWA every N batches
        self.model_class = model_class
        self.work_queue = work_queue
        self.checkpoint_manager = checkpoint_manager
        self.pwa_interval = pwa_interval
        self.completed_batches = 0
        self.pending_checkpoints = []

    async def create_work_units(self, total_batches: int, batch_size: int = 10) -> List[WorkUnit]:
        """Create work units for distribution"""
        work_units = []
        for i in range(0, total_batches, batch_size):
            work_id = hashlib.md5(f"work_{i}_{i+batch_size}".encode()).hexdigest()[:8]
            work = WorkUnit(
                id=work_id,
                batch_start=i,
                batch_end=min(i + batch_size, total_batches),
                data_shard=f"shard_{i // 100}",  # Group into data shards
            )
            work_units.append(work)
            await self.work_queue.push_work(work)

        logger.info(f"Created {len(work_units)} work units")
        return work_units

    async def monitor_and_merge(self):
        """Monitor completed work and trigger PWA when appropriate"""
        while True:
            # Check for completed work
            completed_keys = await self.work_queue.redis.keys("completed_work:*")

            for key in completed_keys:
                work_data = await self.work_queue.redis.hgetall(key)
                work = WorkUnit(**json.loads(work_data))

                if work.id not in self.pending_checkpoints:
                    self.pending_checkpoints.append(work.id)
                    self.completed_batches += work.batch_end - work.batch_start

                    # Log metrics to MLflow
                    if work.metrics:
                        mlflow.log_metrics(work.metrics, step=self.completed_batches)

            # Check if we should perform PWA
            if len(self.pending_checkpoints) >= self.pwa_interval:
                await self.perform_pwa()

            await asyncio.sleep(10)  # Check every 10 seconds

    async def perform_pwa(self):
        """Perform periodic weight averaging"""
        logger.info(f"Triggering PWA with {len(self.pending_checkpoints)} checkpoints")

        # Generate PWA checkpoint ID
        pwa_id = f"pwa_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # Perform weight averaging
        output_path = self.checkpoint_manager.periodic_weight_average(
            self.pending_checkpoints, pwa_id
        )

        # Clear pending checkpoints
        self.pending_checkpoints = []

        # Create new work units based on PWA checkpoint
        # This allows workers to continue from the merged checkpoint
        logger.info(f"PWA complete, new checkpoint: {pwa_id}")


class GPUWorker:
    """GPU worker that pulls and processes work units"""

    def __init__(
        self,
        worker_id: str,
        model_class,
        work_queue: WorkQueue,
        checkpoint_manager: CheckpointManager,
        device: str = "cuda:0",
    ):
        self.worker_id = worker_id
        self.model_class = model_class
        self.work_queue = work_queue
        self.checkpoint_manager = checkpoint_manager
        self.device = torch.device(device)
        self.model = None
        self.optimizer = None

    async def initialize(self, checkpoint_id: Optional[str] = None):
        """Initialize model and optimizer"""
        self.model = self.model_class().to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4)

        if checkpoint_id:
            checkpoint = self.checkpoint_manager.load_checkpoint(checkpoint_id)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            logger.info(f"Worker {self.worker_id} loaded checkpoint: {checkpoint_id}")

    async def run(self):
        """Main worker loop"""
        logger.info(f"GPU Worker {self.worker_id} starting on {self.device}")

        while True:
            # Pull work from queue
            work = await self.work_queue.pull_work(self.worker_id)

            if work:
                logger.info(f"Worker {self.worker_id} processing: {work.id}")

                # Load checkpoint if specified
                if work.checkpoint_id:
                    await self.initialize(work.checkpoint_id)

                # Process the work unit
                metrics = await self.process_work_unit(work)

                # Save checkpoint
                checkpoint_id = f"{self.worker_id}_{work.id}_{int(time.time())}"
                self.checkpoint_manager.save_checkpoint(
                    self.model, self.optimizer, work.batch_end, metrics, checkpoint_id
                )

                # Mark work as complete
                await self.work_queue.complete_work(work.id, metrics)

            else:
                # No work available, wait
                await asyncio.sleep(5)

    async def process_work_unit(self, work: WorkUnit) -> Dict:
        """Process a single work unit"""
        total_loss = 0
        batch_count = work.batch_end - work.batch_start

        for batch_idx in range(work.batch_start, work.batch_end):
            # Simulate training (replace with actual training logic)
            loss = torch.rand(1).item() * 2.0  # Random loss for demo
            total_loss += loss

            # Simulate GPU computation
            await asyncio.sleep(0.1)

        avg_loss = total_loss / batch_count
        metrics = {
            "loss": avg_loss,
            "perplexity": np.exp(avg_loss),
            "worker_id": self.worker_id,
            "batches_processed": batch_count,
        }

        return metrics


class CPUPreTrainer:
    """CPU worker for pre-training stages"""

    def __init__(self, worker_id: str, work_queue: WorkQueue):
        self.worker_id = worker_id
        self.work_queue = work_queue

    async def run(self):
        """Process CPU-based pre-training tasks"""
        logger.info(f"CPU Pre-trainer {self.worker_id} starting")

        while True:
            # Simulate CPU pre-training work
            # This could include data preprocessing, tokenization, etc.
            await asyncio.sleep(10)

            # Create synthetic training data (replace with actual logic)
            work_id = f"cpu_{self.worker_id}_{int(time.time())}"
            logger.info(f"CPU worker {self.worker_id} prepared data: {work_id}")


async def main():
    """Main orchestration function"""
    # Setup MLflow
    mlflow.set_tracking_uri("http://<gpu-host>:30500")
    mlflow.set_experiment("scatter-gather-pwa")

    # Initialize components
    work_queue = WorkQueue("redis://localhost:6379")
    await work_queue.connect()

    checkpoint_manager = CheckpointManager("/shared/checkpoints")

    # Mock model class (replace with actual model)
    class MockModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(100, 10)

    # Create coordinator
    coordinator = ScatterGatherCoordinator(
        MockModel, work_queue, checkpoint_manager, pwa_interval=5
    )

    # Create work units
    await coordinator.create_work_units(total_batches=100, batch_size=10)

    # Start monitoring task
    monitor_task = asyncio.create_task(coordinator.monitor_and_merge())

    # Start GPU workers
    gpu_workers = []
    for i in range(2):  # 2 GPU workers
        worker = GPUWorker(f"gpu_{i}", MockModel, work_queue, checkpoint_manager, f"cuda:{i}")
        await worker.initialize()
        gpu_workers.append(asyncio.create_task(worker.run()))

    # Start CPU pre-trainers
    cpu_workers = []
    for i in range(4):  # 4 CPU workers
        worker = CPUPreTrainer(f"cpu_{i}", work_queue)
        cpu_workers.append(asyncio.create_task(worker.run()))

    # Run all tasks
    await asyncio.gather(monitor_task, *gpu_workers, *cpu_workers)


if __name__ == "__main__":
    asyncio.run(main())
