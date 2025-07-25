#!/usr/bin/env python3
"""
True ByteDance PMA Implementation - Synchronous Parallel Model Averaging

Key differences from scatter-gather:
1. All workers synchronize at merge points
2. Average ALL worker models at each merge step
3. Workers continue from the averaged model
"""

import logging
import pickle
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import mlflow
import redis
import torch
import torch.distributed as dist
import torch.nn as nn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PMAConfig:
    """ByteDance PMA configuration"""

    merge_schedule: Dict[int, float] = None  # step -> merge weight
    checkpoint_interval: int = 1000
    ema_decay: float = 0.9999
    constant_lr_periods: List[tuple] = None  # [(start, end, lr)]
    sync_timeout: int = 300  # 5 minutes for worker sync

    def __post_init__(self):
        if self.merge_schedule is None:
            # Default merge schedule: every 1000 steps
            self.merge_schedule = {
                1000: 1.0,
                2000: 1.0,
                3000: 1.0,
                4000: 1.0,
                5000: 1.0,
            }


class ByteDancePMACoordinator:
    """Coordinates true parallel model averaging across all workers"""

    def __init__(self, config: PMAConfig, num_workers: int, redis_host: str = "redis-service"):
        self.config = config
        self.num_workers = num_workers
        self.redis_client = redis.Redis(host=redis_host, port=6379, decode_responses=False)
        self.current_step = 0

    def is_merge_step(self, step: int) -> bool:
        """Check if current step requires model averaging"""
        return step in self.config.merge_schedule

    def wait_for_all_workers(self, step: int) -> bool:
        """Wait for all workers to reach the merge point"""
        logger.info(f"Waiting for all {self.num_workers} workers at step {step}")

        # Register this worker as ready
        worker_id = self.get_worker_id()
        self.redis_client.sadd(f"merge_ready:{step}", worker_id)

        # Wait for all workers
        start_time = time.time()
        while True:
            ready_workers = self.redis_client.scard(f"merge_ready:{step}")

            if ready_workers >= self.num_workers:
                logger.info(f"All {ready_workers} workers ready for merge")
                return True

            if time.time() - start_time > self.config.sync_timeout:
                logger.error(f"Timeout waiting for workers: {ready_workers}/{self.num_workers}")
                return False

            time.sleep(1)

    def perform_global_average(self, model: nn.Module, step: int) -> bool:
        """Perform synchronized model averaging across all workers"""
        worker_id = self.get_worker_id()

        # Save current model state
        model_key = f"model_state:{step}:{worker_id}"
        state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
        self.redis_client.set(model_key, pickle.dumps(state_dict))

        # Wait for all workers to save their models
        if not self.wait_for_all_workers(step):
            return False

        # Perform averaging (only one worker does this)
        if self.try_acquire_merge_lock(step):
            logger.info(f"Worker {worker_id} performing global average")

            # Collect all model states
            all_states = []
            for i in range(self.num_workers):
                worker_model_key = f"model_state:{step}:worker-{i}"
                model_data = self.redis_client.get(worker_model_key)
                if model_data:
                    all_states.append(pickle.loads(model_data))

            if len(all_states) != self.num_workers:
                logger.error(f"Missing model states: {len(all_states)}/{self.num_workers}")
                return False

            # Average all model parameters
            averaged_state = {}
            for key in all_states[0].keys():
                # Stack all parameter tensors and average
                param_stack = torch.stack([state[key] for state in all_states])
                averaged_state[key] = param_stack.mean(dim=0)

            # Save averaged model
            averaged_key = f"averaged_model:{step}"
            self.redis_client.set(averaged_key, pickle.dumps(averaged_state))

            # Signal averaging complete
            self.redis_client.set(f"merge_complete:{step}", "1")

            # Log to MLflow
            mlflow.log_metrics(
                {
                    "pma_merge_step": step,
                    "pma_workers_merged": self.num_workers,
                    "pma_merge_weight": self.config.merge_schedule.get(step, 1.0),
                },
                step=step,
            )

        else:
            # Wait for averaging to complete
            logger.info(f"Worker {worker_id} waiting for average")
            start_time = time.time()
            while not self.redis_client.exists(f"merge_complete:{step}"):
                if time.time() - start_time > 60:
                    logger.error("Timeout waiting for averaging")
                    return False
                time.sleep(0.5)

        # Load averaged model
        averaged_key = f"averaged_model:{step}"
        averaged_data = self.redis_client.get(averaged_key)
        if averaged_data:
            averaged_state = pickle.loads(averaged_data)

            # Apply merge weight if specified
            merge_weight = self.config.merge_schedule.get(step, 1.0)
            if merge_weight < 1.0:
                # Weighted average with current model
                current_state = model.state_dict()
                for key in averaged_state.keys():
                    averaged_state[key] = (
                        merge_weight * averaged_state[key].to(model.device)
                        + (1 - merge_weight) * current_state[key]
                    )

            # Load averaged weights
            model.load_state_dict(averaged_state)
            logger.info(f"Loaded averaged model at step {step}")

            # Cleanup
            self.cleanup_merge_data(step)
            return True

        return False

    def try_acquire_merge_lock(self, step: int) -> bool:
        """Try to acquire lock for performing the merge"""
        lock_key = f"merge_lock:{step}"
        return self.redis_client.set(lock_key, "1", nx=True, ex=60)

    def cleanup_merge_data(self, step: int):
        """Clean up merge-related data"""
        # Only one worker should clean up
        cleanup_lock = f"cleanup_lock:{step}"
        if self.redis_client.set(cleanup_lock, "1", nx=True, ex=30):
            time.sleep(5)  # Give other workers time to load

            # Clean up keys
            self.redis_client.delete(f"merge_ready:{step}")
            self.redis_client.delete(f"merge_complete:{step}")
            self.redis_client.delete(f"averaged_model:{step}")

            # Clean up individual model states
            for i in range(self.num_workers):
                self.redis_client.delete(f"model_state:{step}:worker-{i}")

    def get_worker_id(self) -> str:
        """Get current worker ID"""
        import os

        return os.environ.get("WORKER_ID", "worker-0")


class ByteDancePMAWorker:
    """Worker with true ByteDance PMA support"""

    def __init__(self, worker_id: str, device: str, pma_config: PMAConfig, num_workers: int):
        self.worker_id = worker_id
        self.device = torch.device(device)
        self.pma_config = pma_config
        self.coordinator = ByteDancePMACoordinator(pma_config, num_workers)

        # Set worker ID in environment for coordinator
        import os

        os.environ["WORKER_ID"] = worker_id

        self.model = None
        self.optimizer = None
        self.ema_model = None
        self.global_step = 0

    def initialize_model(self):
        """Initialize model and optimizer"""
        # Your model initialization here
        self.model = self.create_model().to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4)

        # EMA model
        self.ema_model = self.create_model().to(self.device)
        self.ema_model.load_state_dict(self.model.state_dict())

    def create_model(self):
        """Create your model (placeholder)"""
        # Replace with actual model
        return nn.Sequential(nn.Linear(768, 2048), nn.ReLU(), nn.Linear(2048, 768))

    def update_ema(self):
        """Update EMA model"""
        alpha = self.pma_config.ema_decay
        for ema_param, param in zip(self.ema_model.parameters(), self.model.parameters()):
            ema_param.data.mul_(alpha).add_(param.data, alpha=1 - alpha)

    def get_learning_rate(self, step: int, base_lr: float) -> float:
        """Get learning rate with constant LR periods"""
        if self.pma_config.constant_lr_periods:
            for start, end, lr in self.pma_config.constant_lr_periods:
                if start <= step <= end:
                    return lr
        return base_lr

    def train_step(self, batch_data):
        """Single training step"""
        self.model.train()

        # Your training logic here
        loss = torch.rand(1).to(self.device)  # Placeholder

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Update EMA
        self.update_ema()

        return loss.item()

    def train(self, total_steps: int):
        """Main training loop with PMA synchronization"""
        logger.info(f"Worker {self.worker_id} starting training")

        self.initialize_model()

        mlflow.set_tracking_uri("http://<gpu-host>:30500")
        mlflow.set_experiment("bytedance-true-pma")

        for step in range(1, total_steps + 1):
            self.global_step = step

            # Regular training step
            loss = self.train_step(None)  # Pass actual batch data

            # Log metrics
            if step % 100 == 0:
                mlflow.log_metrics(
                    {"loss": loss, "step": step, "worker": hash(self.worker_id) % 1000}, step=step
                )
                logger.info(f"Step {step}: loss={loss:.4f}")

            # Check for PMA merge
            if self.coordinator.is_merge_step(step):
                logger.info(f"Step {step}: Initiating PMA merge")

                # Synchronize and average models across all workers
                success = self.coordinator.perform_global_average(self.model, step)

                if success:
                    logger.info(f"PMA merge completed at step {step}")
                    # Also update EMA model with averaged weights
                    self.ema_model.load_state_dict(self.model.state_dict())
                else:
                    logger.error(f"PMA merge failed at step {step}")

        logger.info(f"Worker {self.worker_id} completed training")


def main():
    """Example usage"""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--total-steps", type=int, default=5000)
    args = parser.parse_args()

    # Configure PMA
    pma_config = PMAConfig(
        merge_schedule={
            1000: 1.0,  # Full average
            2000: 0.8,  # 80% new, 20% old
            3000: 1.0,
            4000: 1.0,
            5000: 1.0,
        },
        constant_lr_periods=[
            (0, 1000, 1e-4),
            (1000, 2000, 5e-5),  # Reduce after first merge
            (2000, 5000, 1e-4),
        ],
    )

    # Create worker
    worker = ByteDancePMAWorker(
        worker_id=args.worker_id,
        device=args.device,
        pma_config=pma_config,
        num_workers=args.num_workers,
    )

    # Train
    worker.train(args.total_steps)


if __name__ == "__main__":
    main()
