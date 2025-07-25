#!/usr/bin/env python3
"""
Dynamic Shard Rebalancer - Redistributes data shards based on worker performance
"""

import logging
import pickle
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

import numpy as np
import redis

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class WorkerMetrics:
    worker_id: str
    gpu_type: str
    avg_processing_time: float
    avg_loss: float
    checkpoints_completed: int
    failure_rate: float
    current_shards: List[int]
    performance_score: float


class DynamicShardRebalancer:
    """Dynamically rebalances shards based on worker performance"""

    def __init__(
        self,
        redis_host: str = "redis-service",
        rebalance_interval: int = 300,  # 5 minutes
        performance_window: int = 3600,
    ):  # 1 hour
        self.redis_client = redis.Redis(host=redis_host, port=6379, decode_responses=False)
        self.rebalance_interval = rebalance_interval
        self.performance_window = performance_window
        self.last_rebalance = time.time()

    def get_worker_metrics(self) -> Dict[str, WorkerMetrics]:
        """Calculate performance metrics for each worker"""
        worker_metrics = {}

        # Get completed work in the performance window
        cutoff_time = time.time() - self.performance_window
        completed_keys = self.redis_client.keys("completed:*")

        # Aggregate metrics by worker
        worker_stats = {}

        for key in completed_keys:
            work_data = self.redis_client.get(key)
            if work_data:
                work = pickle.loads(work_data)

                # Skip old work
                if work.completed_at < cutoff_time:
                    continue

                worker_id = work.assigned_to
                if worker_id not in worker_stats:
                    worker_stats[worker_id] = {
                        "processing_times": [],
                        "losses": [],
                        "completed": 0,
                        "failed": 0,
                        "shards": set(),
                    }

                stats = worker_stats[worker_id]
                stats["processing_times"].append(work.completed_at - work.started_at)
                stats["losses"].append(work.metrics.get("loss", float("inf")))
                stats["completed"] += 1
                stats["shards"].add(work.data_shard_id)

        # Get failure stats
        failed_keys = self.redis_client.keys("failed:*")
        for key in failed_keys:
            work_data = self.redis_client.get(key)
            if work_data:
                work = pickle.loads(work_data)
                if work.assigned_to in worker_stats:
                    worker_stats[work.assigned_to]["failed"] += 1

        # Calculate metrics for each worker
        for worker_id, stats in worker_stats.items():
            if stats["completed"] == 0:
                continue

            # Detect GPU type
            gpu_type = self._detect_gpu_type(worker_id)

            # Calculate averages
            avg_time = np.mean(stats["processing_times"])
            avg_loss = np.mean(stats["losses"])
            failure_rate = stats["failed"] / (stats["completed"] + stats["failed"])

            # Calculate performance score (lower is better)
            # Normalize components to similar scales
            time_score = avg_time / 100  # Assume 100s is baseline
            loss_score = avg_loss / 3.0  # Assume 3.0 is baseline loss
            failure_penalty = failure_rate * 2  # Heavy penalty for failures

            performance_score = time_score + loss_score + failure_penalty

            worker_metrics[worker_id] = WorkerMetrics(
                worker_id=worker_id,
                gpu_type=gpu_type,
                avg_processing_time=avg_time,
                avg_loss=avg_loss,
                checkpoints_completed=stats["completed"],
                failure_rate=failure_rate,
                current_shards=list(stats["shards"]),
                performance_score=performance_score,
            )

        return worker_metrics

    def _detect_gpu_type(self, worker_id: str) -> str:
        """Detect GPU type from worker ID or metadata"""
        # Check Redis for GPU info
        gpu_info = self.redis_client.hget("worker_gpu_info", worker_id)
        if gpu_info:
            return gpu_info.decode()

        # Fallback to ID-based detection
        if "gpu-0" in worker_id or "4070" in worker_id:
            return "RTX 4070 Ti (12GB)"
        elif "gpu-1" in worker_id or "3090" in worker_id:
            return "RTX 3090 (24GB)"
        else:
            return "Unknown"

    def calculate_optimal_shard_distribution(
        self, worker_metrics: Dict[str, WorkerMetrics], total_shards: int = 16
    ) -> Dict[str, List[int]]:
        """Calculate optimal shard distribution based on performance"""
        if not worker_metrics:
            return {}

        # Sort workers by performance (lower score is better)
        sorted_workers = sorted(worker_metrics.values(), key=lambda w: w.performance_score)

        # Calculate relative performance weights
        # Invert scores so better performers get higher weights
        scores = [w.performance_score for w in sorted_workers]
        min_score = min(scores)
        weights = [min_score / s for s in scores]
        total_weight = sum(weights)

        # Distribute shards proportionally
        shard_distribution = {}
        assigned_shards = 0

        for i, worker in enumerate(sorted_workers):
            # Calculate shards for this worker
            if i == len(sorted_workers) - 1:
                # Last worker gets remaining shards
                num_shards = total_shards - assigned_shards
            else:
                # Proportional assignment
                proportion = weights[i] / total_weight
                num_shards = int(proportion * total_shards)
                # Ensure at least 1 shard per worker
                num_shards = max(1, num_shards)

            # Assign specific shard IDs
            shard_ids = list(range(assigned_shards, assigned_shards + num_shards))
            shard_distribution[worker.worker_id] = shard_ids
            assigned_shards += num_shards

            logger.info(
                f"Worker {worker.worker_id} ({worker.gpu_type}): "
                f"{num_shards} shards, performance score: {worker.performance_score:.3f}"
            )

        return shard_distribution

    def apply_rebalancing(self, new_distribution: Dict[str, List[int]]):
        """Apply the new shard distribution"""
        # Store in Redis
        self.redis_client.hset("shard_distribution", "current", pickle.dumps(new_distribution))

        # Log rebalancing event
        event = {
            "timestamp": datetime.now().isoformat(),
            "distribution": new_distribution,
            "worker_count": len(new_distribution),
            "total_shards": sum(len(shards) for shards in new_distribution.values()),
        }

        event_key = f"rebalance_event:{int(time.time())}"
        self.redis_client.set(event_key, json.dumps(event))

        # Notify workers of new distribution
        self.redis_client.publish("shard_rebalance", pickle.dumps(new_distribution))

        logger.info(f"Applied new shard distribution: {new_distribution}")

    def should_rebalance(self, worker_metrics: Dict[str, WorkerMetrics]) -> bool:
        """Determine if rebalancing is needed"""
        if not worker_metrics or len(worker_metrics) < 2:
            return False

        # Check time since last rebalance
        if time.time() - self.last_rebalance < self.rebalance_interval:
            return False

        # Check performance variance
        scores = [w.performance_score for w in worker_metrics.values()]
        variance = np.var(scores)

        # Rebalance if high variance in performance
        if variance > 0.5:
            logger.info(f"High performance variance detected: {variance:.3f}")
            return True

        # Check for significant GPU differences
        gpu_types = [w.gpu_type for w in worker_metrics.values()]
        if len(set(gpu_types)) > 1:
            # Different GPU types present
            score_by_gpu = {}
            for w in worker_metrics.values():
                if w.gpu_type not in score_by_gpu:
                    score_by_gpu[w.gpu_type] = []
                score_by_gpu[w.gpu_type].append(w.performance_score)

            # Check if GPU types have significantly different performance
            avg_scores = {gpu: np.mean(scores) for gpu, scores in score_by_gpu.items()}
            score_values = list(avg_scores.values())

            if max(score_values) / min(score_values) > 1.5:
                logger.info("Significant GPU performance difference detected")
                return True

        return False

    def monitor_and_rebalance(self):
        """Main monitoring loop"""
        logger.info("Starting dynamic shard rebalancer...")

        while True:
            try:
                # Get current worker metrics
                worker_metrics = self.get_worker_metrics()

                if not worker_metrics:
                    logger.info("No worker metrics available yet")
                    time.sleep(60)
                    continue

                # Log current state
                logger.info(f"Monitoring {len(worker_metrics)} workers")
                for worker_id, metrics in worker_metrics.items():
                    logger.info(
                        f"  {worker_id}: {len(metrics.current_shards)} shards, "
                        f"score: {metrics.performance_score:.3f}"
                    )

                # Check if rebalancing is needed
                if self.should_rebalance(worker_metrics):
                    logger.info("Rebalancing triggered")

                    # Calculate new distribution
                    new_distribution = self.calculate_optimal_shard_distribution(worker_metrics)

                    # Apply rebalancing
                    self.apply_rebalancing(new_distribution)
                    self.last_rebalance = time.time()
                else:
                    logger.info("No rebalancing needed")

                # Sleep before next check
                time.sleep(60)  # Check every minute

            except Exception as e:
                logger.error(f"Error in rebalancer: {e}")
                time.sleep(60)


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--redis-host", default="redis-service", help="Redis host address")
    parser.add_argument(
        "--rebalance-interval", type=int, default=300, help="Minimum seconds between rebalances"
    )
    parser.add_argument(
        "--performance-window",
        type=int,
        default=3600,
        help="Time window for performance metrics (seconds)",
    )
    args = parser.parse_args()

    rebalancer = DynamicShardRebalancer(
        redis_host=args.redis_host,
        rebalance_interval=args.rebalance_interval,
        performance_window=args.performance_window,
    )

    rebalancer.monitor_and_rebalance()


if __name__ == "__main__":
    main()
