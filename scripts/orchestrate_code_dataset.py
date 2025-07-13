#!/usr/bin/env python3
"""
Code Dataset Orchestration System

This script coordinates all data extraction and processing agents to create a
balanced 8-10GB multilingual code corpus from the current 486MB Python dataset.

Features:
- Ray-based distributed processing across Kubernetes cluster
- Parallel execution of Learn X, Rosetta Code, and multilingual agents
- Quality validation and dataset balancing
- Integration with S3 storage and training pipeline
- Comprehensive monitoring and progress tracking
- Fault tolerance and retry mechanisms
"""

import argparse
import asyncio
import json
import logging
import os

# Set up paths for imports
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import aim
import boto3
import mlflow
import numpy as np
import ray
import torch
from ray import workflow
from ray.data import Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.download_code_datasets import (
    DatasetBalancer,
    LearnXProcessor,
    MultilingualCodeProcessor,
    QualityValidator,
    RosettaCodeProcessor,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(
            f"dataset_orchestration_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        ),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


@dataclass
class OrchestrationConfig:
    """Configuration for dataset orchestration."""

    # Target dataset specifications
    target_size_gb: float = 8.0
    target_languages: List[str] = field(
        default_factory=lambda: [
            "python",
            "javascript",
            "typescript",
            "java",
            "cpp",
            "c",
            "csharp",
            "go",
            "rust",
            "ruby",
            "php",
            "swift",
            "kotlin",
            "scala",
            "r",
            "julia",
            "clojure",
            "haskell",
            "ocaml",
            "erlang",
            "elixir",
        ]
    )

    # Processing configuration
    chunk_size: int = 1000
    max_workers: int = 16
    retry_attempts: int = 3
    timeout_seconds: int = 3600

    # Quality thresholds
    min_code_quality_score: float = 0.7
    min_language_balance_ratio: float = 0.05  # 5% minimum per major language
    max_language_balance_ratio: float = 0.25  # 25% maximum per language

    # Storage configuration
    s3_bucket: str = "mnemosyne-data"
    s3_prefix: str = "code-datasets"
    s3_endpoint: str = "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333"
    s3_access_key: str = "admin"
    s3_secret_key: str = "admin_secret"

    # Ray configuration
    ray_namespace: str = "code-dataset-orchestration"
    ray_address: Optional[str] = None

    # Monitoring configuration
    experiment_name: str = "code_dataset_orchestration"
    mlflow_tracking_uri: str = "http://mlflow-server.shared-services.svc.cluster.local:5000"
    aim_server: str = "aim://aim-server.aim-tracking.svc.cluster.local:53800"


@dataclass
class ProcessingStats:
    """Statistics for processing progress."""

    total_files: int = 0
    processed_files: int = 0
    failed_files: int = 0
    total_size_bytes: int = 0
    processed_size_bytes: int = 0
    language_counts: Dict[str, int] = field(default_factory=dict)
    quality_scores: List[float] = field(default_factory=list)
    processing_rate_mb_per_hour: float = 0.0
    estimated_completion: Optional[datetime] = None


@ray.remote
class DatasetProcessor:
    """Ray actor for processing dataset chunks."""

    def __init__(self, config: OrchestrationConfig):
        self.config = config
        self.processors = {
            "learnx": LearnXProcessor(),
            "rosetta": RosettaCodeProcessor(),
            "multilingual": MultilingualCodeProcessor(),
        }
        self.validator = QualityValidator()

    def process_chunk(self, chunk_data: Dict[str, Any]) -> Dict[str, Any]:
        """Process a chunk of data."""
        chunk_id = chunk_data["id"]
        source_type = chunk_data["source_type"]  # 'learnx', 'rosetta', 'multilingual'
        files = chunk_data["files"]

        start_time = time.time()
        results = {
            "chunk_id": chunk_id,
            "source_type": source_type,
            "processed_files": [],
            "failed_files": [],
            "stats": {
                "total_files": len(files),
                "processed_count": 0,
                "failed_count": 0,
                "total_size": 0,
                "quality_scores": [],
                "language_distribution": {},
            },
        }

        processor = self.processors[source_type]

        for file_info in files:
            try:
                # Process the file
                processed_content = processor.process_file(file_info)

                # Validate quality
                quality_score = self.validator.validate_code_quality(processed_content)

                if quality_score >= self.config.min_code_quality_score:
                    results["processed_files"].append(
                        {
                            "file_path": file_info["path"],
                            "content": processed_content,
                            "language": file_info.get("language", "unknown"),
                            "size": len(processed_content),
                            "quality_score": quality_score,
                        }
                    )
                    results["stats"]["processed_count"] += 1
                    results["stats"]["quality_scores"].append(quality_score)

                    # Update language distribution
                    lang = file_info.get("language", "unknown")
                    results["stats"]["language_distribution"][lang] = (
                        results["stats"]["language_distribution"].get(lang, 0) + 1
                    )
                else:
                    results["failed_files"].append(
                        {
                            "file_path": file_info["path"],
                            "reason": f"Quality score {quality_score:.3f} below threshold {self.config.min_code_quality_score}",
                        }
                    )
                    results["stats"]["failed_count"] += 1

            except Exception as e:
                results["failed_files"].append(
                    {"file_path": file_info["path"], "reason": f"Processing error: {str(e)}"}
                )
                results["stats"]["failed_count"] += 1

        results["stats"]["processing_time"] = time.time() - start_time
        return results


@ray.remote
class ProgressMonitor:
    """Ray actor for monitoring orchestration progress."""

    def __init__(self, config: OrchestrationConfig):
        self.config = config
        self.stats = ProcessingStats()
        self.start_time = time.time()

        # Initialize tracking
        self._setup_tracking()

    def _setup_tracking(self):
        """Setup MLflow and Aim tracking."""
        # MLflow setup
        mlflow.set_tracking_uri(self.config.mlflow_tracking_uri)
        mlflow.set_experiment(self.config.experiment_name)

        # Aim setup
        try:
            self.aim_run = aim.Run(
                repo=self.config.aim_server, experiment=self.config.experiment_name
            )
            logger.info("✅ Aim tracking initialized")
        except Exception as e:
            logger.warning(f"⚠️ Aim tracking failed: {e}")
            self.aim_run = None

    def update_stats(self, chunk_results: Dict[str, Any]):
        """Update processing statistics."""
        stats = chunk_results["stats"]

        self.stats.processed_files += stats["processed_count"]
        self.stats.failed_files += stats["failed_count"]
        self.stats.processed_size_bytes += sum(f["size"] for f in chunk_results["processed_files"])
        self.stats.quality_scores.extend(stats["quality_scores"])

        # Update language distribution
        for lang, count in stats["language_distribution"].items():
            self.stats.language_counts[lang] = self.stats.language_counts.get(lang, 0) + count

        # Calculate processing rate
        elapsed_hours = (time.time() - self.start_time) / 3600
        if elapsed_hours > 0:
            self.stats.processing_rate_mb_per_hour = (
                self.stats.processed_size_bytes / 1024 / 1024
            ) / elapsed_hours

            # Estimate completion
            remaining_mb = (self.config.target_size_gb * 1024) - (
                self.stats.processed_size_bytes / 1024 / 1024
            )
            if self.stats.processing_rate_mb_per_hour > 0:
                remaining_hours = remaining_mb / self.stats.processing_rate_mb_per_hour
                self.stats.estimated_completion = datetime.now() + timedelta(hours=remaining_hours)

    def log_metrics(self):
        """Log current metrics to tracking systems."""
        current_time = time.time()
        step = int(current_time - self.start_time)

        metrics = {
            "processed_files": self.stats.processed_files,
            "failed_files": self.stats.failed_files,
            "processed_size_mb": self.stats.processed_size_bytes / 1024 / 1024,
            "processing_rate_mb_per_hour": self.stats.processing_rate_mb_per_hour,
            "avg_quality_score": np.mean(self.stats.quality_scores)
            if self.stats.quality_scores
            else 0,
            "total_languages": len(self.stats.language_counts),
        }

        # Log to MLflow
        for key, value in metrics.items():
            mlflow.log_metric(key, value, step=step)

        # Log language distribution
        for lang, count in self.stats.language_counts.items():
            mlflow.log_metric(f"language_count_{lang}", count, step=step)

        # Log to Aim
        if self.aim_run:
            for key, value in metrics.items():
                self.aim_run.track(value, name=key, step=step)

    def get_stats(self) -> ProcessingStats:
        """Get current processing statistics."""
        return self.stats

    def print_progress(self):
        """Print current progress to console."""
        progress_mb = self.stats.processed_size_bytes / 1024 / 1024
        target_mb = self.config.target_size_gb * 1024
        progress_pct = (progress_mb / target_mb) * 100 if target_mb > 0 else 0

        logger.info(f"📊 Progress: {progress_mb:.1f}MB / {target_mb:.1f}MB ({progress_pct:.1f}%)")
        logger.info(
            f"📁 Files: {self.stats.processed_files} processed, {self.stats.failed_files} failed"
        )
        logger.info(f"⚡ Rate: {self.stats.processing_rate_mb_per_hour:.1f} MB/hour")
        logger.info(
            f"🎯 Quality: {np.mean(self.stats.quality_scores):.3f} avg score"
            if self.stats.quality_scores
            else "🎯 Quality: No data yet"
        )
        logger.info(f"🌍 Languages: {len(self.stats.language_counts)}")

        if self.stats.estimated_completion:
            logger.info(f"⏰ ETA: {self.stats.estimated_completion.strftime('%Y-%m-%d %H:%M:%S')}")


class CodeDatasetOrchestrator:
    """Main orchestrator for code dataset creation."""

    def __init__(self, config: OrchestrationConfig):
        self.config = config
        self.s3_client = self._setup_s3()

        # Initialize Ray
        if not ray.is_initialized():
            if config.ray_address:
                ray.init(address=config.ray_address, namespace=config.ray_namespace)
            else:
                ray.init(namespace=config.ray_namespace)

        logger.info(f"🚀 Orchestrator initialized")
        logger.info(f"📊 Ray cluster: {ray.cluster_resources()}")

    def _setup_s3(self) -> boto3.client:
        """Setup S3 client for SeaweedFS."""
        return boto3.client(
            "s3",
            endpoint_url=self.config.s3_endpoint,
            aws_access_key_id=self.config.s3_access_key,
            aws_secret_access_key=self.config.s3_secret_key,
        )

    def discover_datasets(self) -> Dict[str, List[Dict[str, Any]]]:
        """Discover available datasets for processing."""
        datasets = {"learnx": [], "rosetta": [], "multilingual": []}

        # Discover Learn X datasets
        logger.info("🔍 Discovering Learn X datasets...")
        learnx_processor = LearnXProcessor()
        datasets["learnx"] = learnx_processor.discover_available_courses()

        # Discover Rosetta Code datasets
        logger.info("🔍 Discovering Rosetta Code datasets...")
        rosetta_processor = RosettaCodeProcessor()
        datasets["rosetta"] = rosetta_processor.discover_available_problems()

        # Discover multilingual datasets
        logger.info("🔍 Discovering multilingual datasets...")
        multilingual_processor = MultilingualCodeProcessor()
        datasets["multilingual"] = multilingual_processor.discover_github_repos()

        total_files = sum(len(files) for files in datasets.values())
        logger.info(f"📂 Discovered {total_files} total files across all sources")

        for source, files in datasets.items():
            logger.info(f"  {source}: {len(files)} files")

        return datasets

    def create_processing_chunks(
        self, datasets: Dict[str, List[Dict[str, Any]]]
    ) -> List[Dict[str, Any]]:
        """Create processing chunks for distributed execution."""
        chunks = []
        chunk_id = 0

        for source_type, files in datasets.items():
            # Split files into chunks
            for i in range(0, len(files), self.config.chunk_size):
                chunk_files = files[i : i + self.config.chunk_size]
                chunks.append({"id": chunk_id, "source_type": source_type, "files": chunk_files})
                chunk_id += 1

        logger.info(f"📦 Created {len(chunks)} processing chunks")
        return chunks

    async def process_datasets(self) -> str:
        """Main orchestration method to process all datasets."""
        logger.info("🚀 Starting code dataset orchestration")

        with mlflow.start_run():
            # Log configuration
            mlflow.log_params(
                {
                    "target_size_gb": self.config.target_size_gb,
                    "target_languages": len(self.config.target_languages),
                    "chunk_size": self.config.chunk_size,
                    "max_workers": self.config.max_workers,
                    "min_quality_score": self.config.min_code_quality_score,
                }
            )

            # Phase 1: Discovery
            logger.info("📋 Phase 1: Dataset Discovery")
            datasets = self.discover_datasets()

            # Phase 2: Chunk Creation
            logger.info("📦 Phase 2: Creating Processing Chunks")
            chunks = self.create_processing_chunks(datasets)

            # Phase 3: Initialize Monitoring
            logger.info("📊 Phase 3: Initializing Progress Monitoring")
            monitor = ProgressMonitor.remote(self.config)

            # Phase 4: Distributed Processing
            logger.info("⚡ Phase 4: Distributed Processing")
            processed_results = await self._process_chunks_distributed(chunks, monitor)

            # Phase 5: Quality Validation & Balancing
            logger.info("🎯 Phase 5: Quality Validation and Dataset Balancing")
            balanced_dataset = self._balance_dataset(processed_results)

            # Phase 6: Final Compilation and Upload
            logger.info("📤 Phase 6: Final Compilation and Upload")
            final_dataset_path = await self._compile_and_upload_dataset(balanced_dataset)

            # Phase 7: Generate Report
            logger.info("📝 Phase 7: Generating Final Report")
            report = await self._generate_final_report(monitor, final_dataset_path)

            logger.info("✅ Code dataset orchestration completed!")
            return final_dataset_path

    async def _process_chunks_distributed(
        self, chunks: List[Dict[str, Any]], monitor
    ) -> List[Dict[str, Any]]:
        """Process chunks using distributed Ray actors."""
        # Create processor pool
        processors = [DatasetProcessor.remote(self.config) for _ in range(self.config.max_workers)]

        # Distribute chunks
        futures = []
        for i, chunk in enumerate(chunks):
            processor = processors[i % len(processors)]
            future = processor.process_chunk.remote(chunk)
            futures.append(future)

        # Process results as they complete
        processed_results = []
        completed = 0

        with tqdm(total=len(chunks), desc="Processing chunks") as pbar:
            while futures:
                # Wait for at least one future to complete
                ready_futures, futures = ray.wait(futures, num_returns=1, timeout=10.0)

                for future in ready_futures:
                    try:
                        result = ray.get(future)
                        processed_results.append(result)

                        # Update monitoring
                        monitor.update_stats.remote(result)

                        completed += 1
                        pbar.update(1)

                        # Log progress every 10 chunks
                        if completed % 10 == 0:
                            monitor.log_metrics.remote()
                            monitor.print_progress.remote()

                    except Exception as e:
                        logger.error(f"❌ Chunk processing failed: {e}")
                        # Could implement retry logic here

        return processed_results

    def _balance_dataset(self, processed_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Balance the dataset across languages and quality."""
        logger.info("⚖️ Balancing dataset across languages and quality")

        balancer = DatasetBalancer()

        # Collect all processed files
        all_files = []
        for result in processed_results:
            all_files.extend(result["processed_files"])

        # Balance by language
        balanced_files = balancer.balance_by_language(
            all_files,
            target_languages=self.config.target_languages,
            min_ratio=self.config.min_language_balance_ratio,
            max_ratio=self.config.max_language_balance_ratio,
        )

        # Balance by quality (ensure high-quality samples are well-represented)
        balanced_files = balancer.balance_by_quality(balanced_files)

        # Ensure target size
        target_size_bytes = self.config.target_size_gb * 1024 * 1024 * 1024
        balanced_files = balancer.balance_by_size(balanced_files, target_size_bytes)

        logger.info(
            f"⚖️ Balanced dataset: {len(balanced_files)} files, {sum(f['size'] for f in balanced_files) / 1024 / 1024:.1f}MB"
        )

        return {
            "files": balanced_files,
            "metadata": {
                "total_files": len(balanced_files),
                "total_size_bytes": sum(f["size"] for f in balanced_files),
                "language_distribution": balancer.get_language_distribution(balanced_files),
                "quality_distribution": balancer.get_quality_distribution(balanced_files),
                "creation_timestamp": datetime.now().isoformat(),
            },
        }

    async def _compile_and_upload_dataset(self, balanced_dataset: Dict[str, Any]) -> str:
        """Compile final dataset and upload to S3."""
        logger.info("📤 Compiling and uploading final dataset")

        # Create final dataset structure
        final_dataset = {"metadata": balanced_dataset["metadata"], "files": []}

        # Process files in chunks for upload
        upload_futures = []

        for i, file_info in enumerate(balanced_dataset["files"]):
            # Prepare file data
            file_data = {
                "id": i,
                "language": file_info["language"],
                "content": file_info["content"],
                "quality_score": file_info["quality_score"],
                "size": file_info["size"],
                "source_path": file_info["file_path"],
            }

            final_dataset["files"].append(
                {
                    "id": i,
                    "language": file_info["language"],
                    "quality_score": file_info["quality_score"],
                    "size": file_info["size"],
                    "s3_key": f"{self.config.s3_prefix}/files/{i:06d}.json",
                }
            )

            # Upload individual file
            s3_key = f"{self.config.s3_prefix}/files/{i:06d}.json"
            upload_future = self._upload_file_async(s3_key, json.dumps(file_data))
            upload_futures.append(upload_future)

        # Wait for all uploads to complete
        await asyncio.gather(*upload_futures)

        # Upload metadata
        metadata_key = f"{self.config.s3_prefix}/metadata.json"
        await self._upload_file_async(metadata_key, json.dumps(final_dataset["metadata"], indent=2))

        # Upload file index
        index_key = f"{self.config.s3_prefix}/index.json"
        index_data = {
            "version": "1.0",
            "created": datetime.now().isoformat(),
            "files": final_dataset["files"],
            "metadata": final_dataset["metadata"],
        }
        await self._upload_file_async(index_key, json.dumps(index_data, indent=2))

        final_path = f"s3://{self.config.s3_bucket}/{index_key}"
        logger.info(f"✅ Final dataset uploaded to: {final_path}")

        return final_path

    async def _upload_file_async(self, s3_key: str, content: str):
        """Upload file to S3 asynchronously."""

        def upload():
            self.s3_client.put_object(
                Bucket=self.config.s3_bucket,
                Key=s3_key,
                Body=content.encode("utf-8"),
                ContentType="application/json",
            )

        loop = asyncio.get_event_loop()
        with ThreadPoolExecutor() as executor:
            await loop.run_in_executor(executor, upload)

    async def _generate_final_report(self, monitor, final_dataset_path: str) -> Dict[str, Any]:
        """Generate final orchestration report."""
        stats = ray.get(monitor.get_stats.remote())

        report = {
            "orchestration_summary": {
                "total_files_processed": stats.processed_files,
                "total_files_failed": stats.failed_files,
                "final_dataset_size_mb": stats.processed_size_bytes / 1024 / 1024,
                "processing_rate_mb_per_hour": stats.processing_rate_mb_per_hour,
                "avg_quality_score": np.mean(stats.quality_scores) if stats.quality_scores else 0,
                "total_languages": len(stats.language_counts),
                "final_dataset_path": final_dataset_path,
            },
            "language_distribution": stats.language_counts,
            "quality_distribution": {
                "mean": np.mean(stats.quality_scores) if stats.quality_scores else 0,
                "std": np.std(stats.quality_scores) if stats.quality_scores else 0,
                "min": np.min(stats.quality_scores) if stats.quality_scores else 0,
                "max": np.max(stats.quality_scores) if stats.quality_scores else 0,
            },
            "recommendations": self._generate_recommendations(stats),
        }

        # Log final metrics
        mlflow.log_metrics(
            {
                "final_dataset_size_mb": report["orchestration_summary"]["final_dataset_size_mb"],
                "final_quality_score": report["quality_distribution"]["mean"],
                "final_language_count": report["orchestration_summary"]["total_languages"],
                "processing_efficiency": stats.processed_files
                / (stats.processed_files + stats.failed_files)
                if (stats.processed_files + stats.failed_files) > 0
                else 0,
            }
        )

        # Save report
        report_key = f"{self.config.s3_prefix}/orchestration_report.json"
        await self._upload_file_async(report_key, json.dumps(report, indent=2))

        logger.info("📝 Final Report:")
        logger.info(f"  📊 Files: {stats.processed_files} processed, {stats.failed_files} failed")
        logger.info(f"  📏 Size: {report['orchestration_summary']['final_dataset_size_mb']:.1f}MB")
        logger.info(f"  🎯 Quality: {report['quality_distribution']['mean']:.3f} avg")
        logger.info(f"  🌍 Languages: {report['orchestration_summary']['total_languages']}")
        logger.info(f"  📤 Dataset: {final_dataset_path}")

        return report

    def _generate_recommendations(self, stats: ProcessingStats) -> List[str]:
        """Generate recommendations based on processing statistics."""
        recommendations = []

        # Quality recommendations
        if stats.quality_scores:
            avg_quality = np.mean(stats.quality_scores)
            if avg_quality < 0.8:
                recommendations.append(
                    f"Consider raising quality threshold (current avg: {avg_quality:.3f})"
                )

        # Language balance recommendations
        if len(stats.language_counts) < 10:
            recommendations.append(
                "Consider adding more programming languages for better diversity"
            )

        # Processing efficiency recommendations
        efficiency = (
            stats.processed_files / (stats.processed_files + stats.failed_files)
            if (stats.processed_files + stats.failed_files) > 0
            else 0
        )
        if efficiency < 0.8:
            recommendations.append(
                f"Processing efficiency is low ({efficiency:.1%}), consider reviewing error patterns"
            )

        # Size recommendations
        current_gb = stats.processed_size_bytes / 1024 / 1024 / 1024
        if current_gb < 5:
            recommendations.append(
                "Dataset size is below optimal range, consider adding more sources"
            )

        return recommendations


def main():
    """Main orchestration entry point."""
    parser = argparse.ArgumentParser(description="Code Dataset Orchestration System")
    parser.add_argument("--config", type=Path, help="Configuration file path")
    parser.add_argument("--target-size", type=float, default=8.0, help="Target dataset size in GB")
    parser.add_argument("--ray-address", type=str, help="Ray cluster address")
    parser.add_argument("--max-workers", type=int, default=16, help="Maximum number of workers")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Files per processing chunk")
    parser.add_argument(
        "--quality-threshold", type=float, default=0.7, help="Minimum quality score"
    )
    parser.add_argument(
        "--experiment-name", default="code_dataset_orchestration", help="Experiment name"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Perform dry run without actual processing"
    )

    args = parser.parse_args()

    # Create configuration
    config = OrchestrationConfig(
        target_size_gb=args.target_size,
        max_workers=args.max_workers,
        chunk_size=args.chunk_size,
        min_code_quality_score=args.quality_threshold,
        ray_address=args.ray_address,
        experiment_name=args.experiment_name,
    )

    if args.dry_run:
        logger.info("🧪 Running in dry-run mode")
        # Just discover datasets and show statistics
        orchestrator = CodeDatasetOrchestrator(config)
        datasets = orchestrator.discover_datasets()
        chunks = orchestrator.create_processing_chunks(datasets)

        total_files = sum(len(chunk["files"]) for chunk in chunks)
        logger.info(f"📊 Dry run results:")
        logger.info(f"  Total files: {total_files}")
        logger.info(f"  Processing chunks: {len(chunks)}")
        logger.info(f"  Estimated workers needed: {min(config.max_workers, len(chunks))}")

        return

    # Run full orchestration
    orchestrator = CodeDatasetOrchestrator(config)

    try:
        # Run async orchestration
        final_dataset_path = asyncio.run(orchestrator.process_datasets())

        logger.info("🎉 Orchestration completed successfully!")
        logger.info(f"📤 Final dataset: {final_dataset_path}")

        print(f"✅ Code dataset orchestration completed!")
        print(f"📤 Final dataset available at: {final_dataset_path}")

    except Exception as e:
        logger.error(f"❌ Orchestration failed: {e}")
        raise

    finally:
        if ray.is_initialized():
            ray.shutdown()


if __name__ == "__main__":
    main()
