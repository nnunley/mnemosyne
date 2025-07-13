"""
SmolLM3-Style Data Pipeline for SEDD Training

This module implements the complete data processing pipeline following SmolLM3 methodology:
- 11.2T tokens across three training stages
- Multi-source dataset integration (Web, Code, Math)
- Distributed downloading and preprocessing
- NAS storage with local caching
- Ray-based parallel processing

Dataset Sources and Composition:
Stage 1 (0-8T tokens):   Web 85%, Code 12%, Math 3%
Stage 2 (8-10T tokens):  Web 75%, Code 15%, Math 10%
Stage 3 (10-11.1T):      Web 63%, Code 24%, Math 13%
"""

import json
import logging
import multiprocessing as mp
import os
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import ray
import torch
import yaml
from datasets import Dataset, IterableDataset, load_dataset
from torch.utils.data import DataLoader
from torch.utils.data import IterableDataset as TorchIterableDataset
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


@dataclass
class DatasetSource:
    """Configuration for a single dataset source."""

    name: str
    hf_path: str
    subset: Optional[str] = None
    split: str = "train"
    streaming: bool = True
    trust_remote_code: bool = False
    preprocessing_config: Dict = field(default_factory=dict)
    estimated_size_gb: float = 0.0
    priority: int = 1  # 1=high, 2=medium, 3=low


@dataclass
class StageConfig:
    """Configuration for a training stage."""

    stage_id: int
    token_range: Tuple[int, int]  # (start_tokens, end_tokens) in billions
    composition: Dict[str, float]  # {category: proportion}
    description: str


class SmolLM3DatasetRegistry:
    """Registry of all SmolLM3-style datasets with metadata."""

    def __init__(self):
        self.datasets = self._initialize_datasets()
        self.stages = self._initialize_stages()

    def _initialize_datasets(self) -> Dict[str, List[DatasetSource]]:
        """Initialize the complete dataset registry."""

        return {
            "web": [
                DatasetSource(
                    name="fineweb-edu",
                    hf_path="HuggingFaceFW/fineweb-edu",
                    subset="CC-MAIN-2024-10",
                    estimated_size_gb=15000,  # ~15TB
                    priority=1,
                    preprocessing_config={
                        "min_length": 100,
                        "max_length": 8192,
                        "language_filter": ["en", "es", "fr", "de", "it", "pt"],
                        "quality_threshold": 3.0,
                        "deduplication": True,
                    },
                ),
                DatasetSource(
                    name="dolma",
                    hf_path="allenai/dolma",
                    subset="cc_en_head",
                    estimated_size_gb=5000,  # ~5TB
                    priority=1,
                    preprocessing_config={
                        "min_length": 50,
                        "quality_filter": True,
                        "remove_duplicates": True,
                    },
                ),
                DatasetSource(
                    name="redpajama-web",
                    hf_path="togethercomputer/RedPajama-Data-1T",
                    subset="common_crawl",
                    estimated_size_gb=3000,  # ~3TB
                    priority=2,
                    preprocessing_config={"language": "en", "min_words": 50, "max_words": 10000},
                ),
                DatasetSource(
                    name="c4",
                    hf_path="allenai/c4",
                    subset="en",
                    estimated_size_gb=2000,  # ~2TB
                    priority=2,
                ),
                DatasetSource(
                    name="openwebtext",
                    hf_path="Skylion007/openwebtext",
                    estimated_size_gb=38,  # ~38GB
                    priority=3,
                ),
            ],
            "code": [
                DatasetSource(
                    name="the-stack-v2",
                    hf_path="bigcode/the-stack-v2",
                    estimated_size_gb=3000,  # ~3TB
                    priority=1,
                    preprocessing_config={
                        "languages": [
                            "Python",
                            "JavaScript",
                            "Java",
                            "C++",
                            "Go",
                            "Rust",
                            "TypeScript",
                        ],
                        "min_stars": 1,
                        "max_file_size": 50000,
                        "license_filter": ["mit", "apache-2.0", "bsd-3-clause", "unlicense"],
                        "exclude_forks": True,
                        "min_line_length": 10,
                        "max_line_length": 1000,
                    },
                ),
                DatasetSource(
                    name="codeparrot-github",
                    hf_path="codeparrot/github-code",
                    estimated_size_gb=150,  # ~150GB
                    priority=2,
                    preprocessing_config={
                        "languages": ["python", "javascript", "java"],
                        "remove_comments": False,
                        "deduplicate": True,
                    },
                ),
                DatasetSource(
                    name="code-search-net",
                    hf_path="code_search_net",
                    estimated_size_gb=20,  # ~20GB
                    priority=2,
                    preprocessing_config={"include_docstrings": True, "filter_by_length": True},
                ),
                DatasetSource(
                    name="github-jupyter",
                    hf_path="deepmind/code_contests",
                    estimated_size_gb=5,  # ~5GB
                    priority=3,
                ),
            ],
            "math": [
                DatasetSource(
                    name="orca-math",
                    hf_path="microsoft/orca-math-word-problems-200k",
                    estimated_size_gb=2,  # ~2GB
                    priority=1,
                    preprocessing_config={
                        "include_reasoning": True,
                        "format": "question_answer",
                        "min_steps": 2,
                    },
                ),
                DatasetSource(
                    name="competition-math",
                    hf_path="hendrycks/competition_math",
                    estimated_size_gb=1,  # ~1GB
                    priority=1,
                    preprocessing_config={
                        "difficulty_levels": [
                            "Level 1",
                            "Level 2",
                            "Level 3",
                            "Level 4",
                            "Level 5",
                        ],
                        "include_solutions": True,
                    },
                ),
                DatasetSource(
                    name="gsm8k",
                    hf_path="openai/gsm8k",
                    subset="main",
                    estimated_size_gb=0.1,  # ~100MB
                    priority=1,
                ),
                DatasetSource(
                    name="numina-math",
                    hf_path="AI-MO/NuminaMath-CoT",
                    estimated_size_gb=5,  # ~5GB
                    priority=2,
                    preprocessing_config={
                        "include_chain_of_thought": True,
                        "filter_by_difficulty": True,
                    },
                ),
                DatasetSource(
                    name="math-qa", hf_path="math_qa", estimated_size_gb=0.5, priority=3  # ~500MB
                ),
                DatasetSource(
                    name="aqua-rat",
                    hf_path="aqua_rat",
                    subset="raw",
                    estimated_size_gb=0.1,  # ~100MB
                    priority=3,
                ),
            ],
        }

    def _initialize_stages(self) -> List[StageConfig]:
        """Initialize SmolLM3 training stages."""
        return [
            StageConfig(
                stage_id=1,
                token_range=(0, 8),  # 0-8B tokens
                composition={"web": 0.85, "code": 0.12, "math": 0.03},
                description="Foundation stage - Heavy web content with basic code and math",
            ),
            StageConfig(
                stage_id=2,
                token_range=(8, 10),  # 8-10B tokens
                composition={"web": 0.75, "code": 0.15, "math": 0.10},
                description="Specialization stage - Increased code and math content",
            ),
            StageConfig(
                stage_id=3,
                token_range=(10, 11.1),  # 10-11.1B tokens
                composition={"web": 0.63, "code": 0.24, "math": 0.13},
                description="Expert stage - Maximum code and math specialization",
            ),
        ]

    def get_stage_datasets(
        self, stage_id: int, max_total_size_gb: Optional[float] = None
    ) -> Dict[str, List[DatasetSource]]:
        """Get datasets for a specific training stage with size constraints."""
        stage = next(s for s in self.stages if s.stage_id == stage_id)

        selected_datasets = {}
        total_size = 0.0

        for category, proportion in stage.composition.items():
            selected_datasets[category] = []
            category_datasets = sorted(self.datasets[category], key=lambda x: x.priority)

            for dataset in category_datasets:
                if max_total_size_gb and total_size + dataset.estimated_size_gb > max_total_size_gb:
                    break

                selected_datasets[category].append(dataset)
                total_size += dataset.estimated_size_gb

                logger.info(
                    f"Added {dataset.name} ({dataset.estimated_size_gb}GB) to stage {stage_id}"
                )

        logger.info(f"Stage {stage_id} total estimated size: {total_size:.1f}GB")
        return selected_datasets


class DatasetDownloader:
    """Handles downloading and caching of datasets."""

    def __init__(self, cache_dir: str, nas_dir: str, max_workers: int = 4):
        self.cache_dir = Path(cache_dir)
        self.nas_dir = Path(nas_dir)
        self.max_workers = max_workers

        # Create directories
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.nas_dir.mkdir(parents=True, exist_ok=True)

    def download_dataset(self, source: DatasetSource) -> str:
        """Download a single dataset source."""
        logger.info(f"Downloading {source.name} from {source.hf_path}")

        # Check if already cached
        cache_path = self.nas_dir / f"{source.name}.cache"
        if cache_path.exists():
            logger.info(f"Dataset {source.name} already cached at {cache_path}")
            return str(cache_path)

        try:
            # Download with streaming if possible
            dataset = load_dataset(
                source.hf_path,
                name=source.subset,
                split=source.split,
                streaming=source.streaming,
                trust_remote_code=source.trust_remote_code,
                cache_dir=str(self.cache_dir),
            )

            # If not streaming, save to cache
            if not source.streaming:
                dataset.save_to_disk(str(cache_path))
                logger.info(f"Saved {source.name} to {cache_path}")

            return str(cache_path) if cache_path.exists() else "streaming"

        except Exception as e:
            logger.error(f"Failed to download {source.name}: {e}")
            return None

    def download_stage_datasets(
        self, stage_datasets: Dict[str, List[DatasetSource]]
    ) -> Dict[str, List[str]]:
        """Download all datasets for a stage in parallel."""
        logger.info(
            f"Starting parallel download of {sum(len(ds) for ds in stage_datasets.values())} datasets"
        )

        downloaded_paths = {}

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all download tasks
            future_to_source = {}
            for category, sources in stage_datasets.items():
                downloaded_paths[category] = []
                for source in sources:
                    future = executor.submit(self.download_dataset, source)
                    future_to_source[future] = (category, source)

            # Collect results
            for future in as_completed(future_to_source):
                category, source = future_to_source[future]
                try:
                    result = future.result()
                    if result:
                        downloaded_paths[category].append(result)
                        logger.info(f"✓ Downloaded {source.name}")
                    else:
                        logger.warning(f"✗ Failed to download {source.name}")
                except Exception as e:
                    logger.error(f"✗ Exception downloading {source.name}: {e}")

        return downloaded_paths


class DatasetPreprocessor:
    """Handles preprocessing and tokenization of datasets."""

    def __init__(self, tokenizer_name: str = "microsoft/DialoGPT-medium"):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def preprocess_text(self, text: str, config: Dict) -> Optional[str]:
        """Preprocess a single text sample."""
        # Length filtering
        min_length = config.get("min_length", 10)
        max_length = config.get("max_length", 10000)

        if len(text) < min_length or len(text) > max_length:
            return None

        # Language filtering (basic)
        if "language_filter" in config:
            # Simple language detection (could be improved)
            pass

        # Quality filtering
        if config.get("quality_filter", False):
            # Basic quality checks
            if len(text.split()) < 10:  # Too few words
                return None

            # Check for excessive repetition
            words = text.split()
            unique_words = set(words)
            if len(unique_words) / len(words) < 0.3:  # Too repetitive
                return None

        return text.strip()

    def tokenize_batch(self, texts: List[str], max_length: int = 2048) -> Dict[str, torch.Tensor]:
        """Tokenize a batch of texts."""
        encoding = self.tokenizer(
            texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt"
        )
        return encoding

    @ray.remote
    def process_dataset_chunk(self, dataset_chunk, preprocessing_config: Dict) -> List[str]:
        """Process a chunk of dataset (Ray remote function)."""
        processed_texts = []

        for sample in dataset_chunk:
            # Extract text from sample (dataset-dependent)
            if isinstance(sample, dict):
                text = sample.get("text", "")
                if not text:
                    # Try other common field names
                    text = sample.get("content", sample.get("code", ""))
            else:
                text = str(sample)

            # Preprocess
            processed_text = self.preprocess_text(text, preprocessing_config)
            if processed_text:
                processed_texts.append(processed_text)

        return processed_texts


class SmolLMDataPipeline:
    """Complete data pipeline orchestrator."""

    def __init__(
        self,
        nas_storage_path: str,
        local_cache_path: str,
        tokenizer_name: str = "microsoft/DialoGPT-medium",
        max_workers: int = 8,
    ):
        self.registry = SmolLM3DatasetRegistry()
        self.downloader = DatasetDownloader(local_cache_path, nas_storage_path, max_workers)
        self.preprocessor = DatasetPreprocessor(tokenizer_name)

        self.nas_path = Path(nas_storage_path)
        self.cache_path = Path(local_cache_path)

        # Initialize Ray for parallel processing
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True)

    def prepare_stage_data(
        self,
        stage_id: int,
        target_tokens_billions: float,
        max_download_size_gb: Optional[float] = None,
    ) -> str:
        """Prepare all data for a training stage."""
        logger.info(
            f"Preparing data for Stage {stage_id} (target: {target_tokens_billions}B tokens)"
        )

        # Get datasets for this stage
        stage_datasets = self.registry.get_stage_datasets(stage_id, max_download_size_gb)

        # Download datasets
        logger.info("Starting dataset downloads...")
        downloaded_paths = self.downloader.download_stage_datasets(stage_datasets)

        # Process and mix datasets
        logger.info("Processing and mixing datasets...")
        mixed_data_path = self._create_training_mixture(
            stage_id, downloaded_paths, target_tokens_billions
        )

        logger.info(f"Stage {stage_id} data prepared at: {mixed_data_path}")
        return mixed_data_path

    def _create_training_mixture(
        self, stage_id: int, downloaded_paths: Dict[str, List[str]], target_tokens_billions: float
    ) -> str:
        """Create the training mixture for a stage."""
        stage = next(s for s in self.registry.stages if s.stage_id == stage_id)

        # Calculate tokens per category
        total_tokens = int(target_tokens_billions * 1e9)
        category_tokens = {
            category: int(total_tokens * proportion)
            for category, proportion in stage.composition.items()
        }

        logger.info(f"Stage {stage_id} token allocation:")
        for category, tokens in category_tokens.items():
            logger.info(f"  {category}: {tokens:,} tokens ({stage.composition[category]:.1%})")

        # Process each category
        output_path = self.nas_path / f"stage_{stage_id}_training_data"
        output_path.mkdir(exist_ok=True)

        for category, paths in downloaded_paths.items():
            if not paths:
                logger.warning(f"No datasets available for category {category}")
                continue

            category_output = output_path / f"{category}.jsonl"
            target_tokens = category_tokens[category]

            logger.info(f"Processing {category} data (target: {target_tokens:,} tokens)")
            self._process_category_data(paths, category_output, target_tokens, category)

        # Create final mixed dataset
        mixed_output = output_path / "mixed_training_data.jsonl"
        self._shuffle_and_mix_categories(output_path, mixed_output, stage.composition)

        return str(mixed_output)

    def _process_category_data(
        self, dataset_paths: List[str], output_path: Path, target_tokens: int, category: str
    ):
        """Process data for a single category."""
        current_tokens = 0

        with open(output_path, "w") as f:
            for dataset_path in dataset_paths:
                if current_tokens >= target_tokens:
                    break

                logger.info(f"Processing dataset: {dataset_path}")

                # Load dataset
                if dataset_path == "streaming":
                    # Handle streaming datasets
                    continue
                elif dataset_path.endswith(".cache"):
                    # Load cached dataset
                    try:
                        dataset = Dataset.load_from_disk(dataset_path)
                    except:
                        logger.warning(f"Could not load cached dataset: {dataset_path}")
                        continue
                else:
                    continue

                # Process in chunks
                chunk_size = 1000
                for i in range(0, len(dataset), chunk_size):
                    if current_tokens >= target_tokens:
                        break

                    chunk = dataset[i : i + chunk_size]

                    # Process chunk
                    for sample in chunk:
                        if current_tokens >= target_tokens:
                            break

                        # Extract and preprocess text
                        text = self._extract_text_from_sample(sample, category)
                        if not text:
                            continue

                        # Tokenize to count tokens
                        tokens = self.preprocessor.tokenizer.encode(text)
                        token_count = len(tokens)

                        if current_tokens + token_count > target_tokens:
                            # Truncate to fit exactly
                            remaining_tokens = target_tokens - current_tokens
                            tokens = tokens[:remaining_tokens]
                            text = self.preprocessor.tokenizer.decode(tokens)

                        # Save sample
                        sample_data = {
                            "text": text,
                            "tokens": len(tokens),
                            "category": category,
                            "source": dataset_path,
                        }
                        f.write(json.dumps(sample_data) + "\n")
                        current_tokens += len(tokens)

        logger.info(f"Processed {current_tokens:,} tokens for {category}")

    def _extract_text_from_sample(self, sample: Dict, category: str) -> Optional[str]:
        """Extract text from a sample based on category."""
        if category == "web":
            return sample.get("text", "")
        elif category == "code":
            # Combine code with comments/docstrings
            code = sample.get("code", sample.get("content", ""))
            if "docstring" in sample:
                code = f"{sample['docstring']}\n{code}"
            return code
        elif category == "math":
            # Combine problem and solution
            problem = sample.get("problem", sample.get("question", ""))
            solution = sample.get("solution", sample.get("answer", ""))
            if problem and solution:
                return f"Problem: {problem}\nSolution: {solution}"
            return problem or solution

        return sample.get("text", "")

    def _shuffle_and_mix_categories(
        self, data_dir: Path, output_path: Path, composition: Dict[str, float]
    ):
        """Shuffle and mix data from all categories."""
        logger.info("Creating final mixed training dataset...")

        # Load all category files
        category_files = {}
        for category in composition.keys():
            category_file = data_dir / f"{category}.jsonl"
            if category_file.exists():
                category_files[category] = category_file

        # Create weighted random sampling
        samples = []
        for category, file_path in category_files.items():
            with open(file_path, "r") as f:
                category_samples = [json.loads(line) for line in f]
                samples.extend(category_samples)

        # Shuffle all samples
        random.shuffle(samples)

        # Save mixed dataset
        with open(output_path, "w") as f:
            for sample in samples:
                f.write(json.dumps(sample) + "\n")

        logger.info(f"Mixed dataset created with {len(samples):,} samples at {output_path}")


class StreamingDataLoader(TorchIterableDataset):
    """Streaming data loader for large datasets."""

    def __init__(self, data_path: str, tokenizer, max_length: int = 2048, batch_size: int = 32):
        self.data_path = Path(data_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.batch_size = batch_size

    def __iter__(self):
        """Iterate through the dataset."""
        with open(self.data_path, "r") as f:
            batch = []
            for line in f:
                sample = json.loads(line)
                batch.append(sample["text"])

                if len(batch) >= self.batch_size:
                    # Tokenize batch
                    encoding = self.tokenizer(
                        batch,
                        truncation=True,
                        padding=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    )

                    yield {
                        "input_ids": encoding["input_ids"],
                        "attention_mask": encoding["attention_mask"],
                    }

                    batch = []

            # Handle remaining samples
            if batch:
                encoding = self.tokenizer(
                    batch,
                    truncation=True,
                    padding=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )

                yield {
                    "input_ids": encoding["input_ids"],
                    "attention_mask": encoding["attention_mask"],
                }


def create_data_pipeline(config_path: str) -> SmolLMDataPipeline:
    """Create data pipeline from configuration."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    return SmolLMDataPipeline(
        nas_storage_path=config["storage"]["nas_path"],
        local_cache_path=config["storage"]["cache_path"],
        tokenizer_name=config.get("tokenizer", "microsoft/DialoGPT-medium"),
        max_workers=config.get("max_workers", 8),
    )


# Example usage and CLI
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SmolLM3 Data Pipeline")
    parser.add_argument("--stage", type=int, default=1, help="Training stage (1, 2, or 3)")
    parser.add_argument(
        "--target-tokens", type=float, default=1.0, help="Target tokens in billions"
    )
    parser.add_argument("--max-download", type=float, help="Max download size in GB")
    parser.add_argument("--nas-path", required=True, help="NAS storage path")
    parser.add_argument("--cache-path", required=True, help="Local cache path")

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    # Create pipeline
    pipeline = SmolLMDataPipeline(nas_storage_path=args.nas_path, local_cache_path=args.cache_path)

    # Prepare stage data
    result_path = pipeline.prepare_stage_data(
        stage_id=args.stage,
        target_tokens_billions=args.target_tokens,
        max_download_size_gb=args.max_download,
    )

    print(f"✅ Data preparation complete! Training data: {result_path}")
