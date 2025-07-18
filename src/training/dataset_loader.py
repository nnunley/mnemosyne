"""
Dataset loader for SEDD training with SmolLM3-inspired multi-stage approach.

Supports loading Exercism v2 dataset and other code datasets for staged training.
"""

import json
import logging
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


@dataclass
class DatasetConfig:
    """Configuration for dataset loading."""

    dataset_path: str
    dataset_type: str = "jsonl"  # jsonl, json, parquet
    max_length: int = 512
    tokenizer_name: str = "gpt2"
    shuffle: bool = True
    seed: int = 42

    # Multi-stage training
    stage: str = "foundation"  # foundation, refinement, specialization
    mixture_weights: Optional[Dict[str, float]] = None
    quality_filter: Optional[str] = None


class CodeDataset(Dataset):
    """PyTorch dataset for code training data."""

    def __init__(self, config: DatasetConfig):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name)

        # Add padding token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load data
        self.data = self._load_data()

        # Apply quality filtering if specified
        if config.quality_filter:
            self.data = self._apply_quality_filter(self.data)

        # Shuffle if requested
        if config.shuffle:
            random.seed(config.seed)
            random.shuffle(self.data)

        logger.info(f"Loaded {len(self.data)} samples from {config.dataset_path}")

    def _load_data(self) -> List[Dict]:
        """Load data from file."""
        data_path = Path(self.config.dataset_path)

        if not data_path.exists():
            raise FileNotFoundError(f"Dataset not found: {data_path}")

        data = []

        if self.config.dataset_type == "jsonl":
            with open(data_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        data.append(json.loads(line))

        elif self.config.dataset_type == "json":
            with open(data_path, "r", encoding="utf-8") as f:
                json_data = json.load(f)
                # Handle different JSON structures
                if isinstance(json_data, list):
                    data = json_data
                elif isinstance(json_data, dict) and "data" in json_data:
                    data = json_data["data"]
                else:
                    # Assume it's a dataset description, look for samples
                    logger.warning(f"Unexpected JSON structure in {data_path}")
                    data = []

        return data

    def _apply_quality_filter(self, data: List[Dict]) -> List[Dict]:
        """Apply quality filtering based on stage."""
        filtered = []

        for item in data:
            # Foundation stage: accept all
            if self.config.stage == "foundation":
                filtered.append(item)

            # Refinement stage: filter by quality indicators
            elif self.config.stage == "refinement":
                # Filter based on code quality heuristics
                content = item.get("content", item.get("text", ""))
                if self._is_high_quality_code(content):
                    filtered.append(item)

            # Specialization stage: only highest quality
            elif self.config.stage == "specialization":
                content = item.get("content", item.get("text", ""))
                if self._is_exceptional_code(content):
                    filtered.append(item)

        logger.info(f"Quality filter kept {len(filtered)}/{len(data)} samples")
        return filtered

    def _is_high_quality_code(self, content: str) -> bool:
        """Check if code meets quality standards for refinement stage."""
        # Basic quality checks
        if len(content) < 50 or len(content) > 5000:
            return False

        # Must have some structure
        if content.count("\n") < 3:
            return False

        # Avoid obvious bad patterns
        bad_patterns = ["TODO", "FIXME", "XXX", "HACK"]
        for pattern in bad_patterns:
            if pattern in content:
                return False

        return True

    def _is_exceptional_code(self, content: str) -> bool:
        """Check if code is exceptional quality for specialization stage."""
        # Must pass high quality check first
        if not self._is_high_quality_code(content):
            return False

        # Additional checks for exceptional code
        # Has documentation
        if '"""' not in content and "'''" not in content and "//" not in content:
            return False

        # Well-structured (has functions/classes)
        if "def " not in content and "class " not in content and "function " not in content:
            return False

        return True

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single training sample."""
        item = self.data[idx]

        # Extract text content
        text = item.get("content", item.get("text", item.get("code", "")))

        # Tokenize
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.config.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        # Add metadata
        result = {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
        }

        # Add language info if available
        if "language" in item:
            result["language"] = item["language"]

        return result


class MultiStageDataset(IterableDataset):
    """Multi-stage dataset that combines multiple data sources with mixture weights."""

    def __init__(
        self,
        datasets: Dict[str, Dataset],
        mixture_weights: Optional[Dict[str, float]] = None,
        seed: int = 42,
    ):
        self.datasets = datasets
        self.dataset_names = list(datasets.keys())

        # Default to equal weights if not specified
        if mixture_weights is None:
            mixture_weights = {name: 1.0 / len(datasets) for name in datasets}

        # Normalize weights
        total_weight = sum(mixture_weights.values())
        self.weights = {name: weight / total_weight for name, weight in mixture_weights.items()}

        # Convert to cumulative probabilities for sampling
        self.cumulative_probs = []
        cumsum = 0.0
        for name in self.dataset_names:
            cumsum += self.weights.get(name, 0.0)
            self.cumulative_probs.append(cumsum)

        self.rng = np.random.RandomState(seed)

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        """Iterate over mixed dataset."""
        # Create iterators for each dataset
        iterators = {
            name: iter(DataLoader(dataset, batch_size=1, shuffle=True))
            for name, dataset in self.datasets.items()
        }

        while True:
            # Sample which dataset to use
            r = self.rng.random()
            dataset_idx = 0
            for i, cumprob in enumerate(self.cumulative_probs):
                if r <= cumprob:
                    dataset_idx = i
                    break

            dataset_name = self.dataset_names[dataset_idx]

            try:
                # Get next item from selected dataset
                batch = next(iterators[dataset_name])
                # Remove batch dimension
                item = {k: v.squeeze(0) for k, v in batch.items()}
                yield item
            except StopIteration:
                # Recreate iterator when exhausted
                iterators[dataset_name] = iter(
                    DataLoader(self.datasets[dataset_name], batch_size=1, shuffle=True)
                )


def create_staged_datasets(
    base_path: str = "data",
    stage: str = "foundation",
    max_length: int = 512,
    tokenizer_name: str = "gpt2",
) -> Union[Dataset, MultiStageDataset]:
    """Create datasets for different training stages."""

    if stage == "foundation":
        # Stage 1: Use all available data
        config = DatasetConfig(
            dataset_path=os.path.join(base_path, "exercism_v2.json"),
            dataset_type="json",
            max_length=max_length,
            tokenizer_name=tokenizer_name,
            stage="foundation",
        )

        # Try to load Exercism dataset
        try:
            dataset = CodeDataset(config)
            logger.info(f"Loaded foundation dataset with {len(dataset)} samples")
            return dataset
        except Exception as e:
            logger.warning(f"Could not load Exercism dataset: {e}")

            # Fallback to creating synthetic data
            logger.info("Creating synthetic foundation dataset")
            from .synthetic_data import create_synthetic_code_dataset

            return create_synthetic_code_dataset(
                num_samples=10000, max_length=max_length, tokenizer_name=tokenizer_name
            )

    elif stage == "refinement":
        # Stage 2: Mix high-quality subsets
        datasets = {}

        # High-quality Exercism subset
        config = DatasetConfig(
            dataset_path=os.path.join(base_path, "exercism_v2.json"),
            dataset_type="json",
            max_length=max_length,
            tokenizer_name=tokenizer_name,
            stage="refinement",
            quality_filter="high",
        )

        try:
            datasets["exercism_hq"] = CodeDataset(config)
        except:
            pass

        # Add synthetic mathematical/algorithmic data
        from .synthetic_data import create_synthetic_math_dataset

        datasets["math"] = create_synthetic_math_dataset(
            num_samples=5000, max_length=max_length, tokenizer_name=tokenizer_name
        )

        # Create mixed dataset
        mixture_weights = {"exercism_hq": 0.6, "math": 0.4}

        return MultiStageDataset(datasets, mixture_weights)

    elif stage == "specialization":
        # Stage 3: Highest quality + task-specific synthetic data
        datasets = {}

        # Exceptional quality code only
        config = DatasetConfig(
            dataset_path=os.path.join(base_path, "exercism_v2.json"),
            dataset_type="json",
            max_length=max_length,
            tokenizer_name=tokenizer_name,
            stage="specialization",
            quality_filter="exceptional",
        )

        try:
            datasets["exercism_best"] = CodeDataset(config)
        except:
            pass

        # Add diffusion-specific synthetic data
        from .synthetic_data import create_diffusion_synthetic_dataset

        datasets["diffusion"] = create_diffusion_synthetic_dataset(
            num_samples=2000, max_length=max_length, tokenizer_name=tokenizer_name
        )

        # Create mixed dataset
        mixture_weights = {"exercism_best": 0.3, "diffusion": 0.7}

        return MultiStageDataset(datasets, mixture_weights)

    else:
        raise ValueError(f"Unknown stage: {stage}")


def create_dataloader(
    dataset: Union[Dataset, IterableDataset],
    batch_size: int = 8,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = True,
) -> DataLoader:
    """Create DataLoader with appropriate settings."""

    if isinstance(dataset, IterableDataset):
        # For iterable datasets
        return DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
        )
    else:
        # For map-style datasets
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
        )
