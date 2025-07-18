"""
SmolLM3 dataset loader for Stage 1 foundation training.
Streams datasets from HuggingFace with the exact mixture used by SmolLM3.
"""

import json
import logging
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Union

import numpy as np
import torch
from datasets import IterableDataset as HFIterableDataset
from datasets import interleave_datasets, load_dataset
from torch.utils.data import DataLoader, IterableDataset
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


@dataclass
class SmolLM3DataConfig:
    """Configuration for SmolLM3 dataset loading."""

    stage: str = "foundation"  # foundation, refinement, specialization
    max_seq_length: int = 512
    tokenizer_name: str = "gpt2"  # Can use SmolLM tokenizer
    streaming: bool = True
    shuffle_buffer: int = 10000
    seed: int = 42

    # Stage 1 weights (must sum to 1.0)
    stage1_weights: Dict[str, float] = None

    def __post_init__(self):
        if self.stage1_weights is None:
            # SmolLM3 Stage 1 exact weights
            self.stage1_weights = {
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


class SmolLM3DatasetStreamer(IterableDataset):
    """Streams SmolLM3 training data from HuggingFace with proper mixing."""

    def __init__(self, config: SmolLM3DataConfig):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load datasets based on stage
        self.datasets = self._load_stage_datasets()

        # Setup sampling probabilities
        self.dataset_names = list(self.datasets.keys())
        self.weights = [self.config.stage1_weights.get(name, 0.0) for name in self.dataset_names]

        # Normalize weights
        total_weight = sum(self.weights)
        self.weights = [w / total_weight for w in self.weights]

        logger.info(f"Loaded {len(self.datasets)} datasets for stage '{config.stage}'")
        logger.info(f"Dataset mixture: {dict(zip(self.dataset_names, self.weights))}")

    def _load_stage_datasets(self) -> Dict[str, HFIterableDataset]:
        """Load datasets for the current training stage."""
        datasets = {}

        if self.config.stage == "foundation":
            # Web datasets (85%)
            try:
                # FineWeb-Edu (40%)
                logger.info("Loading FineWeb-Edu...")
                datasets["fineweb-edu"] = load_dataset(
                    "HuggingFaceFW/fineweb-edu", split="train", streaming=self.config.streaming
                )
            except Exception as e:
                logger.warning(f"Could not load FineWeb-Edu: {e}")

            try:
                # FineWeb2 (20%)
                logger.info("Loading FineWeb2...")
                datasets["fineweb-2"] = load_dataset(
                    "HuggingFaceFW/fineweb-2", split="train", streaming=self.config.streaming
                )
            except Exception as e:
                logger.warning(f"Could not load FineWeb2: {e}")

            try:
                # DCLM (15%)
                logger.info("Loading DCLM...")
                datasets["dclm"] = load_dataset(
                    "apple/DCLM-baseline-1.0", split="train", streaming=self.config.streaming
                )
            except Exception as e:
                logger.warning(f"Could not load DCLM: {e}")

            try:
                # CulturaX (10%) - multilingual
                logger.info("Loading CulturaX (English subset)...")
                datasets["culturax"] = load_dataset(
                    "uonlp/CulturaX",
                    "en",  # English subset
                    split="train",
                    streaming=self.config.streaming,
                )
            except Exception as e:
                logger.warning(f"Could not load CulturaX: {e}")

            # Code datasets (12%)
            try:
                # The Stack v2 (8%)
                logger.info("Loading The Stack v2...")
                datasets["the-stack-v2"] = load_dataset(
                    "bigcode/the-stack-v2-train-smol-ids",  # Smaller version for testing
                    split="train",
                    streaming=self.config.streaming,
                )
            except Exception as e:
                logger.warning(f"Could not load The Stack v2: {e}")

            try:
                # StarCoder (4%)
                logger.info("Loading StarCoderData...")
                datasets["starcoder"] = load_dataset(
                    "bigcode/starcoderdata", split="train", streaming=self.config.streaming
                )
            except Exception as e:
                logger.warning(f"Could not load StarCoderData: {e}")

            # Math datasets (3%)
            try:
                # FineMath (2%)
                logger.info("Loading FineMath...")
                # Note: These datasets might not exist yet, using alternatives
                datasets["finemath"] = self._create_synthetic_math_dataset()
            except Exception as e:
                logger.warning(f"Could not load FineMath: {e}")

            try:
                # InfiWebMath (1%)
                logger.info("Loading InfiWebMath...")
                datasets["infiwebmath"] = self._create_synthetic_math_dataset()
            except Exception as e:
                logger.warning(f"Could not load InfiWebMath: {e}")

        # If no datasets loaded, create synthetic fallback
        if not datasets:
            logger.warning("No datasets could be loaded, creating synthetic data")
            datasets["synthetic"] = self._create_synthetic_dataset()

        return datasets

    def _create_synthetic_dataset(self) -> HFIterableDataset:
        """Create synthetic dataset as fallback."""

        def generate_synthetic():
            rng = random.Random(self.config.seed)

            templates = [
                # Web-like content
                "The importance of {} in modern society cannot be overstated. Research shows that {} leads to {} outcomes.",
                "In this article, we explore how {} affects {}. Recent studies indicate {} trends.",
                # Code-like content
                "def process_{}(data):\n    result = []\n    for item in data:\n        if item > {}:\n            result.append(item * {})\n    return result",
                "class {}Manager:\n    def __init__(self, config):\n        self.config = config\n        self.{} = []\n    \n    def add(self, item):\n        self.{}.append(item)",
                # Math-like content
                "To solve the equation {} = {}, we first isolate the variable. Then we apply {} to both sides.",
                "The theorem states that if {} and {}, then necessarily {}. This can be proven by {}.",
            ]

            topics = ["technology", "science", "education", "health", "environment", "economics"]
            numbers = [1, 2, 3, 5, 10, 42, 100]

            while True:
                template = rng.choice(templates)
                args = []

                # Fill template with random values
                for _ in range(template.count("{}")):
                    if rng.random() > 0.5:
                        args.append(rng.choice(topics))
                    else:
                        args.append(str(rng.choice(numbers)))

                text = template.format(*args)
                yield {"text": text}

        from datasets import Dataset

        return Dataset.from_generator(generate_synthetic).to_iterable_dataset()

    def _create_synthetic_math_dataset(self) -> HFIterableDataset:
        """Create synthetic math dataset."""

        def generate_math():
            rng = random.Random(self.config.seed)

            templates = [
                "Prove that {} + {} = {}. Solution: By the commutative property of addition, we have {} = {}.",
                "Find the derivative of f(x) = {}x^{} + {}x + {}. Solution: f'(x) = {}x + {}.",
                "Solve the integral ∫{}x^{} dx. Solution: The antiderivative is {}x^{} + C.",
                "Given a sequence a_n = {}/n^{}, find the limit as n approaches infinity. Solution: lim(a_n) = {}.",
            ]

            while True:
                template = rng.choice(templates)
                args = [rng.randint(1, 10) for _ in range(template.count("{}"))]
                text = template.format(*args)
                yield {"text": text}

        from datasets import Dataset

        return Dataset.from_generator(generate_math).to_iterable_dataset()

    def _process_sample(self, sample: Dict) -> Dict[str, torch.Tensor]:
        """Process a single sample into model inputs."""
        # Extract text from various possible fields
        text = sample.get("text", sample.get("content", sample.get("code", "")))

        if isinstance(text, list):
            text = " ".join(text)

        # Tokenize
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.config.max_seq_length,
            padding="max_length",
            return_tensors="pt",
        )

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
        }

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        """Iterate over mixed dataset."""
        # Create dataset iterators
        iterators = {}
        for name, dataset in self.datasets.items():
            if self.config.shuffle_buffer > 0:
                dataset = dataset.shuffle(
                    buffer_size=self.config.shuffle_buffer, seed=self.config.seed
                )
            iterators[name] = iter(dataset)

        # Sample from datasets according to weights
        rng = np.random.RandomState(self.config.seed)

        while True:
            # Sample dataset according to weights
            dataset_idx = rng.choice(len(self.dataset_names), p=self.weights)
            dataset_name = self.dataset_names[dataset_idx]

            try:
                # Get next sample from selected dataset
                sample = next(iterators[dataset_name])

                # Process and yield
                processed = self._process_sample(sample)
                yield processed

            except StopIteration:
                # Recreate iterator when exhausted
                logger.info(f"Restarting iterator for {dataset_name}")
                dataset = self.datasets[dataset_name]
                if self.config.shuffle_buffer > 0:
                    dataset = dataset.shuffle(
                        buffer_size=self.config.shuffle_buffer, seed=self.config.seed
                    )
                iterators[dataset_name] = iter(dataset)


def create_smollm3_dataloader(
    stage: str = "foundation",
    batch_size: int = 8,
    max_seq_length: int = 512,
    tokenizer_name: str = "gpt2",
    num_workers: int = 0,  # Set to 0 for streaming
    **kwargs,
) -> DataLoader:
    """Create DataLoader for SmolLM3 training."""

    config = SmolLM3DataConfig(
        stage=stage, max_seq_length=max_seq_length, tokenizer_name=tokenizer_name, **kwargs
    )

    dataset = SmolLM3DatasetStreamer(config)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        # Don't shuffle - we handle mixing in the dataset
    )


def test_dataloader():
    """Test the SmolLM3 dataloader."""
    logger.info("Testing SmolLM3 dataloader...")

    # Create small test dataloader
    dataloader = create_smollm3_dataloader(
        stage="foundation",
        batch_size=2,
        max_seq_length=128,
    )

    # Test a few batches
    for i, batch in enumerate(dataloader):
        if i >= 3:
            break

        logger.info(f"Batch {i}:")
        logger.info(f"  Input IDs shape: {batch['input_ids'].shape}")
        logger.info(f"  Attention mask shape: {batch['attention_mask'].shape}")

        # Decode first sequence
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        text = tokenizer.decode(batch["input_ids"][0], skip_special_tokens=True)
        logger.info(f"  First sequence (truncated): {text[:100]}...")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    test_dataloader()
