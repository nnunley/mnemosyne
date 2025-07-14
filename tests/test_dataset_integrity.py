#!/usr/bin/env python3
"""
Dataset Integrity Acceptance Tests

Validates that all datasets used in the project are correctly formatted
and contain the expected fields and data types.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest
import torch
from transformers import GPT2TokenizerFast

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.data.exercism_dataset import ExercismDataset


class TestExercismDatasetIntegrity:
    """Test suite for Exercism dataset integrity"""

    @pytest.fixture
    def dataset_path(self) -> str:
        """Path to Exercism dataset"""
        return "data/exercism_v2.json"

    @pytest.fixture
    def tokenizer(self) -> GPT2TokenizerFast:
        """GPT2 tokenizer for testing"""
        tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
        tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    def test_dataset_file_exists(self, dataset_path: str):
        """Test that dataset file exists"""
        assert os.path.exists(dataset_path), f"Dataset file not found: {dataset_path}"
        assert os.path.getsize(dataset_path) > 0, f"Dataset file is empty: {dataset_path}"

    def test_dataset_json_valid(self, dataset_path: str):
        """Test that dataset is valid JSON"""
        try:
            with open(dataset_path, "r") as f:
                data = json.load(f)
            assert isinstance(data, dict), "Dataset should be a dictionary"
        except json.JSONDecodeError as e:
            pytest.fail(f"Invalid JSON in dataset: {e}")

    def test_dataset_metadata(self, dataset_path: str):
        """Test dataset metadata fields"""
        with open(dataset_path, "r") as f:
            data = json.load(f)

        # Check required metadata fields
        required_fields = [
            "dataset_name",
            "description",
            "version",
            "license",
            "homepage",
            "repository",
            "features",
            "splits",
            "samples",
        ]

        for field in required_fields:
            assert field in data, f"Missing required field: {field}"

        # Validate version format
        assert data["version"] == "2.0.0", f"Unexpected version: {data['version']}"

        # Validate dataset name
        assert data["dataset_name"] == "exercism-programming-languages"

    def test_dataset_features(self, dataset_path: str):
        """Test dataset feature definitions"""
        with open(dataset_path, "r") as f:
            data = json.load(f)

        features = data.get("features", {})
        expected_features = [
            "language",
            "paradigm",
            "exercise_name",
            "file_path",
            "content",
            "file_extension",
            "category",
            "difficulty",
        ]

        for feature in expected_features:
            assert feature in features, f"Missing feature definition: {feature}"
            assert "type" in features[feature], f"Feature {feature} missing type"
            assert "description" in features[feature], f"Feature {feature} missing description"

    def test_dataset_splits(self, dataset_path: str):
        """Test dataset split information"""
        with open(dataset_path, "r") as f:
            data = json.load(f)

        splits = data.get("splits", {})
        expected_splits = ["train", "validation", "test"]

        for split in expected_splits:
            assert split in splits, f"Missing split: {split}"
            assert "num_examples" in splits[split], f"Split {split} missing num_examples"
            assert splits[split]["num_examples"] > 0, f"Split {split} has no examples"

        # Verify split counts add up
        total_in_splits = sum(splits[s]["num_examples"] for s in expected_splits)
        assert (
            total_in_splits == 11211
        ), f"Split counts don't match expected total: {total_in_splits}"

    def test_dataset_samples(self, dataset_path: str):
        """Test individual dataset samples"""
        with open(dataset_path, "r") as f:
            data = json.load(f)

        samples = data.get("samples", [])
        assert len(samples) > 0, "Dataset has no samples"
        assert len(samples) == 11211, f"Unexpected number of samples: {len(samples)}"

        # Test first 100 samples thoroughly
        for i, sample in enumerate(samples[:100]):
            # Check required fields
            required_fields = [
                "language",
                "paradigm",
                "exercise_name",
                "file_path",
                "content",
                "file_extension",
                "category",
                "difficulty",
            ]

            for field in required_fields:
                assert field in sample, f"Sample {i} missing field: {field}"
                assert sample[field] is not None, f"Sample {i} has None for field: {field}"

            # Validate content is non-empty
            assert len(sample["content"]) > 0, f"Sample {i} has empty content"

            # Validate language is supported
            supported_languages = [
                "c",
                "clojure",
                "cpp",
                "crystal",
                "csharp",
                "dart",
                "elixir",
                "erlang",
                "go",
                "haskell",
                "java",
                "javascript",
                "julia",
                "kotlin",
                "lua",
                "nim",
                "php",
                "prolog",
                "python",
                "r",
                "ruby",
                "rust",
                "scala",
                "swift",
                "typescript",
                "zig",
            ]
            assert (
                sample["language"] in supported_languages
            ), f"Sample {i} has unsupported language: {sample['language']}"

            # Validate difficulty
            assert sample["difficulty"] in [
                "easy",
                "medium",
                "hard",
            ], f"Sample {i} has invalid difficulty: {sample['difficulty']}"

    def test_exercism_dataset_loader(self, tokenizer):
        """Test ExercismDataset class functionality"""
        # Create dataset instance
        dataset = ExercismDataset(
            data_path="data/exercism_v2.json",
            tokenizer=tokenizer,
            max_length=512,
            languages=["python", "javascript", "rust", "go", "java"],
        )

        # Check dataset size
        assert len(dataset) > 0, "ExercismDataset is empty"
        assert len(dataset) <= 11211, "ExercismDataset has too many samples"

        # Test __getitem__ for first 10 samples
        for i in range(min(10, len(dataset))):
            sample = dataset[i]

            # Check returned format
            assert isinstance(sample, dict), f"Sample {i} is not a dict"
            assert "input_ids" in sample, f"Sample {i} missing input_ids"
            assert "attention_mask" in sample, f"Sample {i} missing attention_mask"

            # Check tensor shapes
            assert sample["input_ids"].shape == (
                512,
            ), f"Sample {i} input_ids has wrong shape: {sample['input_ids'].shape}"
            assert sample["attention_mask"].shape == (
                512,
            ), f"Sample {i} attention_mask has wrong shape: {sample['attention_mask'].shape}"

            # Check tensor types
            assert isinstance(sample["input_ids"], torch.Tensor)
            assert isinstance(sample["attention_mask"], torch.Tensor)

            # Verify no negative token IDs
            assert (sample["input_ids"] >= 0).all(), f"Sample {i} has negative token IDs"

    def test_dataset_language_filtering(self, tokenizer):
        """Test language filtering works correctly"""
        # Test with single language
        dataset_python = ExercismDataset(
            data_path="data/exercism_v2.json",
            tokenizer=tokenizer,
            max_length=512,
            languages=["python"],
        )

        # Check all samples are Python
        for i in range(min(10, len(dataset_python))):
            sample_data = dataset_python.samples[i]
            assert (
                sample_data["language"] == "python"
            ), f"Sample {i} is not Python: {sample_data['language']}"

        # Test with multiple languages
        dataset_multi = ExercismDataset(
            data_path="data/exercism_v2.json",
            tokenizer=tokenizer,
            max_length=512,
            languages=["python", "rust"],
        )

        # Check all samples are Python or Rust
        for i in range(min(10, len(dataset_multi))):
            sample_data = dataset_multi.samples[i]
            assert sample_data["language"] in [
                "python",
                "rust",
            ], f"Sample {i} has unexpected language: {sample_data['language']}"

    def test_dataset_tokenization(self, tokenizer):
        """Test that tokenization produces valid results"""
        dataset = ExercismDataset(
            data_path="data/exercism_v2.json",
            tokenizer=tokenizer,
            max_length=256,
            languages=["python"],
        )

        # Get a sample
        sample = dataset[0]
        input_ids = sample["input_ids"]

        # Decode and check it contains expected prefix
        decoded = tokenizer.decode(input_ids, skip_special_tokens=False)
        assert "# Language: python" in decoded, "Missing language prefix in tokenized output"
        assert "# Exercise:" in decoded, "Missing exercise prefix in tokenized output"

        # Check padding works correctly
        pad_token_id = tokenizer.pad_token_id
        if (input_ids == pad_token_id).any():
            # Find where padding starts
            first_pad_idx = (input_ids == pad_token_id).nonzero()[0].item()
            # All tokens after first pad should be pad tokens
            assert (
                input_ids[first_pad_idx:] == pad_token_id
            ).all(), "Inconsistent padding in tokenized output"


class TestDatasetStatistics:
    """Test dataset statistics and distribution"""

    def test_language_distribution(self):
        """Test language distribution in dataset"""
        with open("data/exercism_v2.json", "r") as f:
            data = json.load(f)

        samples = data.get("samples", [])

        # Count languages
        language_counts = {}
        for sample in samples:
            lang = sample["language"]
            language_counts[lang] = language_counts.get(lang, 0) + 1

        # Check we have all 26 languages
        assert len(language_counts) == 26, f"Expected 26 languages, found {len(language_counts)}"

        # Check each language has reasonable representation
        # Only check minimum - having "too many" samples is not a problem
        for lang, count in language_counts.items():
            assert (
                count >= 50
            ), f"Language {lang} has too few samples for meaningful training: {count}"

        print("\nLanguage distribution:")
        for lang, count in sorted(language_counts.items(), key=lambda x: -x[1]):
            print(f"  {lang}: {count} samples")

    def test_difficulty_distribution(self):
        """Test difficulty distribution in dataset"""
        with open("data/exercism_v2.json", "r") as f:
            data = json.load(f)

        samples = data.get("samples", [])

        # Count difficulties
        difficulty_counts = {"easy": 0, "medium": 0, "hard": 0}
        for sample in samples:
            diff = sample["difficulty"]
            difficulty_counts[diff] += 1

        total = sum(difficulty_counts.values())

        # Check that all difficulty levels are represented
        # Don't enforce specific percentages - natural variation is expected
        for difficulty in ["easy", "medium", "hard"]:
            assert difficulty_counts[difficulty] > 0, f"Missing {difficulty} samples"
            assert (
                difficulty_counts[difficulty] / total > 0.1
            ), f"Too few {difficulty} samples: {difficulty_counts[difficulty] / total:.2%}"

        print("\nDifficulty distribution:")
        for diff, count in difficulty_counts.items():
            print(f"  {diff}: {count} samples ({count/total:.1%})")

    def test_code_length_distribution(self):
        """Test code length distribution"""
        with open("data/exercism_v2.json", "r") as f:
            data = json.load(f)

        samples = data.get("samples", [])

        # Analyze code lengths
        lengths = [len(sample["content"]) for sample in samples]

        avg_length = sum(lengths) / len(lengths)
        min_length = min(lengths)
        max_length = max(lengths)

        # Only check for obviously problematic cases
        # Don't enforce upper bounds - some files can legitimately be very large
        assert min_length >= 10, f"Minimum code length too short: {min_length}"
        assert avg_length >= 50, f"Average code length suspiciously low: {avg_length:.0f}"

        # Warn about potential outliers but don't fail
        if max_length > 100000:
            print(f"\n⚠️  Warning: Maximum code length is very large ({max_length:,} chars)")
            print("    This might indicate generated code or data files")

        if avg_length > 5000:
            print(f"\n⚠️  Warning: High average code length ({avg_length:.0f} chars)")
            print("    Dataset may contain many large files")

        print(f"\nCode length statistics:")
        print(f"  Min: {min_length} chars")
        print(f"  Max: {max_length} chars")
        print(f"  Avg: {avg_length:.0f} chars")

        # Check length distribution by percentiles
        lengths_sorted = sorted(lengths)
        percentiles = [10, 25, 50, 75, 90, 95, 99]
        print(f"\nLength percentiles:")
        for p in percentiles:
            idx = int(len(lengths_sorted) * p / 100)
            print(f"  {p}th: {lengths_sorted[idx]} chars")


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v", "-s"])
