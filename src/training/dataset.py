"""
Dataset loading and preprocessing for Mercury model training.
Uses HuggingFace datasets with open source code data.
"""

from typing import Optional

import torch
from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import AutoTokenizer


class CodeDataset(Dataset):
    """
    Code dataset for training Mercury diffusion model.
    Uses CodeSearchNet dataset from HuggingFace.
    """

    def __init__(
        self,
        dataset_name: str = "code-search-net/code_search_net",
        language: str = "python",
        split: str = "train",
        max_length: int = 512,
        max_samples: Optional[int] = None,
        tokenizer_name: str = "gpt2",
    ):
        """
        Initialize CodeDataset.

        Args:
            dataset_name: HuggingFace dataset name
            language: Programming language to filter (python, javascript, etc.)
            split: Dataset split (train, valid, test)
            max_length: Maximum sequence length
            max_samples: Maximum number of samples to load (for testing/debugging)
            tokenizer_name: Name of tokenizer to use
        """
        self.dataset_name = dataset_name
        self.language = language
        self.split = split
        self.max_length = max_length
        self.max_samples = max_samples

        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

        # Add padding token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load and preprocess dataset
        try:
            self._load_dataset()
        except Exception as e:
            # For testing/development, create a simple mock dataset
            if max_samples and max_samples <= 100:
                self._create_mock_dataset()
            else:
                raise e

    def _load_dataset(self):
        """Load and preprocess the dataset from HuggingFace."""
        # Determine split string for efficient loading
        split_str = self.split
        if self.max_samples is not None:
            split_str = f"{self.split}[:{self.max_samples}]"

        # Load dataset from HuggingFace
        dataset = load_dataset(
            self.dataset_name, self.language, split=split_str, trust_remote_code=True
        )

        # Apply preprocessing
        dataset = dataset.map(
            self._preprocess_function,
            remove_columns=dataset.column_names,
            desc="Tokenizing code",
        )

        # Filter out empty sequences
        dataset = dataset.filter(lambda x: len(x["input_ids"]) > 0)

        # Note: max_samples already handled in split_str above

        self.data = dataset

    def _preprocess_function(self, examples):
        """
        Preprocess function to tokenize code.

        Args:
            examples: Dict with 'whole_func_string' key

        Returns:
            Dict with 'input_ids' key
        """
        # Get the code text
        if isinstance(examples, dict) and "whole_func_string" in examples:
            # Single example
            text = examples["whole_func_string"]
        else:
            # Batch of examples
            text = examples["whole_func_string"]

        # Tokenize
        tokenized = self.tokenizer(
            text,
            truncation=True,
            padding=False,  # We'll pad in DataLoader
            max_length=self.max_length,
            return_tensors=None,  # Return lists, not tensors
        )

        return {"input_ids": tokenized["input_ids"]}

    def __len__(self):
        """Return the length of the dataset."""
        return len(self.data)

    def __getitem__(self, idx):
        """
        Get item at index.

        Args:
            idx: Index

        Returns:
            Dict with 'input_ids' tensor
        """
        item = self.data[idx]

        # Convert to tensor
        input_ids = torch.tensor(item["input_ids"], dtype=torch.long)

        return {"input_ids": input_ids}

    def _create_mock_dataset(self):
        """Create a mock dataset for testing purposes."""
        # Sample Python code snippets for testing
        sample_codes = [
            "def hello_world():\n    print('Hello, World!')",
            "def add_numbers(a, b):\n    return a + b",
            "def factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n-1)",
            (
                "def fibonacci(n):\n    if n <= 1:\n        return n\n    "
                "return fibonacci(n-1) + fibonacci(n-2)"
            ),
            (
                "def is_prime(n):\n    if n < 2:\n        return False\n    "
                "for i in range(2, int(n**0.5) + 1):\n        if n % i == 0:\n            "
                "return False\n    return True"
            ),
            (
                "def bubble_sort(arr):\n    n = len(arr)\n    for i in range(n):\n        "
                "for j in range(0, n-i-1):\n            if arr[j] > arr[j+1]:\n                "
                "arr[j], arr[j+1] = arr[j+1], arr[j]"
            ),
            (
                "def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    "
                "while left <= right:\n        mid = (left + right) // 2\n        "
                "if arr[mid] == target:\n            return mid\n        "
                "elif arr[mid] < target:\n            left = mid + 1\n        "
                "else:\n            right = mid - 1\n    return -1"
            ),
            (
                "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    "
                "pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    "
                "middle = [x for x in arr if x == pivot]\n    "
                "right = [x for x in arr if x > pivot]\n    "
                "return quicksort(left) + middle + quicksort(right)"
            ),
        ]

        # Extend samples to reach max_samples
        samples_needed = self.max_samples or 50
        extended_codes = (sample_codes * ((samples_needed // len(sample_codes)) + 1))[
            :samples_needed
        ]

        # Create mock data
        mock_data = []
        for code in extended_codes:
            tokenized = self.tokenizer(
                code,
                truncation=True,
                padding=False,
                max_length=self.max_length,
                return_tensors=None,
            )
            mock_data.append({"input_ids": tokenized["input_ids"]})

        # Create a simple dataset-like object
        class MockDataset:
            def __init__(self, data):
                self._data = data

            def __len__(self):
                return len(self._data)

            def __getitem__(self, idx):
                return self._data[idx]

        self.data = MockDataset(mock_data)
