import torch

from src.training.dataset import CodeDataset


class TestCodeDataset:
    """Test cases for code dataset loading and preprocessing."""

    def test_init_with_defaults(self):
        """Test that CodeDataset initializes with reasonable defaults."""
        dataset = CodeDataset(max_samples=10)  # Use mock dataset for testing
        assert dataset.dataset_name == "code-search-net/code_search_net"
        assert dataset.language == "python"
        assert dataset.split == "train"
        assert dataset.max_length == 512

    def test_init_with_custom_params(self):
        """Test initialization with custom parameters."""
        dataset = CodeDataset(
            dataset_name="code-search-net/code_search_net",
            language="python",
            split="validation",
            max_length=256,
            max_samples=1000,
        )
        assert dataset.language == "python"
        assert dataset.split == "validation"
        assert dataset.max_length == 256
        assert dataset.max_samples == 1000

    def test_dataset_loads_successfully(self):
        """Test that dataset loads from HuggingFace."""
        dataset = CodeDataset(max_samples=100)  # Small sample for testing

        # Should have loaded data
        assert hasattr(dataset, "data")
        assert len(dataset.data) > 0
        assert len(dataset.data) <= 100

    def test_dataset_length(self):
        """Test that dataset returns correct length."""
        dataset = CodeDataset(max_samples=50)

        length = len(dataset)
        assert length == 50
        assert length == len(dataset.data)

    def test_dataset_getitem_shape(self):
        """Test that dataset returns correctly shaped items."""
        dataset = CodeDataset(max_samples=10, max_length=128)

        # Get first item
        item = dataset[0]

        # Should return dict with input_ids
        assert isinstance(item, dict)
        assert "input_ids" in item
        assert isinstance(item["input_ids"], torch.Tensor)
        assert item["input_ids"].shape[0] <= 128  # Should be <= max_length

    def test_dataset_getitem_content(self):
        """Test that dataset items contain valid token IDs."""
        dataset = CodeDataset(max_samples=5, max_length=64)

        item = dataset[0]
        input_ids = item["input_ids"]

        # All token IDs should be non-negative and within vocab
        assert torch.all(input_ids >= 0)
        assert torch.all(input_ids < dataset.tokenizer.vocab_size)

    def test_tokenizer_exists(self):
        """Test that dataset has a tokenizer."""
        dataset = CodeDataset(max_samples=5)

        assert hasattr(dataset, "tokenizer")
        assert hasattr(dataset.tokenizer, "vocab_size")
        assert hasattr(dataset.tokenizer, "encode")

    def test_preprocessing_function(self):
        """Test that preprocessing function works correctly."""
        dataset = CodeDataset(max_samples=5, max_length=64)

        # Test with sample text
        sample_code = "def hello():\n    print('hello world')"
        processed = dataset._preprocess_function({"whole_func_string": sample_code})

        assert "input_ids" in processed
        assert isinstance(processed["input_ids"], list)
        assert len(processed["input_ids"]) <= 64

    def test_different_languages_supported(self):
        """Test that different programming languages are supported."""
        # Test Python (default)
        python_dataset = CodeDataset(language="python", max_samples=5)
        assert len(python_dataset) > 0

        # Test JavaScript
        js_dataset = CodeDataset(language="javascript", max_samples=5)
        assert len(js_dataset) > 0

    def test_different_splits_supported(self):
        """Test that different data splits are supported."""
        # Test train split (default)
        train_dataset = CodeDataset(split="train", max_samples=10)
        assert len(train_dataset) > 0

        # Test validation split
        valid_dataset = CodeDataset(split="validation", max_samples=10)
        assert len(valid_dataset) > 0

    def test_dataloader_compatibility(self):
        """Test that dataset works with PyTorch DataLoader."""
        from torch.utils.data import DataLoader

        dataset = CodeDataset(max_samples=10, max_length=64)
        dataloader = DataLoader(dataset, batch_size=2, shuffle=False)

        # Should be able to iterate
        batch = next(iter(dataloader))

        assert isinstance(batch, dict)
        assert "input_ids" in batch
        assert batch["input_ids"].shape[0] == 2  # batch_size
        assert batch["input_ids"].shape[1] <= 64  # max_length

    def test_memory_efficiency_large_dataset(self):
        """Test that dataset handles larger samples efficiently."""
        # This should not load everything into memory at once
        dataset = CodeDataset(max_samples=1000, max_length=128)

        # Check that we can get items without memory issues
        item_0 = dataset[0]
        item_500 = dataset[500]
        item_999 = dataset[999]

        # All should be valid
        for item in [item_0, item_500, item_999]:
            assert isinstance(item, dict)
            assert "input_ids" in item
            assert isinstance(item["input_ids"], torch.Tensor)


class TestCodeDatasetIntegration:
    """Integration tests for CodeDataset with Mercury model."""

    def test_dataset_compatible_with_mercury_model(self):
        """Test that dataset output is compatible with Mercury model."""
        from src.models.mercury import MercuryModel

        # Create small dataset
        dataset = CodeDataset(max_samples=5, max_length=64)

        # Create small model
        model = MercuryModel(
            vocab_size=dataset.tokenizer.vocab_size,
            d_model=64,
            num_layers=2,
            timesteps=10,
        )

        # Get batch of data
        from torch.utils.data import DataLoader

        dataloader = DataLoader(dataset, batch_size=2, shuffle=False)
        batch = next(iter(dataloader))

        # Should be able to run training step
        input_ids = batch["input_ids"]
        loss = model.training_step(input_ids)

        assert isinstance(loss, torch.Tensor)
        assert loss.item() > 0

    def test_tokenizer_vocab_size_reasonable(self):
        """Test that tokenizer has reasonable vocab size."""
        dataset = CodeDataset(max_samples=5)

        vocab_size = dataset.tokenizer.vocab_size

        # Should be reasonable size (not too small, not too large for our model)
        assert vocab_size >= 1000  # At least 1K tokens
        assert vocab_size <= 100000  # Not more than 100K for our small model

    def test_sequence_lengths_distribution(self):
        """Test that sequence lengths are reasonable."""
        dataset = CodeDataset(max_samples=20, max_length=128)

        lengths = []
        for i in range(len(dataset)):
            item = dataset[i]
            lengths.append(len(item["input_ids"]))

        # Check distribution
        avg_length = sum(lengths) / len(lengths)
        max_length = max(lengths)
        min_length = min(lengths)

        assert min_length > 0  # No empty sequences
        assert max_length <= 128  # Respects max_length
        assert avg_length > 10  # Reasonable average length for code
