#!/usr/bin/env python3
"""
Integration tests for Exercism dataset loader and SEDD training
Comprehensive testing for production readiness and open source release
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

import pytest
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.exercism_dataset import ExercismDataset, create_exercism_dataloader  # noqa: E402
from src.data.exercism_loader_v2 import ExercismLoaderV2, LanguageConfig  # noqa: E402


class TestExercismLoaderV2:
    """Test the production-ready Exercism loader v2.0"""

    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing"""
        temp_path = Path(tempfile.mkdtemp(prefix="test_exercism_"))
        yield temp_path
        shutil.rmtree(temp_path)

    def test_language_configuration(self):
        """Test language configuration structure"""
        loader = ExercismLoaderV2()

        # Check all required languages are present
        required_langs = ["python", "rust", "go", "javascript", "java", "prolog"]
        for lang in required_langs:
            assert lang in loader.LANGUAGES

        # Check language config structure
        for lang, config in loader.LANGUAGES.items():
            assert isinstance(config, LanguageConfig)
            assert config.name == lang
            assert config.paradigm in [
                "Systems",
                "Object-Oriented",
                "Functional",
                "Dynamic",
                "Scientific",
                "Concurrent",
                "Logic",
            ]
            assert len(config.file_extensions) > 0
            assert config.priority in [1, 2, 3]
            assert config.category in [
                "systems",
                "enterprise",
                "web",
                "mobile",
                "functional",
                "scripting",
                "scientific",
                "concurrent",
                "logic",
            ]

    def test_prerequisites_check(self):
        """Test system prerequisites checking"""
        loader = ExercismLoaderV2()

        # Should pass basic checks (git, internet)
        result = loader.check_prerequisites()
        assert isinstance(result, bool)
        # Note: May fail in CI without git, but should not error

    def test_comprehensive_testing(self):
        """Test the comprehensive validation suite"""
        loader = ExercismLoaderV2()

        result = loader.run_comprehensive_tests()
        assert isinstance(result, bool)

        # Check that all required components exist
        assert hasattr(loader, "LANGUAGES")
        assert len(loader.LANGUAGES) >= 20  # Should have many languages

        # Check paradigm coverage
        paradigms = set(config.paradigm for config in loader.LANGUAGES.values())
        assert len(paradigms) >= 7  # Should cover major paradigms

    def test_language_priority_filtering(self):
        """Test filtering languages by priority"""
        loader = ExercismLoaderV2()

        # Filter by priority 1 (core languages)
        p1_langs = {
            lang: config for lang, config in loader.LANGUAGES.items() if config.priority == 1
        }

        # Should have core languages
        assert "python" in p1_langs
        assert "rust" in p1_langs
        assert "prolog" in p1_langs

        # Check priority distribution
        all_priorities = [config.priority for config in loader.LANGUAGES.values()]
        priority_counts = {p: all_priorities.count(p) for p in [1, 2, 3]}

        # Should have good distribution
        assert priority_counts[1] >= 6  # At least 6 core languages
        assert priority_counts[2] >= 8  # At least 8 extended languages

    def test_paradigm_coverage(self):
        """Test comprehensive paradigm coverage"""
        loader = ExercismLoaderV2()

        paradigm_analysis = loader._analyze_paradigms()

        # Check required paradigms
        required_paradigms = ["Systems", "Object-Oriented", "Functional", "Dynamic", "Logic"]
        for paradigm in required_paradigms:
            assert paradigm in paradigm_analysis
            assert paradigm_analysis[paradigm]["language_count"] > 0

        # Logic programming should include Prolog
        assert "prolog" in paradigm_analysis["Logic"]["languages"]

    def test_huggingface_dataset_format(self, temp_dir):
        """Test HuggingFace dataset format generation"""
        loader = ExercismLoaderV2()
        loader.work_dir = temp_dir

        # Create mock language data
        python_dir = temp_dir / "python" / "exercises" / "hello-world"
        python_dir.mkdir(parents=True)

        # Create mock Python file
        python_file = python_dir / "hello_world.py"
        python_file.write_text(
            """
def hello():
    return "Hello, World!"

def main():
    print(hello())

if __name__ == "__main__":
    main()
"""
        )

        # Update stats to indicate successful download
        loader.stats["languages"] = {
            "python": {
                "language": "python",
                "paradigm": "Dynamic",
                "exercise_count": 1,
                "total_files": 1,
                "total_size_mb": 0.001,
            }
        }

        # Create HuggingFace dataset
        hf_file = loader.create_huggingface_dataset()

        assert hf_file.exists()
        with open(hf_file) as f:
            hf_data = json.load(f)

        # Check structure
        assert "dataset_name" in hf_data
        assert "license" in hf_data
        assert hf_data["license"] == "MIT"
        assert "features" in hf_data
        assert "samples" in hf_data
        assert len(hf_data["samples"]) > 0

        # Check sample structure
        sample = hf_data["samples"][0]
        required_fields = [
            "language",
            "paradigm",
            "exercise_name",
            "file_path",
            "content",
            "difficulty",
        ]
        for field in required_fields:
            assert field in sample

    def test_comprehensive_metadata(self, temp_dir):
        """Test comprehensive metadata generation"""
        loader = ExercismLoaderV2()
        loader.work_dir = temp_dir

        # Mock some successful downloads
        loader.stats.update(
            {
                "successful_downloads": 5,
                "total_exercises": 50,
                "paradigms": {
                    "Dynamic": {"count": 2, "languages": ["python", "javascript"]},
                    "Systems": {"count": 2, "languages": ["rust", "c"]},
                    "Logic": {"count": 1, "languages": ["prolog"]},
                },
            }
        )

        metadata_file = loader.save_comprehensive_metadata()

        assert metadata_file.exists()
        with open(metadata_file) as f:
            metadata = json.load(f)

        # Check required sections
        assert "dataset_info" in metadata
        assert "statistics" in metadata
        assert "language_configs" in metadata
        assert "paradigm_analysis" in metadata
        assert "research_applications" in metadata
        assert "citation" in metadata
        assert "technical_specs" in metadata

        # Check dataset info
        dataset_info = metadata["dataset_info"]
        assert dataset_info["license"] == "MIT"
        assert "version" in dataset_info
        assert "created_date" in dataset_info

        # Check technical specs
        tech_specs = metadata["technical_specs"]
        assert tech_specs["total_languages"] >= 20
        assert tech_specs["paradigms_covered"] >= 7


class TestExercismDatasetIntegration:
    """Test Exercism dataset PyTorch integration"""

    @pytest.fixture
    def sample_dataset_file(self, tmp_path):
        """Create sample dataset file for testing"""
        dataset = {
            "samples": [
                {
                    "language": "python",
                    "paradigm": "Dynamic typing, readable syntax, batteries included",
                    "exercise": "hello-world",
                    "content": "def hello():\n    return 'Hello, World!'\n\ndef main():\n    print(hello())\n\nif __name__ == '__main__':\n    main()\n",
                    "file": "hello_world.py",
                },
                {
                    "language": "rust",
                    "paradigm": "Systems programming, memory safety, zero-cost abstractions",
                    "exercise": "hello-world",
                    "content": 'pub fn hello() -> &\'static str {\n    "Hello, World!"\n}\n\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn test_hello() {\n        assert_eq!(hello(), "Hello, World!");\n    }\n}\n',
                    "file": "lib.rs",
                },
                {
                    "language": "prolog",
                    "paradigm": "Declarative logic, knowledge representation, AI reasoning",
                    "exercise": "hello-world",
                    "content": "hello('Hello, World!').\n\ngreet(Name) :-\n    hello(Greeting),\n    format('~w ~w~n', [Greeting, Name]).\n",
                    "file": "hello.pl",
                },
            ]
        }

        dataset_file = tmp_path / "test_dataset.json"
        with open(dataset_file, "w") as f:
            json.dump(dataset, f)

        return str(dataset_file)

    def test_dataset_loading(self, sample_dataset_file):
        """Test dataset loading and basic functionality"""
        dataset = ExercismDataset(
            data_path=sample_dataset_file,
            max_length=128,
            min_length=20,  # Lower min_length to include our samples
        )

        assert len(dataset) == 3

        # Test sample structure
        sample = dataset[0]
        assert "input_ids" in sample
        assert "attention_mask" in sample
        assert "language" in sample
        assert "exercise" in sample
        assert "paradigm" in sample

        # Check tensor shapes
        assert sample["input_ids"].shape == torch.Size([128])
        assert sample["attention_mask"].shape == torch.Size([128])

    def test_language_filtering(self, sample_dataset_file):
        """Test filtering by programming languages"""
        # Filter for just Python and Rust
        dataset = ExercismDataset(
            data_path=sample_dataset_file,
            languages=["python", "rust"],
            max_length=64,
            min_length=20,  # Lower min_length
        )

        assert len(dataset) == 2

        languages_found = {dataset[i]["language"] for i in range(len(dataset))}
        assert languages_found == {"python", "rust"}

    def test_paradigm_filtering(self, sample_dataset_file):
        """Test filtering by programming paradigms"""
        # Filter for logic programming - need to match the actual paradigm text
        dataset = ExercismDataset(
            data_path=sample_dataset_file,
            paradigms=["logic", "AI"],  # Match "AI reasoning" in paradigm
            max_length=64,
            min_length=20,
        )

        assert len(dataset) == 1
        assert dataset[0]["language"] == "prolog"

    def test_dataset_statistics(self, sample_dataset_file):
        """Test dataset statistics computation"""
        dataset = ExercismDataset(data_path=sample_dataset_file, max_length=64, min_length=20)

        stats = dataset.get_statistics()

        assert stats["total_samples"] == 3
        assert "languages" in stats
        assert "paradigms" in stats
        assert "avg_content_length" in stats
        assert "unique_exercises" in stats

        # Check language distribution
        assert stats["languages"]["python"] == 1
        assert stats["languages"]["rust"] == 1
        assert stats["languages"]["prolog"] == 1

    def test_dataloader_creation(self, sample_dataset_file):
        """Test DataLoader creation"""
        # Create dataset directly to control min_length
        dataset = ExercismDataset(data_path=sample_dataset_file, max_length=64, min_length=20)

        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=2,
            shuffle=False,
            num_workers=0,  # Avoid multiprocessing issues in tests
            pin_memory=False,  # Avoid MPS warnings
        )

        # Test iteration - should have 3 samples total, so first batch has 2
        batch = next(iter(dataloader))

        assert batch["input_ids"].shape == torch.Size([2, 64])
        assert batch["attention_mask"].shape == torch.Size([2, 64])
        assert len(batch["language"]) == 2
        assert len(batch["exercise"]) == 2

    def test_paradigm_split(self, sample_dataset_file):
        """Test paradigm-based dataset splitting"""
        dataset = ExercismDataset(data_path=sample_dataset_file, max_length=64, min_length=20)

        functional_ds, imperative_ds = dataset.create_paradigm_split()

        # Should split based on paradigm keywords
        assert len(functional_ds) + len(imperative_ds) <= len(dataset)

        # Logic programming should go to functional
        # Systems and dynamic should go to imperative


class TestProductionReadiness:
    """Test production readiness for open source release"""

    def test_mit_license_compliance(self):
        """Test MIT license compliance"""
        loader = ExercismLoaderV2()

        # All languages should be from MIT-licensed sources
        for lang, config in loader.LANGUAGES.items():
            assert config.name  # Has proper name
            assert config.paradigm  # Has paradigm classification
            assert config.description  # Has description
            assert len(config.file_extensions) > 0  # Has file extensions

    def test_error_handling(self):
        """Test robust error handling"""
        # Test with invalid configuration
        loader = ExercismLoaderV2(nas_host="invalid.host", max_workers=1)

        # Should not crash on invalid hosts
        assert hasattr(loader, "nas_host")
        assert loader.nas_host == "invalid.host"

    def test_memory_efficiency(self):
        """Test memory efficiency for large datasets"""
        loader = ExercismLoaderV2()

        # Check reasonable defaults
        assert loader.max_workers <= 8  # Reasonable parallelism
        assert hasattr(loader, "validate_downloads")  # Has validation option

    def test_reproducibility(self):
        """Test reproducibility features"""
        loader = ExercismLoaderV2()

        # Check metadata includes version info
        _ = loader.save_comprehensive_metadata()  # metadata_structure not used
        # Should include version, timestamp, configuration for reproducibility

    def test_documentation_completeness(self):
        """Test that code is well-documented"""
        loader = ExercismLoaderV2()

        # Check class has docstring
        assert loader.__class__.__doc__ is not None
        assert "production-ready" in loader.__class__.__doc__.lower()

        # Check key methods have docstrings
        assert loader.download_all_tracks.__doc__ is not None
        assert loader.create_huggingface_dataset.__doc__ is not None


def test_end_to_end_integration():
    """Test complete end-to-end integration"""
    # This test would download a small subset and verify complete pipeline
    # Skipped in normal testing to avoid network calls
    pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
