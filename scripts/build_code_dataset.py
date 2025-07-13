#!/usr/bin/env python3
"""
Build enhanced multilingual code dataset with cross-language translations.
Uses Ray for distributed processing across language families.
"""

import hashlib
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import ray
import requests
import yaml
from ray import serve
from tqdm import tqdm

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class CodeExample:
    """Represents a single code example with translations and documentation."""

    id: str
    source_language: str
    source_code: str
    target_translations: Dict[str, str] = field(default_factory=dict)
    documentation: Dict[str, str] = field(default_factory=dict)  # natural_lang -> doc
    problem_context: Optional[str] = None
    difficulty: str = "intermediate"  # beginner, intermediate, advanced
    paradigm: str = "imperative"  # imperative, functional, logic, etc.
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "source_language": self.source_language,
            "source_code": self.source_code,
            "translations": self.target_translations,
            "documentation": self.documentation,
            "problem_context": self.problem_context,
            "difficulty": self.difficulty,
            "paradigm": self.paradigm,
            "tags": self.tags,
        }


@dataclass
class LanguageFamily:
    """Groups related programming languages."""

    name: str
    languages: List[str]
    paradigm: str


# Define language families
LANGUAGE_FAMILIES = [
    LanguageFamily("imperative", ["python", "java", "go", "c", "cpp", "rust"], "imperative"),
    LanguageFamily(
        "functional", ["haskell", "clojure", "elixir", "scala", "ocaml", "fsharp"], "functional"
    ),
    LanguageFamily("web", ["javascript", "typescript", "php", "ruby"], "multi-paradigm"),
    LanguageFamily("mobile", ["swift", "kotlin", "dart", "objc"], "object-oriented"),
    LanguageFamily("scientific", ["julia", "r", "matlab", "fortran"], "array-based"),
    LanguageFamily("systems", ["rust", "c", "cpp", "zig", "nim"], "systems"),
]

# Natural language mappings
NATURAL_LANGUAGES = {
    "en": "English",
    "zh": "Chinese",
    "ja": "Japanese",
    "es": "Spanish",
    "pt": "Portuguese",
    "fr": "French",
    "de": "German",
    "ru": "Russian",
}

# High-value translation pairs
TRANSLATION_PAIRS = [
    # Same paradigm translations
    ("python", "javascript"),
    ("python", "go"),
    ("python", "rust"),
    ("javascript", "typescript"),
    ("java", "kotlin"),
    ("c", "cpp"),
    ("c", "rust"),
    # Cross-paradigm translations
    ("python", "haskell"),
    ("java", "clojure"),
    ("javascript", "elixir"),
    ("cpp", "rust"),
    # System to application
    ("c", "python"),
    ("rust", "javascript"),
    ("cpp", "java"),
]


@ray.remote
class LanguageFamilyProcessor:
    """Ray actor for processing a specific language family."""

    def __init__(self, family: LanguageFamily):
        self.family = family
        self.examples: List[CodeExample] = []

    def process_learn_x_in_y(self, base_path: Path) -> List[CodeExample]:
        """Extract code examples from Learn X in Y Minutes."""
        examples = []

        for lang in self.family.languages:
            # Process main language file
            lang_file = base_path / f"{lang}.html.markdown"
            if lang_file.exists():
                examples.extend(self._parse_learn_x_file(lang_file, lang))

            # Process translations
            for nat_lang in NATURAL_LANGUAGES:
                trans_file = base_path / f"{nat_lang}-{lang}.html.markdown"
                if trans_file.exists():
                    examples.extend(self._parse_learn_x_file(trans_file, lang, nat_lang))

        return examples

    def process_rosetta_code(self, tasks_data: Dict) -> List[CodeExample]:
        """Extract code examples from Rosetta Code data."""
        examples = []

        for task_name, implementations in tasks_data.items():
            for lang in self.family.languages:
                if lang in implementations:
                    example = CodeExample(
                        id=self._generate_id(task_name, lang),
                        source_language=lang,
                        source_code=implementations[lang],
                        problem_context=task_name,
                        paradigm=self.family.paradigm,
                        tags=["algorithm", "rosetta_code"],
                    )

                    # Add translations from same task
                    for target_lang, target_code in implementations.items():
                        if target_lang != lang and target_lang in [
                            l for f in LANGUAGE_FAMILIES for l in f.languages
                        ]:
                            example.target_translations[target_lang] = target_code

                    examples.append(example)

        return examples

    def _parse_learn_x_file(
        self, file_path: Path, language: str, nat_lang: str = "en"
    ) -> List[CodeExample]:
        """Parse a Learn X in Y markdown file."""
        examples = []

        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Extract code blocks with their descriptions
        # This is a simplified parser - real implementation would be more robust
        code_blocks = self._extract_code_blocks(content)

        for i, (code, description) in enumerate(code_blocks):
            example = CodeExample(
                id=self._generate_id(f"learn_x_{language}", str(i)),
                source_language=language,
                source_code=code,
                documentation={nat_lang: description},
                paradigm=self.family.paradigm,
                difficulty="beginner",
                tags=["tutorial", "learn_x_in_y"],
            )
            examples.append(example)

        return examples

    def _extract_code_blocks(self, content: str) -> List[Tuple[str, str]]:
        """Extract code blocks and their descriptions from markdown."""
        blocks = []
        lines = content.split("\n")

        i = 0
        while i < len(lines):
            if lines[i].startswith("```"):
                # Found code block
                code_lines = []
                i += 1
                while i < len(lines) and not lines[i].startswith("```"):
                    code_lines.append(lines[i])
                    i += 1

                code = "\n".join(code_lines)

                # Look for description in previous lines
                desc_lines = []
                j = i - len(code_lines) - 2
                while j >= 0 and not lines[j].startswith("#"):
                    if lines[j].strip():
                        desc_lines.insert(0, lines[j])
                    j -= 1
                    if len(desc_lines) >= 3:  # Limit description length
                        break

                description = " ".join(desc_lines)
                if code.strip():
                    blocks.append((code, description))

            i += 1

        return blocks

    def _generate_id(self, *parts: str) -> str:
        """Generate a unique ID for an example."""
        content = "_".join(parts)
        return hashlib.md5(content.encode()).hexdigest()[:16]

    def get_examples(self) -> List[CodeExample]:
        """Return all processed examples."""
        return self.examples


@ray.remote
class TranslationPairGenerator:
    """Generate high-quality translation pairs between languages."""

    def generate_pairs(self, examples_by_lang: Dict[str, List[CodeExample]]) -> List[CodeExample]:
        """Generate translation pairs from existing examples."""
        translation_examples = []

        for source_lang, target_lang in TRANSLATION_PAIRS:
            if source_lang in examples_by_lang and target_lang in examples_by_lang:
                # Find matching examples based on problem context
                source_examples = {
                    e.problem_context: e for e in examples_by_lang[source_lang] if e.problem_context
                }
                target_examples = {
                    e.problem_context: e for e in examples_by_lang[target_lang] if e.problem_context
                }

                # Create translation pairs
                for context in set(source_examples.keys()) & set(target_examples.keys()):
                    source = source_examples[context]
                    target = target_examples[context]

                    # Add translation to source example
                    source.target_translations[target_lang] = target.source_code

                    # Merge documentation
                    for lang, doc in target.documentation.items():
                        if lang not in source.documentation:
                            source.documentation[lang] = doc

                    translation_examples.append(source)

        return translation_examples


class CodeDatasetBuilder:
    """Main class for building the enhanced code dataset."""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize Ray
        if not ray.is_initialized():
            ray.init()

    def build_dataset(
        self, learn_x_path: Path, rosetta_path: Path, existing_dataset_path: Path
    ) -> None:
        """Build the complete enhanced dataset."""

        logger.info("Starting dataset build process...")

        # Step 1: Process each language family in parallel
        processors = []
        for family in LANGUAGE_FAMILIES:
            processor = LanguageFamilyProcessor.remote(family)
            processors.append(processor)

        # Step 2: Process Learn X in Y
        logger.info("Processing Learn X in Y Minutes...")
        learn_x_futures = []
        for processor in processors:
            future = processor.process_learn_x_in_y.remote(learn_x_path)
            learn_x_futures.append(future)

        learn_x_results = ray.get(learn_x_futures)

        # Step 3: Process Rosetta Code
        logger.info("Processing Rosetta Code...")
        rosetta_data = self._load_rosetta_data(rosetta_path)
        rosetta_futures = []
        for processor in processors:
            future = processor.process_rosetta_code.remote(rosetta_data)
            rosetta_futures.append(future)

        rosetta_results = ray.get(rosetta_futures)

        # Step 4: Combine all examples
        all_examples = []
        examples_by_lang = {}

        for learn_x, rosetta in zip(learn_x_results, rosetta_results):
            for example in learn_x + rosetta:
                all_examples.append(example)
                if example.source_language not in examples_by_lang:
                    examples_by_lang[example.source_language] = []
                examples_by_lang[example.source_language].append(example)

        # Step 5: Generate translation pairs
        logger.info("Generating translation pairs...")
        pair_generator = TranslationPairGenerator.remote()
        translation_pairs = ray.get(pair_generator.generate_pairs.remote(examples_by_lang))
        all_examples.extend(translation_pairs)

        # Step 6: Process existing Python dataset
        logger.info("Processing existing Python dataset...")
        python_examples = self._process_existing_dataset(existing_dataset_path)
        all_examples.extend(python_examples)

        # Step 7: Balance and save dataset
        logger.info("Balancing and saving dataset...")
        balanced_dataset = self._balance_dataset(all_examples)
        self._save_dataset(balanced_dataset)

        # Step 8: Generate statistics
        self._generate_statistics(balanced_dataset)

        logger.info("Dataset build complete!")

    def _load_rosetta_data(self, rosetta_path: Path) -> Dict:
        """Load Rosetta Code data from disk."""
        # This would load the scraped Rosetta Code data
        # For now, returning mock data
        return {
            "FizzBuzz": {
                "python": "for i in range(1, 101):\n    if i % 15 == 0:\n        print('FizzBuzz')\n    elif i % 3 == 0:\n        print('Fizz')\n    elif i % 5 == 0:\n        print('Buzz')\n    else:\n        print(i)",
                "javascript": "for (let i = 1; i <= 100; i++) {\n    if (i % 15 === 0) {\n        console.log('FizzBuzz');\n    } else if (i % 3 === 0) {\n        console.log('Fizz');\n    } else if (i % 5 === 0) {\n        console.log('Buzz');\n    } else {\n        console.log(i);\n    }\n}",
                "go": 'package main\n\nimport "fmt"\n\nfunc main() {\n    for i := 1; i <= 100; i++ {\n        if i%15 == 0 {\n            fmt.Println("FizzBuzz")\n        } else if i%3 == 0 {\n            fmt.Println("Fizz")\n        } else if i%5 == 0 {\n            fmt.Println("Buzz")\n        } else {\n            fmt.Println(i)\n        }\n    }\n}',
            }
        }

    def _process_existing_dataset(self, dataset_path: Path) -> List[CodeExample]:
        """Process existing Python code dataset."""
        examples = []

        # This would process the actual dataset
        # For now, returning empty list
        return examples

    def _balance_dataset(self, examples: List[CodeExample]) -> List[CodeExample]:
        """Balance dataset across languages according to target distribution."""
        target_distribution = {
            "python": 0.20,
            "javascript": 0.15,
            "typescript": 0.15,
            "go": 0.10,
            "rust": 0.10,
            "java": 0.10,
            "c": 0.05,
            "cpp": 0.05,
            "other": 0.10,
        }

        # Group examples by language
        by_language = {}
        for example in examples:
            lang = example.source_language
            if lang not in by_language:
                by_language[lang] = []
            by_language[lang].append(example)

        # Calculate target counts
        total_target = 100000  # Target number of examples
        target_counts = {}
        for lang, ratio in target_distribution.items():
            if lang == "other":
                continue
            target_counts[lang] = int(total_target * ratio)

        # Balance the dataset
        balanced = []
        for lang, target_count in target_counts.items():
            if lang in by_language:
                examples = by_language[lang]
                if len(examples) > target_count:
                    # Downsample
                    import random

                    balanced.extend(random.sample(examples, target_count))
                else:
                    # Use all available
                    balanced.extend(examples)

        # Add "other" languages
        other_budget = int(total_target * target_distribution["other"])
        other_langs = set(by_language.keys()) - set(target_counts.keys())
        other_examples = []
        for lang in other_langs:
            other_examples.extend(by_language[lang])

        if len(other_examples) > other_budget:
            import random

            balanced.extend(random.sample(other_examples, other_budget))
        else:
            balanced.extend(other_examples)

        return balanced

    def _save_dataset(self, dataset: List[CodeExample]) -> None:
        """Save dataset to disk in multiple formats."""
        # Save as JSONL for easy streaming
        jsonl_path = self.output_dir / "code_dataset.jsonl"
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for example in dataset:
                f.write(json.dumps(example.to_dict()) + "\n")

        # Save metadata
        metadata = {
            "version": "1.0",
            "total_examples": len(dataset),
            "languages": list(set(e.source_language for e in dataset)),
            "natural_languages": list(NATURAL_LANGUAGES.keys()),
            "paradigms": list(set(e.paradigm for e in dataset)),
        }

        with open(self.output_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

    def _generate_statistics(self, dataset: List[CodeExample]) -> None:
        """Generate and save dataset statistics."""
        stats = {
            "total_examples": len(dataset),
            "by_language": {},
            "by_paradigm": {},
            "by_difficulty": {},
            "translation_pairs": 0,
            "multilingual_docs": 0,
        }

        # Calculate statistics
        for example in dataset:
            # Language stats
            lang = example.source_language
            if lang not in stats["by_language"]:
                stats["by_language"][lang] = 0
            stats["by_language"][lang] += 1

            # Paradigm stats
            paradigm = example.paradigm
            if paradigm not in stats["by_paradigm"]:
                stats["by_paradigm"][paradigm] = 0
            stats["by_paradigm"][paradigm] += 1

            # Difficulty stats
            diff = example.difficulty
            if diff not in stats["by_difficulty"]:
                stats["by_difficulty"][diff] = 0
            stats["by_difficulty"][diff] += 1

            # Translation stats
            if example.target_translations:
                stats["translation_pairs"] += len(example.target_translations)

            # Multilingual doc stats
            if len(example.documentation) > 1:
                stats["multilingual_docs"] += 1

        # Save statistics
        with open(self.output_dir / "statistics.json", "w") as f:
            json.dump(stats, f, indent=2)

        # Print summary
        logger.info("Dataset Statistics:")
        logger.info(f"  Total examples: {stats['total_examples']}")
        logger.info(f"  Languages: {len(stats['by_language'])}")
        logger.info(f"  Translation pairs: {stats['translation_pairs']}")
        logger.info(f"  Multilingual docs: {stats['multilingual_docs']}")

        logger.info("\nTop languages:")
        for lang, count in sorted(stats["by_language"].items(), key=lambda x: x[1], reverse=True)[
            :10
        ]:
            percentage = (count / stats["total_examples"]) * 100
            logger.info(f"  {lang}: {count} ({percentage:.1f}%)")


if __name__ == "__main__":
    # Parse command line arguments
    import argparse

    parser = argparse.ArgumentParser(description="Build enhanced code dataset")
    parser.add_argument(
        "--learn-x-path", type=Path, required=True, help="Path to Learn X in Y Minutes repository"
    )
    parser.add_argument(
        "--rosetta-path", type=Path, required=True, help="Path to Rosetta Code data"
    )
    parser.add_argument(
        "--existing-dataset", type=Path, required=True, help="Path to existing code dataset"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./enhanced_dataset"),
        help="Output directory for enhanced dataset",
    )

    args = parser.parse_args()

    # Build the dataset
    builder = CodeDatasetBuilder(args.output_dir)
    builder.build_dataset(args.learn_x_path, args.rosetta_path, args.existing_dataset)
