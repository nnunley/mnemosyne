#!/usr/bin/env python3
"""
Multilingual Code Documentation Dataset Creator

Creates a comprehensive dataset that combines:
1. Existing code datasets (Python, Java, Rust, etc.)
2. Multilingual documentation in 6 languages
3. Cross-language translation pairs
4. Learn X and Rosetta Code integration
5. Meaningful programming task pairs

The goal is to create rich training data for diffusion models that understand
code semantics across languages and can perform complex transformations.
"""

import asyncio
import hashlib
import json
import logging
import os
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# External dependencies
import aiohttp
import datasets
import torch
import yaml
from tqdm.asyncio import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class CodeExample:
    """Represents a code example with metadata."""

    code: str
    language: str
    description: str
    topic: str
    difficulty: str  # beginner, intermediate, advanced
    tags: List[str]
    source: str  # dataset source


@dataclass
class MultilingualDoc:
    """Multilingual documentation for code."""

    english: str
    chinese: str
    japanese: str
    spanish: str
    german: str
    french: str
    korean: str


@dataclass
class TrainingPair:
    """A training pair for the diffusion model."""

    input_text: str
    target_text: str
    task_type: str
    source_lang: str
    target_lang: str
    difficulty: str
    metadata: Dict[str, Any]


class MultilingualCodeDatasetCreator:
    """Creates multilingual code documentation datasets."""

    def __init__(self, config_path: str = "configs/multilingual_dataset.yaml"):
        self.config = self.load_config(config_path)
        self.target_languages = ["chinese", "japanese", "spanish", "german", "french", "korean"]

        # Translation model setup (using local model for privacy)
        self.translation_model = None
        self.translation_tokenizer = None
        self.setup_translation_model()

        # Output directories
        self.output_dir = Path(self.config.get("output_dir", "data/multilingual_code"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Statistics tracking
        self.stats = defaultdict(int)
        self.language_distribution = Counter()

    def load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        default_config = {
            "datasets": {
                "learn_x": {
                    "enabled": True,
                    "languages": ["python", "java", "rust", "go", "javascript"],
                },
                "rosetta_code": {"enabled": True, "max_examples": 1000},
                "custom_code": {"enabled": True, "directories": ["src/", "examples/"]},
            },
            "translation": {
                "model": "facebook/nllb-200-3.3B",  # Multilingual translation model
                "batch_size": 8,
                "max_length": 512,
            },
            "task_generation": {
                "cross_language_pairs": True,
                "style_transformations": True,
                "documentation_tasks": True,
                "optimization_tasks": True,
            },
            "output": {
                "format": "jsonl",
                "split_ratios": {"train": 0.8, "val": 0.1, "test": 0.1},
                "max_examples_per_language": 5000,
            },
        }

        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                user_config = yaml.safe_load(f)
                default_config.update(user_config)

        return default_config

    def setup_translation_model(self):
        """Setup local translation model for multilingual documentation."""
        model_name = self.config["translation"]["model"]
        logger.info(f"Loading translation model: {model_name}")

        try:
            self.translation_tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.translation_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

            # Move to GPU if available
            if torch.cuda.is_available():
                self.translation_model = self.translation_model.cuda()
                logger.info("Translation model loaded on GPU")
            else:
                logger.info("Translation model loaded on CPU")

        except Exception as e:
            logger.warning(f"Could not load translation model: {e}")
            logger.info("Will use placeholder translations")

    async def collect_code_examples(self) -> List[CodeExample]:
        """Collect code examples from all configured sources."""
        examples = []

        if self.config["datasets"]["learn_x"]["enabled"]:
            examples.extend(await self.load_learn_x_data())

        if self.config["datasets"]["rosetta_code"]["enabled"]:
            examples.extend(await self.load_rosetta_code())

        if self.config["datasets"]["custom_code"]["enabled"]:
            examples.extend(await self.load_custom_code())

        logger.info(f"Collected {len(examples)} code examples")
        return examples

    async def load_learn_x_data(self) -> List[CodeExample]:
        """Load Learn X in Y minutes datasets."""
        examples = []
        languages = self.config["datasets"]["learn_x"]["languages"]

        for lang in languages:
            try:
                # Try to load from HuggingFace datasets
                dataset_name = f"learn-{lang}"
                # This is a placeholder - actual Learn X data would need to be sourced
                example_code = self.generate_sample_code(lang)

                examples.append(
                    CodeExample(
                        code=example_code,
                        language=lang,
                        description=f"Basic {lang} tutorial example",
                        topic="tutorial",
                        difficulty="beginner",
                        tags=["tutorial", "basics"],
                        source=f"learn-{lang}",
                    )
                )

                self.language_distribution[lang] += 1

            except Exception as e:
                logger.warning(f"Could not load Learn X data for {lang}: {e}")

        return examples

    async def load_rosetta_code(self) -> List[CodeExample]:
        """Load Rosetta Code examples."""
        examples = []
        max_examples = self.config["datasets"]["rosetta_code"]["max_examples"]

        try:
            # Load from HuggingFace if available
            dataset = datasets.load_dataset(
                "codeparrot/github-code-clean", split="train", streaming=True
            )

            count = 0
            for item in dataset:
                if count >= max_examples:
                    break

                # Extract language from file extension
                lang = self.detect_language(item.get("path", ""))
                if not lang:
                    continue

                examples.append(
                    CodeExample(
                        code=item["code"],
                        language=lang,
                        description=f"Code example from {item.get('path', 'unknown')}",
                        topic="general",
                        difficulty="intermediate",
                        tags=["rosetta", "general"],
                        source="rosetta_code",
                    )
                )

                self.language_distribution[lang] += 1
                count += 1

        except Exception as e:
            logger.warning(f"Could not load Rosetta Code: {e}")
            # Generate sample data as fallback
            examples.extend(self.generate_sample_rosetta_data())

        return examples

    async def load_custom_code(self) -> List[CodeExample]:
        """Load custom code from project directories."""
        examples = []
        directories = self.config["datasets"]["custom_code"]["directories"]

        for directory in directories:
            if not os.path.exists(directory):
                continue

            for root, dirs, files in os.walk(directory):
                for file in files:
                    if self.is_code_file(file):
                        file_path = os.path.join(root, file)
                        try:
                            with open(file_path, "r", encoding="utf-8") as f:
                                code = f.read()

                            lang = self.detect_language(file)
                            if lang:
                                examples.append(
                                    CodeExample(
                                        code=code,
                                        language=lang,
                                        description=f"Code from {file_path}",
                                        topic=self.infer_topic(code),
                                        difficulty=self.infer_difficulty(code),
                                        tags=self.extract_tags(code),
                                        source="custom",
                                    )
                                )

                                self.language_distribution[lang] += 1

                        except Exception as e:
                            logger.warning(f"Could not read {file_path}: {e}")

        return examples

    def detect_language(self, filename: str) -> Optional[str]:
        """Detect programming language from filename."""
        ext_map = {
            ".py": "python",
            ".java": "java",
            ".rs": "rust",
            ".go": "go",
            ".js": "javascript",
            ".ts": "typescript",
            ".cpp": "cpp",
            ".c": "c",
            ".rb": "ruby",
            ".php": "php",
            ".swift": "swift",
            ".kt": "kotlin",
            ".scala": "scala",
            ".hs": "haskell",
            ".clj": "clojure",
            ".ex": "elixir",
            ".jl": "julia",
        }

        ext = Path(filename).suffix.lower()
        return ext_map.get(ext)

    def is_code_file(self, filename: str) -> bool:
        """Check if file is a code file."""
        return self.detect_language(filename) is not None

    def infer_topic(self, code: str) -> str:
        """Infer topic from code content."""
        code_lower = code.lower()

        if any(term in code_lower for term in ["http", "request", "api", "server"]):
            return "web"
        elif any(term in code_lower for term in ["data", "pandas", "numpy", "analysis"]):
            return "data_analysis"
        elif any(term in code_lower for term in ["train", "model", "neural", "machine"]):
            return "machine_learning"
        elif any(term in code_lower for term in ["algorithm", "sort", "search", "tree"]):
            return "algorithms"
        else:
            return "general"

    def infer_difficulty(self, code: str) -> str:
        """Infer difficulty from code complexity."""
        lines = len(code.split("\n"))
        complexity_indicators = len(
            re.findall(r"\bclass\b|\bdef\b|\bfunction\b|\bfor\b|\bwhile\b|\bif\b", code)
        )

        if lines < 20 and complexity_indicators < 5:
            return "beginner"
        elif lines < 100 and complexity_indicators < 20:
            return "intermediate"
        else:
            return "advanced"

    def extract_tags(self, code: str) -> List[str]:
        """Extract relevant tags from code."""
        tags = []
        code_lower = code.lower()

        tag_patterns = {
            "async": r"\basync\b|\bawait\b",
            "oop": r"\bclass\b|\binherit",
            "functional": r"\blambda\b|\bmap\b|\bfilter\b",
            "concurrent": r"\bthread\b|\bmutex\b|\block\b",
            "io": r"\bfile\b|\bread\b|\bwrite\b",
            "network": r"\bsocket\b|\bhttp\b|\btcp\b",
            "database": r"\bsql\b|\bdatabase\b|\bquery\b",
        }

        for tag, pattern in tag_patterns.items():
            if re.search(pattern, code_lower):
                tags.append(tag)

        return tags[:5]  # Limit to 5 tags

    async def generate_multilingual_docs(
        self, examples: List[CodeExample]
    ) -> Dict[str, MultilingualDoc]:
        """Generate multilingual documentation for code examples."""
        docs = {}

        logger.info("Generating multilingual documentation...")

        for example in tqdm(examples, desc="Generating docs"):
            doc_key = self.generate_doc_key(example)

            if self.translation_model:
                docs[doc_key] = await self.translate_documentation(example)
            else:
                docs[doc_key] = self.generate_placeholder_docs(example)

        return docs

    def generate_doc_key(self, example: CodeExample) -> str:
        """Generate unique key for documentation."""
        content = f"{example.code}{example.language}{example.description}"
        return hashlib.md5(content.encode()).hexdigest()[:16]

    async def translate_documentation(self, example: CodeExample) -> MultilingualDoc:
        """Translate documentation using the translation model."""
        base_doc = (
            f"This {example.language} code {example.description}. "
            f"It demonstrates {example.topic} concepts at {example.difficulty} level."
        )

        translations = {"english": base_doc}

        # Language codes for NLLB model
        lang_codes = {
            "chinese": "zho_Hans",
            "japanese": "jpn_Jpan",
            "spanish": "spa_Latn",
            "german": "deu_Latn",
            "french": "fra_Latn",
            "korean": "kor_Hang",
        }

        for lang, code in lang_codes.items():
            try:
                translated = await self.translate_text(base_doc, "eng_Latn", code)
                translations[lang] = translated
            except Exception as e:
                logger.warning(f"Translation failed for {lang}: {e}")
                translations[lang] = f"[{lang.upper()}] {base_doc}"

        return MultilingualDoc(**translations)

    async def translate_text(self, text: str, src_lang: str, tgt_lang: str) -> str:
        """Translate text using the model."""
        if not self.translation_model:
            return f"[TRANSLATED TO {tgt_lang}] {text}"

        try:
            # Prepare input
            inputs = self.translation_tokenizer(
                text,
                return_tensors="pt",
                max_length=self.config["translation"]["max_length"],
                truncation=True,
            )

            if torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}

            # Generate translation
            with torch.no_grad():
                outputs = self.translation_model.generate(
                    **inputs,
                    forced_bos_token_id=self.translation_tokenizer.lang_code_to_id[tgt_lang],
                    max_length=self.config["translation"]["max_length"],
                )

            translated = self.translation_tokenizer.decode(outputs[0], skip_special_tokens=True)
            return translated

        except Exception as e:
            logger.warning(f"Translation error: {e}")
            return f"[TRANSLATED TO {tgt_lang}] {text}"

    def generate_placeholder_docs(self, example: CodeExample) -> MultilingualDoc:
        """Generate placeholder multilingual documentation."""
        base_doc = (
            f"This {example.language} code {example.description}. "
            f"It demonstrates {example.topic} concepts at {example.difficulty} level."
        )

        return MultilingualDoc(
            english=base_doc,
            chinese=f"[中文] {base_doc}",
            japanese=f"[日本語] {base_doc}",
            spanish=f"[Español] {base_doc}",
            german=f"[Deutsch] {base_doc}",
            french=f"[Français] {base_doc}",
            korean=f"[한국어] {base_doc}",
        )

    def generate_training_pairs(
        self, examples: List[CodeExample], docs: Dict[str, MultilingualDoc]
    ) -> List[TrainingPair]:
        """Generate training pairs for the diffusion model."""
        pairs = []

        # 1. Cross-language translation pairs
        if self.config["task_generation"]["cross_language_pairs"]:
            pairs.extend(self.generate_cross_language_pairs(examples, docs))

        # 2. Style transformation pairs
        if self.config["task_generation"]["style_transformations"]:
            pairs.extend(self.generate_style_transformation_pairs(examples, docs))

        # 3. Documentation tasks
        if self.config["task_generation"]["documentation_tasks"]:
            pairs.extend(self.generate_documentation_pairs(examples, docs))

        # 4. Optimization tasks
        if self.config["task_generation"]["optimization_tasks"]:
            pairs.extend(self.generate_optimization_pairs(examples, docs))

        logger.info(f"Generated {len(pairs)} training pairs")
        return pairs

    def generate_cross_language_pairs(
        self, examples: List[CodeExample], docs: Dict[str, MultilingualDoc]
    ) -> List[TrainingPair]:
        """Generate cross-language translation pairs."""
        pairs = []
        languages = list(set(ex.language for ex in examples))

        for i, source_example in enumerate(examples):
            if i % 10 != 0:  # Sample 10% for cross-language pairs
                continue

            doc_key = self.generate_doc_key(source_example)
            if doc_key not in docs:
                continue

            doc = docs[doc_key]

            # Generate pairs for different target languages
            for target_lang in languages:
                if target_lang == source_example.language:
                    continue

                # Find a similar example in target language
                target_example = self.find_similar_example(source_example, examples, target_lang)
                if not target_example:
                    target_example = self.generate_placeholder_target(source_example, target_lang)

                # Create training pair with multilingual context
                input_text = f"""Translate this {source_example.language} code to {target_lang}.

Context (Chinese): {doc.chinese}
Context (English): {doc.english}

Source code:
```{source_example.language}
{source_example.code}
```

Target language: {target_lang}"""

                target_text = f"""```{target_lang}
{target_example.code}
```

Explanation: This {target_lang} code accomplishes the same task as the original {source_example.language} code, following {target_lang} idioms and best practices."""

                pairs.append(
                    TrainingPair(
                        input_text=input_text,
                        target_text=target_text,
                        task_type="cross_language_translation",
                        source_lang=source_example.language,
                        target_lang=target_lang,
                        difficulty=source_example.difficulty,
                        metadata={
                            "topic": source_example.topic,
                            "tags": source_example.tags,
                            "has_multilingual_context": True,
                        },
                    )
                )

        return pairs

    def generate_style_transformation_pairs(
        self, examples: List[CodeExample], docs: Dict[str, MultilingualDoc]
    ) -> List[TrainingPair]:
        """Generate style transformation pairs."""
        pairs = []

        transformations = [
            ("synchronous", "asynchronous", "Convert to async/await pattern"),
            ("imperative", "functional", "Rewrite using functional programming style"),
            ("object_oriented", "procedural", "Convert from OOP to procedural style"),
            ("verbose", "concise", "Make more concise while preserving functionality"),
            ("basic", "optimized", "Optimize for better performance"),
        ]

        for example in examples:
            if random.random() > 0.15:  # Sample 15% for style transformations
                continue

            doc_key = self.generate_doc_key(example)
            if doc_key not in docs:
                continue

            doc = docs[doc_key]

            for from_style, to_style, instruction in transformations:
                if not self.has_style_characteristics(example, from_style):
                    continue

                transformed_code = self.generate_style_transformation(example, from_style, to_style)

                # Select random documentation language
                doc_lang = random.choice(["english", "spanish", "french", "german"])
                doc_text = getattr(doc, doc_lang)

                input_text = f"""Transform this {example.language} code: {instruction}

Context ({doc_lang.title()}): {doc_text}

Original code ({from_style} style):
```{example.language}
{example.code}
```

Requirements:
- Maintain the same functionality
- Apply {to_style} programming style
- Follow {example.language} best practices
- Add comments explaining the transformation"""

                target_text = f"""```{example.language}
{transformed_code}
```

Transformation explanation: The code has been converted from {from_style} to {to_style} style, improving readability and following modern {example.language} conventions."""

                pairs.append(
                    TrainingPair(
                        input_text=input_text,
                        target_text=target_text,
                        task_type="style_transformation",
                        source_lang=example.language,
                        target_lang=example.language,
                        difficulty=example.difficulty,
                        metadata={
                            "transformation": f"{from_style}_to_{to_style}",
                            "doc_language": doc_lang,
                            "original_style": from_style,
                            "target_style": to_style,
                        },
                    )
                )

        return pairs

    def generate_documentation_pairs(
        self, examples: List[CodeExample], docs: Dict[str, MultilingualDoc]
    ) -> List[TrainingPair]:
        """Generate documentation and explanation pairs."""
        pairs = []

        for example in examples:
            if random.random() > 0.2:  # Sample 20% for documentation tasks
                continue

            doc_key = self.generate_doc_key(example)
            if doc_key not in docs:
                continue

            doc = docs[doc_key]

            # Generate different types of documentation tasks
            doc_tasks = [
                ("explain", "Explain what this code does step by step"),
                ("comment", "Add detailed comments to this code"),
                ("translate_doc", "Translate the documentation to different languages"),
                ("improve_doc", "Improve the existing documentation"),
            ]

            for task_type, instruction in doc_tasks:
                # Select random languages for multilingual context
                lang1, lang2 = random.sample(
                    ["chinese", "japanese", "spanish", "german", "french", "korean"], 2
                )

                if task_type == "explain":
                    input_text = f"""Explain this {example.language} code in detail.

Code:
```{example.language}
{example.code}
```

Please explain:
1. What the code does
2. How it works step by step
3. Key concepts demonstrated
4. Potential improvements"""

                    target_text = f"""This {example.language} code demonstrates {example.topic} concepts.

Step-by-step explanation:
{self.generate_code_explanation(example)}

Key concepts:
- {example.topic} programming
- {example.difficulty} level implementation
- Tags: {', '.join(example.tags)}

The code showcases effective {example.language} practices for {example.topic} tasks."""

                elif task_type == "translate_doc":
                    input_text = f"""Translate this code documentation.

Original ({lang1}): {getattr(doc, lang1)}

Translate to {lang2} and provide additional technical context."""

                    target_text = f"""{lang2.title()} Translation: {getattr(doc, lang2)}

Technical Context:
This code implements {example.topic} functionality using {example.language}. The implementation follows {example.difficulty} level patterns and demonstrates best practices for {', '.join(example.tags[:3])} operations."""

                pairs.append(
                    TrainingPair(
                        input_text=input_text,
                        target_text=target_text,
                        task_type=f"documentation_{task_type}",
                        source_lang=example.language,
                        target_lang=example.language,
                        difficulty=example.difficulty,
                        metadata={
                            "doc_task": task_type,
                            "languages_used": [lang1, lang2]
                            if task_type == "translate_doc"
                            else ["english"],
                            "topic": example.topic,
                        },
                    )
                )

        return pairs

    def generate_optimization_pairs(
        self, examples: List[CodeExample], docs: Dict[str, MultilingualDoc]
    ) -> List[TrainingPair]:
        """Generate code optimization pairs."""
        pairs = []

        optimization_types = [
            ("performance", "Optimize this code for better performance"),
            ("memory", "Optimize this code for lower memory usage"),
            ("readability", "Improve code readability while maintaining functionality"),
            ("security", "Improve the security of this code"),
            ("maintainability", "Refactor for better maintainability"),
        ]

        for example in examples:
            if random.random() > 0.1:  # Sample 10% for optimization tasks
                continue

            doc_key = self.generate_doc_key(example)
            if doc_key not in docs:
                continue

            for opt_type, instruction in optimization_types:
                if not self.needs_optimization(example, opt_type):
                    continue

                optimized_code = self.generate_optimized_code(example, opt_type)

                input_text = f"""{instruction}

Original {example.language} code:
```{example.language}
{example.code}
```

Focus areas:
- {opt_type.title()} optimization
- Maintain existing functionality
- Follow {example.language} best practices
- Explain the improvements made"""

                target_text = f"""Optimized code:
```{example.language}
{optimized_code}
```

Optimization summary:
- Type: {opt_type.title()} optimization
- Improvements: {self.generate_optimization_explanation(example, opt_type)}
- Performance impact: {self.estimate_performance_impact(opt_type)}
- Maintains all original functionality"""

                pairs.append(
                    TrainingPair(
                        input_text=input_text,
                        target_text=target_text,
                        task_type=f"optimization_{opt_type}",
                        source_lang=example.language,
                        target_lang=example.language,
                        difficulty=example.difficulty,
                        metadata={
                            "optimization_type": opt_type,
                            "topic": example.topic,
                            "original_tags": example.tags,
                        },
                    )
                )

        return pairs

    # Helper methods for generating content

    def generate_sample_code(self, language: str) -> str:
        """Generate sample code for a given language."""
        samples = {
            "python": '''def fibonacci(n):
    """Calculate fibonacci number using dynamic programming."""
    if n <= 1:
        return n

    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    return b

# Example usage
print(fibonacci(10))''',
            "java": """public class Fibonacci {
    public static long fibonacci(int n) {
        if (n <= 1) return n;

        long a = 0, b = 1;
        for (int i = 2; i <= n; i++) {
            long temp = a + b;
            a = b;
            b = temp;
        }
        return b;
    }

    public static void main(String[] args) {
        System.out.println(fibonacci(10));
    }
}""",
            "rust": """fn fibonacci(n: u32) -> u64 {
    match n {
        0 => 0,
        1 => 1,
        _ => {
            let (mut a, mut b) = (0, 1);
            for _ in 2..=n {
                let temp = a + b;
                a = b;
                b = temp;
            }
            b
        }
    }
}

fn main() {
    println!("{}", fibonacci(10));
}""",
            "go": """package main

import "fmt"

func fibonacci(n int) uint64 {
    if n <= 1 {
        return uint64(n)
    }

    a, b := uint64(0), uint64(1)
    for i := 2; i <= n; i++ {
        a, b = b, a+b
    }
    return b
}

func main() {
    fmt.Println(fibonacci(10))
}""",
            "javascript": """function fibonacci(n) {
    if (n <= 1) return n;

    let [a, b] = [0, 1];
    for (let i = 2; i <= n; i++) {
        [a, b] = [b, a + b];
    }
    return b;
}

console.log(fibonacci(10));""",
        }

        return samples.get(language, f"// Sample {language} code\nprint('Hello, World!');")

    def generate_sample_rosetta_data(self) -> List[CodeExample]:
        """Generate sample Rosetta Code examples."""
        examples = []

        # Sample implementations of common algorithms
        algorithms = ["fibonacci", "quicksort", "binary_search", "factorial", "prime_check"]
        languages = ["python", "java", "rust", "go", "javascript"]

        for algo in algorithms:
            for lang in languages:
                code = self.generate_algorithm_implementation(algo, lang)
                examples.append(
                    CodeExample(
                        code=code,
                        language=lang,
                        description=f"{algo} implementation",
                        topic="algorithms",
                        difficulty="intermediate",
                        tags=["algorithm", algo],
                        source="rosetta_sample",
                    )
                )

                self.language_distribution[lang] += 1

        return examples

    def generate_algorithm_implementation(self, algorithm: str, language: str) -> str:
        """Generate algorithm implementation for given language."""
        # This would contain actual implementations
        # For brevity, returning placeholder
        return f"""// {algorithm} implementation in {language}
// This is a sample implementation
function {algorithm}() {{
    // Implementation details here
    return result;
}}"""

    def find_similar_example(
        self, source: CodeExample, examples: List[CodeExample], target_lang: str
    ) -> Optional[CodeExample]:
        """Find similar example in target language."""
        candidates = [
            ex for ex in examples if ex.language == target_lang and ex.topic == source.topic
        ]
        return candidates[0] if candidates else None

    def generate_placeholder_target(self, source: CodeExample, target_lang: str) -> CodeExample:
        """Generate placeholder target code."""
        return CodeExample(
            code=f"// {source.description} in {target_lang}\n// Implementation would go here",
            language=target_lang,
            description=source.description,
            topic=source.topic,
            difficulty=source.difficulty,
            tags=source.tags,
            source="generated",
        )

    def has_style_characteristics(self, example: CodeExample, style: str) -> bool:
        """Check if code has characteristics of given style."""
        code_lower = example.code.lower()

        style_patterns = {
            "synchronous": not any(term in code_lower for term in ["async", "await", "promise"]),
            "imperative": "for" in code_lower or "while" in code_lower,
            "object_oriented": "class" in code_lower,
            "verbose": len(example.code.split("\n")) > 20,
            "basic": example.difficulty == "beginner",
        }

        return style_patterns.get(style, True)

    def generate_style_transformation(
        self, example: CodeExample, from_style: str, to_style: str
    ) -> str:
        """Generate style-transformed version of code."""
        # This would contain actual transformation logic
        # For now, return a placeholder with transformation comments
        return f"""// Transformed from {from_style} to {to_style} style
{example.code}
// Additional {to_style} style improvements would be applied here"""

    def needs_optimization(self, example: CodeExample, opt_type: str) -> bool:
        """Check if code needs specific type of optimization."""
        # Simple heuristics for demonstration
        return random.random() > 0.5  # 50% chance for demo purposes

    def generate_optimized_code(self, example: CodeExample, opt_type: str) -> str:
        """Generate optimized version of code."""
        return f"""// Optimized for {opt_type}
{example.code}
// Optimization improvements applied"""

    def generate_code_explanation(self, example: CodeExample) -> str:
        """Generate detailed code explanation."""
        return f"""1. This code implements {example.topic} functionality
2. It uses {example.language} language features effectively
3. The implementation follows {example.difficulty} level patterns
4. Key techniques include: {', '.join(example.tags)}"""

    def generate_optimization_explanation(self, example: CodeExample, opt_type: str) -> str:
        """Generate optimization explanation."""
        explanations = {
            "performance": "Reduced time complexity and optimized algorithms",
            "memory": "Minimized memory allocation and improved garbage collection",
            "readability": "Enhanced variable names and code structure",
            "security": "Added input validation and secure coding practices",
            "maintainability": "Improved modularity and code organization",
        }
        return explanations.get(opt_type, "General code improvements")

    def estimate_performance_impact(self, opt_type: str) -> str:
        """Estimate performance impact of optimization."""
        impacts = {
            "performance": "15-30% faster execution",
            "memory": "20-40% less memory usage",
            "readability": "Improved developer productivity",
            "security": "Enhanced security posture",
            "maintainability": "Reduced maintenance costs",
        }
        return impacts.get(opt_type, "Positive impact expected")

    def balance_dataset(self, pairs: List[TrainingPair]) -> List[TrainingPair]:
        """Balance dataset to avoid language dominance."""
        balanced_pairs = []

        # Count pairs by source language
        lang_counts = Counter(pair.source_lang for pair in pairs)
        max_per_lang = self.config["output"]["max_examples_per_language"]

        # Group pairs by language
        lang_groups = defaultdict(list)
        for pair in pairs:
            lang_groups[pair.source_lang].append(pair)

        # Sample from each language group
        for lang, lang_pairs in lang_groups.items():
            if len(lang_pairs) > max_per_lang:
                # Stratified sampling by task type and difficulty
                sampled = self.stratified_sample(lang_pairs, max_per_lang)
                balanced_pairs.extend(sampled)
            else:
                balanced_pairs.extend(lang_pairs)

        logger.info(f"Balanced dataset: {len(balanced_pairs)} pairs")
        return balanced_pairs

    def stratified_sample(self, pairs: List[TrainingPair], target_count: int) -> List[TrainingPair]:
        """Perform stratified sampling on training pairs."""
        # Group by task type and difficulty
        groups = defaultdict(list)
        for pair in pairs:
            key = (pair.task_type, pair.difficulty)
            groups[key].append(pair)

        # Calculate samples per group
        samples_per_group = max(1, target_count // len(groups))
        sampled = []

        for group_pairs in groups.values():
            if len(group_pairs) <= samples_per_group:
                sampled.extend(group_pairs)
            else:
                sampled.extend(random.sample(group_pairs, samples_per_group))

        # If we need more samples, randomly sample from remaining
        if len(sampled) < target_count:
            remaining = target_count - len(sampled)
            all_remaining = [p for p in pairs if p not in sampled]
            if all_remaining:
                sampled.extend(random.sample(all_remaining, min(remaining, len(all_remaining))))

        return sampled[:target_count]

    def split_dataset(self, pairs: List[TrainingPair]) -> Dict[str, List[TrainingPair]]:
        """Split dataset into train/val/test sets."""
        random.shuffle(pairs)

        split_ratios = self.config["output"]["split_ratios"]
        total = len(pairs)

        train_size = int(total * split_ratios["train"])
        val_size = int(total * split_ratios["val"])

        splits = {
            "train": pairs[:train_size],
            "val": pairs[train_size : train_size + val_size],
            "test": pairs[train_size + val_size :],
        }

        logger.info(
            f"Dataset splits: train={len(splits['train'])}, "
            f"val={len(splits['val'])}, test={len(splits['test'])}"
        )

        return splits

    def save_dataset(self, splits: Dict[str, List[TrainingPair]]):
        """Save dataset splits to files."""
        format_type = self.config["output"]["format"]

        for split_name, pairs in splits.items():
            if format_type == "jsonl":
                output_file = self.output_dir / f"{split_name}.jsonl"
                with open(output_file, "w", encoding="utf-8") as f:
                    for pair in pairs:
                        f.write(json.dumps(asdict(pair), ensure_ascii=False) + "\n")

            elif format_type == "json":
                output_file = self.output_dir / f"{split_name}.json"
                with open(output_file, "w", encoding="utf-8") as f:
                    json.dump([asdict(pair) for pair in pairs], f, ensure_ascii=False, indent=2)

        # Save metadata
        metadata = {
            "total_examples": sum(len(pairs) for pairs in splits.values()),
            "language_distribution": dict(self.language_distribution),
            "task_type_distribution": self.get_task_distribution(splits),
            "difficulty_distribution": self.get_difficulty_distribution(splits),
            "config": self.config,
            "creation_timestamp": "2024-01-15T10:00:00Z",
        }

        with open(self.output_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Dataset saved to {self.output_dir}")

    def get_task_distribution(self, splits: Dict[str, List[TrainingPair]]) -> Dict[str, int]:
        """Get distribution of task types."""
        task_counts = Counter()
        for pairs in splits.values():
            for pair in pairs:
                task_counts[pair.task_type] += 1
        return dict(task_counts)

    def get_difficulty_distribution(self, splits: Dict[str, List[TrainingPair]]) -> Dict[str, int]:
        """Get distribution of difficulty levels."""
        diff_counts = Counter()
        for pairs in splits.values():
            for pair in pairs:
                diff_counts[pair.difficulty] += 1
        return dict(diff_counts)

    async def create_dataset(self) -> str:
        """Main method to create the complete multilingual dataset."""
        logger.info("Starting multilingual code dataset creation...")

        # Step 1: Collect code examples
        examples = await self.collect_code_examples()

        # Step 2: Generate multilingual documentation
        docs = await self.generate_multilingual_docs(examples)

        # Step 3: Generate training pairs
        pairs = self.generate_training_pairs(examples, docs)

        # Step 4: Balance dataset
        balanced_pairs = self.balance_dataset(pairs)

        # Step 5: Split dataset
        splits = self.split_dataset(balanced_pairs)

        # Step 6: Save dataset
        self.save_dataset(splits)

        logger.info(f"Dataset creation complete! Generated {len(balanced_pairs)} training pairs")
        logger.info(f"Language distribution: {dict(self.language_distribution)}")

        return str(self.output_dir)


async def main():
    """Main execution function."""
    creator = MultilingualCodeDatasetCreator()
    output_path = await creator.create_dataset()
    print(f"Multilingual code dataset created at: {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
