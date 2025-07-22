#!/usr/bin/env python3
"""
Multilingual Evaluation Suite
Evaluates cross-language capabilities, translation quality, and multilingual code generation
"""
import json
import logging
import os
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlflow
import numpy as np
import torch
import yaml
from datasets import load_dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, GPT2LMHeadModel, GPT2Tokenizer

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class MultilingualResult:
    """Result from multilingual evaluation"""

    task_name: str
    language: str
    score: float
    details: Dict[str, Any]
    samples: List[str]
    timestamp: str


class MultilingualMetrics:
    """Metrics for evaluating multilingual content"""

    # Language-specific code keywords for validation
    LANGUAGE_KEYWORDS = {
        "chinese": ["函数", "变量", "类", "方法", "如果", "否则", "循环", "返回"],
        "japanese": ["関数", "変数", "クラス", "メソッド", "もし", "そうでなければ", "ループ", "戻る"],
        "spanish": ["función", "variable", "clase", "método", "si", "sino", "bucle", "retorno"],
        "german": [
            "funktion",
            "variable",
            "klasse",
            "methode",
            "wenn",
            "sonst",
            "schleife",
            "rückgabe",
        ],
        "french": ["fonction", "variable", "classe", "méthode", "si", "sinon", "boucle", "retour"],
        "korean": ["함수", "변수", "클래스", "메서드", "만약", "그렇지않으면", "반복", "반환"],
    }

    # Code pattern recognition for different languages
    CODE_PATTERNS = {
        "python": [r"def\s+\w+", r"class\s+\w+", r"if\s+.+:", r"for\s+.+\s+in", r"import\s+\w+"],
        "java": [r"public\s+class", r"private\s+\w+", r"public\s+static", r"if\s*\(", r"for\s*\("],
        "javascript": [r"function\s+\w+", r"const\s+\w+", r"if\s*\(", r"for\s*\(", r"=>"],
        "rust": [r"fn\s+\w+", r"let\s+\w+", r"if\s+", r"for\s+\w+\s+in", r"match\s+"],
        "go": [r"func\s+\w+", r"var\s+\w+", r"if\s+", r"for\s+", r"package\s+\w+"],
    }

    @staticmethod
    def calculate_translation_quality(
        source_text: str, translated_text: str, source_lang: str, target_lang: str
    ) -> Dict[str, float]:
        """Calculate translation quality metrics"""
        try:
            # Length ratio (good translations maintain reasonable length ratios)
            source_len = len(source_text.split())
            target_len = len(translated_text.split())

            if source_len == 0:
                length_ratio = 0.0
            else:
                length_ratio = min(target_len / source_len, source_len / target_len)

            # Language-specific keyword presence
            target_keywords = MultilingualMetrics.LANGUAGE_KEYWORDS.get(target_lang, [])
            keyword_score = 0.0
            if target_keywords:
                translated_lower = translated_text.lower()
                keyword_matches = sum(
                    1 for keyword in target_keywords if keyword in translated_lower
                )
                keyword_score = min(
                    keyword_matches / len(target_keywords) * 2, 1.0
                )  # Scale appropriately

            # Code structure preservation (if applicable)
            code_preservation = MultilingualMetrics._evaluate_code_structure_preservation(
                source_text, translated_text
            )

            # Overall quality score
            quality_score = length_ratio * 0.3 + keyword_score * 0.4 + code_preservation * 0.3

            return {
                "length_ratio": length_ratio,
                "keyword_score": keyword_score,
                "code_preservation": code_preservation,
                "overall_quality": quality_score,
            }

        except Exception as e:
            logger.warning(f"Error calculating translation quality: {e}")
            return {
                "length_ratio": 0.5,
                "keyword_score": 0.5,
                "code_preservation": 0.5,
                "overall_quality": 0.5,
            }

    @staticmethod
    def _evaluate_code_structure_preservation(source_text: str, translated_text: str) -> float:
        """Evaluate how well code structure is preserved in translation"""
        try:
            # Detect programming language in source
            detected_lang = None
            max_matches = 0

            for lang, patterns in MultilingualMetrics.CODE_PATTERNS.items():
                matches = sum(
                    1 for pattern in patterns if re.search(pattern, source_text, re.IGNORECASE)
                )
                if matches > max_matches:
                    max_matches = matches
                    detected_lang = lang

            if not detected_lang or max_matches == 0:
                return 1.0  # Not code, so structure preservation is not applicable

            # Check if translated text maintains similar code patterns
            translated_matches = sum(
                1
                for pattern in MultilingualMetrics.CODE_PATTERNS[detected_lang]
                if re.search(pattern, translated_text, re.IGNORECASE)
            )

            # Calculate preservation ratio
            if max_matches > 0:
                preservation = translated_matches / max_matches
                return min(preservation, 1.0)

            return 1.0

        except:
            return 0.5

    @staticmethod
    def calculate_cross_language_consistency(code_samples: Dict[str, str]) -> Dict[str, float]:
        """Calculate consistency across different language implementations"""
        try:
            if len(code_samples) < 2:
                return {"consistency_score": 1.0}

            # Extract function/method names across languages
            function_names = defaultdict(list)

            for lang, code in code_samples.items():
                patterns = MultilingualMetrics.CODE_PATTERNS.get(lang, [])
                for pattern in patterns:
                    matches = re.findall(pattern, code, re.IGNORECASE)
                    function_names[lang].extend(matches)

            # Simple consistency check: similar number of functions/structures
            if function_names:
                counts = [len(names) for names in function_names.values()]
                avg_count = np.mean(counts)
                consistency = 1.0 - (np.std(counts) / max(avg_count, 1.0))
                consistency = max(0.0, min(1.0, consistency))
            else:
                consistency = 1.0

            return {
                "consistency_score": consistency,
                "function_counts": dict(function_names),
                "avg_functions": np.mean(counts) if function_names else 0,
            }

        except Exception as e:
            logger.warning(f"Error calculating cross-language consistency: {e}")
            return {"consistency_score": 0.5}


class MultilingualEvaluator:
    """Evaluator for multilingual and cross-language capabilities"""

    def __init__(self, model_path: str = None, model_name: str = "gpt2"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        # Load main model (Mercury/SEDD or GPT-2)
        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token

        if model_path and os.path.exists(model_path):
            logger.info(f"Loading trained model from: {model_path}")
            self.model = GPT2LMHeadModel.from_pretrained(model_path)
        else:
            logger.info(f"Loading base model: {model_name}")
            self.model = GPT2LMHeadModel.from_pretrained(model_name)

        self.model.to(self.device)
        self.model.eval()

        # Load translation model for comparison
        try:
            self.translation_tokenizer = AutoTokenizer.from_pretrained(
                "facebook/nllb-200-distilled-600M"
            )
            self.translation_model = AutoModelForSeq2SeqLM.from_pretrained(
                "facebook/nllb-200-distilled-600M"
            )
            self.translation_model.to(self.device)
            self.translation_model.eval()
            logger.info("Loaded NLLB translation model for reference")
        except Exception as e:
            logger.warning(f"Could not load translation model: {e}")
            self.translation_model = None
            self.translation_tokenizer = None

        self.metrics = MultilingualMetrics()

        total_params = sum(p.numel() for p in self.model.parameters())
        logger.info(f"Main model loaded: {total_params/1e6:.1f}M parameters")

        # Load multilingual dataset config
        self.load_multilingual_config()

    def load_multilingual_config(self):
        """Load multilingual dataset configuration"""
        try:
            config_path = Path(__file__).parent.parent / "configs" / "multilingual_dataset.yaml"
            if config_path.exists():
                with open(config_path, "r") as f:
                    self.config = yaml.safe_load(f)
                logger.info("Loaded multilingual dataset configuration")
            else:
                logger.warning("Multilingual config not found, using defaults")
                self.config = self._default_config()
        except Exception as e:
            logger.warning(f"Error loading config: {e}")
            self.config = self._default_config()

    def _default_config(self) -> Dict[str, Any]:
        """Default multilingual configuration"""
        return {
            "translation": {
                "target_languages": ["chinese", "japanese", "spanish", "german", "french", "korean"]
            },
            "task_generation": {
                "cross_language_pairs": {
                    "language_combinations": [
                        ["python", "java"],
                        ["python", "rust"],
                        ["javascript", "typescript"],
                    ]
                }
            },
        }

    def evaluate_code_translation(self, num_samples: int = 5) -> MultilingualResult:
        """Evaluate cross-language code translation capabilities"""
        logger.info("🔄 Starting code translation evaluation...")

        # Code translation prompts
        translation_prompts = [
            {
                "source_lang": "python",
                "target_lang": "java",
                "prompt": "Translate this Python function to Java:\n\ndef fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n\nJava version:",
            },
            {
                "source_lang": "python",
                "target_lang": "rust",
                "prompt": "Convert this Python code to Rust:\n\ndef binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left <= right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            left = mid + 1\n        else:\n            right = mid - 1\n    return -1\n\nRust version:",
            },
            {
                "source_lang": "javascript",
                "target_lang": "typescript",
                "prompt": 'Convert this JavaScript to TypeScript with proper types:\n\nfunction processUser(user) {\n    if (user.age >= 18) {\n        return { ...user, status: "adult" };\n    }\n    return { ...user, status: "minor" };\n}\n\nTypeScript version:',
            },
            {
                "source_lang": "python",
                "target_lang": "go",
                "prompt": "Translate this Python class to Go:\n\nclass Calculator:\n    def __init__(self):\n        self.result = 0\n    \n    def add(self, value):\n        self.result += value\n        return self\n    \n    def get_result(self):\n        return self.result\n\nGo version:",
            },
            {
                "source_lang": "java",
                "target_lang": "rust",
                "prompt": "Convert this Java method to Rust:\n\npublic static String reverseString(String input) {\n    if (input == null || input.isEmpty()) {\n        return input;\n    }\n    return new StringBuilder(input).reverse().toString();\n}\n\nRust version:",
            },
        ]

        generated_translations = []
        all_scores = []
        language_pair_scores = defaultdict(list)

        for i, prompt_data in enumerate(translation_prompts):
            source_lang = prompt_data["source_lang"]
            target_lang = prompt_data["target_lang"]
            prompt = prompt_data["prompt"]

            logger.info(
                f"Translating {source_lang} → {target_lang} ({i+1}/{len(translation_prompts)})"
            )

            # Generate multiple translations
            translations_for_prompt = []
            for _ in range(num_samples):
                translation = self._generate_code_text(prompt, max_length=300, temperature=0.3)
                translations_for_prompt.append(translation)

            generated_translations.extend(translations_for_prompt)

            # Evaluate translations
            prompt_scores = []
            for translation in translations_for_prompt:
                # Extract source code for comparison
                source_code = self._extract_source_code(prompt)

                # Calculate translation quality
                quality_metrics = self.metrics.calculate_translation_quality(
                    source_code, translation, source_lang, target_lang
                )

                score = quality_metrics["overall_quality"]
                prompt_scores.append(score)

            language_pair_scores[f"{source_lang}→{target_lang}"] = prompt_scores
            all_scores.extend(prompt_scores)

        # Calculate cross-language consistency
        consistency_samples = {}
        for prompt_data in translation_prompts[:3]:  # Use first 3 for consistency check
            lang_pair = f"{prompt_data['source_lang']}→{prompt_data['target_lang']}"
            consistency_samples[lang_pair] = generated_translations[0]  # Use first translation

        consistency_metrics = self.metrics.calculate_cross_language_consistency(consistency_samples)

        avg_score = np.mean(all_scores) if all_scores else 0.0

        # Language pair breakdown
        pair_averages = {pair: np.mean(scores) for pair, scores in language_pair_scores.items()}

        return MultilingualResult(
            task_name="Code Translation",
            language="multilingual",
            score=avg_score,
            details={
                "avg_translation_quality": avg_score,
                "language_pair_scores": pair_averages,
                "consistency_metrics": consistency_metrics,
                "num_translations": len(generated_translations),
                "supported_languages": len(
                    set(
                        [p["source_lang"] for p in translation_prompts]
                        + [p["target_lang"] for p in translation_prompts]
                    )
                ),
            },
            samples=generated_translations[:10],  # First 10 samples
            timestamp=datetime.now().isoformat(),
        )

    def evaluate_multilingual_documentation(self, num_samples: int = 3) -> MultilingualResult:
        """Evaluate multilingual documentation generation"""
        logger.info("📚 Starting multilingual documentation evaluation...")

        doc_prompts = [
            {
                "language": "chinese",
                "prompt": "请用中文解释这个Python函数的作用和工作原理:\n\ndef quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n\n解释:",
            },
            {
                "language": "japanese",
                "prompt": "この JavaScript 関数の動作を日本語で説明してください:\n\nfunction debounce(func, wait) {\n    let timeout;\n    return function executedFunction(...args) {\n        const later = () => {\n            clearTimeout(timeout);\n            func(...args);\n        };\n        clearTimeout(timeout);\n        timeout = setTimeout(later, wait);\n    };\n}\n\n説明:",
            },
            {
                "language": "spanish",
                "prompt": "Explica en español qué hace esta función de Rust:\n\nfn find_max(numbers: &[i32]) -> Option<i32> {\n    if numbers.is_empty() {\n        return None;\n    }\n    let mut max = numbers[0];\n    for &num in numbers.iter().skip(1) {\n        if num > max {\n            max = num;\n        }\n    }\n    Some(max)\n}\n\nExplicación:",
            },
            {
                "language": "german",
                "prompt": 'Erkläre auf Deutsch, was diese Java-Methode macht:\n\npublic static boolean isPalindrome(String str) {\n    String cleaned = str.replaceAll("[^a-zA-Z0-9]", "").toLowerCase();\n    int left = 0, right = cleaned.length() - 1;\n    while (left < right) {\n        if (cleaned.charAt(left) != cleaned.charAt(right)) {\n            return false;\n        }\n        left++;\n        right--;\n    }\n    return true;\n}\n\nErklärung:',
            },
            {
                "language": "french",
                "prompt": "Expliquez en français ce que fait cette fonction Python:\n\ndef merge_dictionaries(*dicts):\n    result = {}\n    for d in dicts:\n        for key, value in d.items():\n            if key in result:\n                if isinstance(result[key], list):\n                    result[key].append(value)\n                else:\n                    result[key] = [result[key], value]\n            else:\n                result[key] = value\n    return result\n\nExplication:",
            },
            {
                "language": "korean",
                "prompt": '이 Go 함수가 무엇을 하는지 한국어로 설명해주세요:\n\nfunc countWords(text string) map[string]int {\n    words := strings.Fields(strings.ToLower(text))\n    counts := make(map[string]int)\n    for _, word := range words {\n        word = strings.Trim(word, ".,!?;:")\n        if len(word) > 0 {\n            counts[word]++\n        }\n    }\n    return counts\n}\n\n설명:',
            },
        ]

        generated_docs = []
        all_scores = []
        language_scores = defaultdict(list)

        for prompt_data in doc_prompts:
            language = prompt_data["language"]
            prompt = prompt_data["prompt"]

            logger.info(f"Generating {language} documentation...")

            # Generate multiple documentation samples
            docs_for_language = []
            for _ in range(num_samples):
                doc = self._generate_code_text(prompt, max_length=200, temperature=0.5)
                full_doc = f"Language: {language.title()}\n{doc}"
                docs_for_language.append(full_doc)

            generated_docs.extend(docs_for_language)

            # Evaluate documentation quality
            language_doc_scores = []
            for doc in docs_for_language:
                score = self._evaluate_documentation_quality(doc, language)
                language_doc_scores.append(score)

            language_scores[language] = language_doc_scores
            all_scores.extend(language_doc_scores)

        avg_score = np.mean(all_scores) if all_scores else 0.0

        # Language-specific averages
        language_averages = {lang: np.mean(scores) for lang, scores in language_scores.items()}

        return MultilingualResult(
            task_name="Multilingual Documentation",
            language="multilingual",
            score=avg_score,
            details={
                "avg_documentation_quality": avg_score,
                "language_scores": language_averages,
                "num_languages": len(language_scores),
                "num_documents": len(generated_docs),
                "avg_doc_length": np.mean([len(doc.split()) for doc in generated_docs]),
            },
            samples=generated_docs[:12],  # 2 per language
            timestamp=datetime.now().isoformat(),
        )

    def evaluate_cross_cultural_adaptation(self, num_samples: int = 2) -> MultilingualResult:
        """Evaluate cultural adaptation in code examples and explanations"""
        logger.info("🌍 Starting cross-cultural adaptation evaluation...")

        cultural_prompts = [
            {"culture": "chinese", "prompt": "编写一个Python程序来计算中国农历新年的日期，并解释代码的工作原理：\n\n代码:"},
            {
                "culture": "japanese",
                "prompt": "日本の営業時間（午前9時から午後6時）を考慮してタイムゾーン変換を行うJavaScriptコードを書いてください：\n\nコード:",
            },
            {
                "culture": "german",
                "prompt": "Schreibe ein Rust-Programm zur Berechnung der deutschen Mehrwertsteuer (19%) für Produkte:\n\nCode:",
            },
            {
                "culture": "spanish",
                "prompt": "Crea una función en Python para validar números de teléfono españoles (formato +34 XXX XXX XXX):\n\nCódigo:",
            },
            {
                "culture": "french",
                "prompt": "Écris un programme Java pour calculer les jours fériés français de l'année en cours:\n\nCode:",
            },
            {
                "culture": "korean",
                "prompt": "한국의 주민등록번호 형식(XXXXXX-XXXXXXX)을 검증하는 Go 함수를 작성해주세요:\n\n코드:",
            },
        ]

        generated_adaptations = []
        all_scores = []
        culture_scores = defaultdict(list)

        for prompt_data in cultural_prompts:
            culture = prompt_data["culture"]
            prompt = prompt_data["prompt"]

            logger.info(f"Generating culturally adapted code for {culture}...")

            # Generate cultural adaptations
            adaptations_for_culture = []
            for _ in range(num_samples):
                adaptation = self._generate_code_text(prompt, max_length=250, temperature=0.6)
                full_adaptation = f"Culture: {culture.title()}\nPrompt: {prompt}\n\n{adaptation}"
                adaptations_for_culture.append(full_adaptation)

            generated_adaptations.extend(adaptations_for_culture)

            # Evaluate cultural adaptation quality
            culture_adaptation_scores = []
            for adaptation in adaptations_for_culture:
                score = self._evaluate_cultural_adaptation_quality(adaptation, culture)
                culture_adaptation_scores.append(score)

            culture_scores[culture] = culture_adaptation_scores
            all_scores.extend(culture_adaptation_scores)

        avg_score = np.mean(all_scores) if all_scores else 0.0

        # Cultural-specific averages
        culture_averages = {culture: np.mean(scores) for culture, scores in culture_scores.items()}

        return MultilingualResult(
            task_name="Cross-Cultural Adaptation",
            language="multilingual",
            score=avg_score,
            details={
                "avg_cultural_adaptation": avg_score,
                "culture_scores": culture_averages,
                "num_cultures": len(culture_scores),
                "num_adaptations": len(generated_adaptations),
                "cultural_diversity": len(set(culture_scores.keys())),
            },
            samples=generated_adaptations[:12],  # 2 per culture
            timestamp=datetime.now().isoformat(),
        )

    def _generate_code_text(
        self, prompt: str, max_length: int = 200, temperature: float = 0.7
    ) -> str:
        """Generate text using the model"""
        inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_length=min(len(inputs[0]) + max_length, 1024),
                temperature=temperature,
                top_p=0.95,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.1,
            )

            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            generated_text = generated_text[len(prompt) :].strip()

            return generated_text

    def _extract_source_code(self, prompt: str) -> str:
        """Extract source code from translation prompt"""
        lines = prompt.split("\n")
        code_lines = []
        in_code = False

        for line in lines:
            if line.strip().startswith(("def ", "function ", "public ", "class ", "fn ", "func ")):
                in_code = True

            if in_code:
                if line.strip() and not any(
                    keyword in line.lower() for keyword in ["version:", "translate", "convert"]
                ):
                    code_lines.append(line)
                elif line.strip().endswith("version:"):
                    break

        return "\n".join(code_lines)

    def _evaluate_documentation_quality(self, doc: str, language: str) -> float:
        """Evaluate quality of multilingual documentation"""
        score = 0.0

        # Language-specific keywords presence
        target_keywords = self.metrics.LANGUAGE_KEYWORDS.get(language, [])
        if target_keywords:
            doc_lower = doc.lower()
            keyword_matches = sum(1 for keyword in target_keywords if keyword in doc_lower)
            score += 0.4 * min(keyword_matches / len(target_keywords) * 2, 1.0)
        else:
            score += 0.2  # Base score for languages without specific keywords

        # Documentation completeness (length and structure)
        words = doc.split()
        if 20 <= len(words) <= 200:  # Appropriate length
            score += 0.3

        # Technical explanation indicators
        tech_indicators = [
            "function",
            "method",
            "variable",
            "parameter",
            "return",
            "loop",
            "condition",
        ]
        tech_score = sum(1 for indicator in tech_indicators if indicator.lower() in doc.lower())
        score += 0.3 * min(tech_score / 3, 1.0)

        return min(score, 1.0)

    def _evaluate_cultural_adaptation_quality(self, adaptation: str, culture: str) -> float:
        """Evaluate quality of cultural adaptation"""
        score = 0.0

        # Cultural relevance indicators
        cultural_indicators = {
            "chinese": ["农历", "新年", "中国", "时区", "元"],
            "japanese": ["営業", "時間", "日本", "タイムゾーン", "円"],
            "german": ["mehrwertsteuer", "deutschland", "euro", "steuer"],
            "spanish": ["teléfono", "españa", "euro", "número"],
            "french": ["français", "france", "euro", "programme"],
            "korean": ["주민등록", "한국", "원", "번호"],
        }

        indicators = cultural_indicators.get(culture, [])
        if indicators:
            adaptation_lower = adaptation.lower()
            indicator_matches = sum(1 for indicator in indicators if indicator in adaptation_lower)
            score += 0.5 * min(indicator_matches / len(indicators), 1.0)

        # Code functionality (basic structure check)
        has_code_structure = any(
            pattern in adaptation for pattern in ["def ", "function", "class", "fn ", "func"]
        )
        if has_code_structure:
            score += 0.3

        # Cultural context understanding
        has_cultural_context = len([word for word in indicators if word in adaptation.lower()]) > 0
        if has_cultural_context:
            score += 0.2

        return min(score, 1.0)

    def run_multilingual_evaluation(self, num_samples: int = 3) -> Dict[str, Any]:
        """Run complete multilingual evaluation suite"""
        logger.info("🌐 Starting comprehensive multilingual evaluation...")

        start_time = time.time()

        # Run all multilingual evaluations
        results = {}

        # Code translation evaluation
        results["code_translation"] = self.evaluate_code_translation(num_samples=num_samples)

        # Multilingual documentation evaluation
        results["multilingual_docs"] = self.evaluate_multilingual_documentation(
            num_samples=num_samples
        )

        # Cross-cultural adaptation evaluation
        results["cultural_adaptation"] = self.evaluate_cross_cultural_adaptation(
            num_samples=num_samples
        )

        elapsed_time = time.time() - start_time

        # Calculate overall multilingual score
        overall_score = np.mean([result.score for result in results.values()])

        summary = {
            "overall_multilingual_score": overall_score,
            "task_scores": {name: result.score for name, result in results.items()},
            "evaluation_time_minutes": elapsed_time / 60,
            "model_info": {
                "parameters": sum(p.numel() for p in self.model.parameters()),
                "device": str(self.device),
                "translation_model_available": self.translation_model is not None,
            },
            "detailed_results": {name: result.details for name, result in results.items()},
            "sample_outputs": {name: result.samples for name, result in results.items()},
            "supported_languages": self.config["translation"]["target_languages"],
            "timestamp": datetime.now().isoformat(),
        }

        logger.info("=" * 80)
        logger.info("🌐 MULTILINGUAL EVALUATION RESULTS")
        logger.info("=" * 80)
        logger.info(f"Overall Multilingual Score: {overall_score:.3f}")
        for name, result in results.items():
            logger.info(f"{name.upper().replace('_', ' ')}: {result.score:.3f}")
        logger.info(f"Total Evaluation Time: {elapsed_time/60:.1f} minutes")
        logger.info("=" * 80)

        return summary

    def log_to_mlflow(
        self, results: Dict[str, Any], experiment_name: str = "multilingual_evaluation"
    ):
        """Log multilingual evaluation results to MLflow"""
        try:
            mlflow.set_experiment(experiment_name)

            with mlflow.start_run(
                run_name=f"multilingual_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            ):
                # Log overall metrics
                mlflow.log_metric(
                    "overall_multilingual_score", results["overall_multilingual_score"]
                )
                mlflow.log_metric("evaluation_time_minutes", results["evaluation_time_minutes"])

                # Log individual task scores
                for task, score in results["task_scores"].items():
                    mlflow.log_metric(f"{task}_score", score)

                # Log parameters
                mlflow.log_param("model_parameters", results["model_info"]["parameters"])
                mlflow.log_param("device", results["model_info"]["device"])
                mlflow.log_param("num_multilingual_tasks", len(results["task_scores"]))
                mlflow.log_param("supported_languages", len(results["supported_languages"]))

                # Save detailed results and samples as artifacts
                results_file = (
                    f"multilingual_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                )
                with open(results_file, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=2, ensure_ascii=False)
                mlflow.log_artifact(results_file)

                # Save sample outputs
                samples_file = (
                    f"multilingual_samples_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
                )
                with open(samples_file, "w", encoding="utf-8") as f:
                    for task, samples in results["sample_outputs"].items():
                        f.write(f"=== {task.upper().replace('_', ' ')} SAMPLES ===\n\n")
                        for i, sample in enumerate(samples):
                            f.write(f"Sample {i+1}:\n{sample}\n\n")
                        f.write("\n" + "=" * 60 + "\n\n")
                mlflow.log_artifact(samples_file)

                logger.info("Multilingual evaluation results logged to MLflow successfully")

        except Exception as e:
            logger.warning(f"Failed to log to MLflow: {e}")


def main():
    """Main multilingual evaluation function"""
    # Check for trained model checkpoint
    model_path = None
    checkpoint_paths = [
        "/fast/model_checkpoints/final_model",
        "/fast/model_checkpoints/latest_checkpoint",
        "/tmp/model_checkpoint",
        "model_checkpoint",
    ]

    for path in checkpoint_paths:
        if os.path.exists(path):
            model_path = path
            logger.info(f"Found model checkpoint at: {path}")
            break

    if not model_path:
        logger.info("No trained model checkpoint found, using base GPT-2 model")

    # Initialize multilingual evaluator
    evaluator = MultilingualEvaluator(model_path=model_path, model_name="gpt2")

    # Run multilingual evaluation
    results = evaluator.run_multilingual_evaluation(num_samples=3)

    # Log results to MLflow
    evaluator.log_to_mlflow(results, "multilingual_evaluation")

    # Save results
    results_file = (
        f"multilingual_evaluation_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    logger.info(f"Multilingual evaluation completed! Results saved to: {results_file}")
    logger.info(f"Overall Multilingual Score: {results['overall_multilingual_score']:.3f}")


if __name__ == "__main__":
    main()
