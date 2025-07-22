#!/usr/bin/env python3
"""
Creative & Conversational Evaluation Suite
Evaluates storytelling, dialogue, and narrative generation capabilities
"""
import json
import logging
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlflow
import nltk
import numpy as np
import torch
from datasets import load_dataset
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Download required NLTK data
try:
    nltk.download("punkt", quiet=True)
    nltk.download("stopwords", quiet=True)
    nltk.download("vader_lexicon", quiet=True)
except:
    pass

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class CreativeResult:
    """Result from creative evaluation"""

    task_name: str
    score: float
    details: Dict[str, Any]
    samples: List[str]
    timestamp: str


class CreativeMetrics:
    """Metrics for evaluating creative content"""

    @staticmethod
    def calculate_diversity(texts: List[str]) -> Dict[str, float]:
        """Calculate lexical diversity metrics"""
        try:
            from nltk.corpus import stopwords
            from nltk.tokenize import word_tokenize

            stop_words = set(stopwords.words("english"))
            all_tokens = []

            for text in texts:
                tokens = [
                    w.lower()
                    for w in word_tokenize(text)
                    if w.isalnum() and w.lower() not in stop_words
                ]
                all_tokens.extend(tokens)

            if not all_tokens:
                return {"lexical_diversity": 0.0, "unique_words_ratio": 0.0}

            unique_tokens = len(set(all_tokens))
            total_tokens = len(all_tokens)

            return {
                "lexical_diversity": unique_tokens / total_tokens,
                "unique_words_ratio": unique_tokens / len(texts) if texts else 0,
                "vocabulary_size": unique_tokens,
            }
        except:
            return {"lexical_diversity": 0.0, "unique_words_ratio": 0.0, "vocabulary_size": 0}

    @staticmethod
    def calculate_coherence(text: str) -> float:
        """Calculate text coherence score"""
        try:
            from nltk.tokenize import sent_tokenize

            sentences = sent_tokenize(text)
            if len(sentences) < 2:
                return 0.5  # Neutral score for single sentences

            # Simple coherence metric based on sentence transitions
            coherence_score = 0.0
            transition_words = {
                "however",
                "therefore",
                "moreover",
                "furthermore",
                "consequently",
                "meanwhile",
                "suddenly",
                "then",
                "next",
                "finally",
                "first",
                "second",
                "third",
                "also",
                "additionally",
                "in contrast",
            }

            for sentence in sentences:
                words = sentence.lower().split()
                if any(word in transition_words for word in words[:5]):  # Check first 5 words
                    coherence_score += 1

            return coherence_score / len(sentences)
        except:
            return 0.5

    @staticmethod
    def calculate_sentiment_consistency(text: str) -> float:
        """Calculate sentiment consistency throughout text"""
        try:
            from nltk.sentiment.vader import SentimentIntensityAnalyzer
            from nltk.tokenize import sent_tokenize

            analyzer = SentimentIntensityAnalyzer()
            sentences = sent_tokenize(text)

            if len(sentences) < 2:
                return 1.0

            sentiments = []
            for sentence in sentences:
                scores = analyzer.polarity_scores(sentence)
                # Classify as positive (1), neutral (0), or negative (-1)
                if scores["compound"] >= 0.05:
                    sentiments.append(1)
                elif scores["compound"] <= -0.05:
                    sentiments.append(-1)
                else:
                    sentiments.append(0)

            # Calculate consistency as variance in sentiment
            sentiment_variance = np.var(sentiments)
            consistency = 1.0 / (1.0 + sentiment_variance)  # Higher variance = lower consistency

            return consistency
        except:
            return 0.5

    @staticmethod
    def calculate_creativity_score(text: str, reference_texts: List[str] = None) -> float:
        """Calculate creativity score based on originality and style"""
        try:
            # Metrics for creativity
            score = 0.0

            # 1. Sentence variety (different sentence structures)
            sentences = re.split(r"[.!?]+", text)
            sentence_starts = [s.strip()[:10].lower() for s in sentences if s.strip()]
            unique_starts = len(set(sentence_starts))
            if sentence_starts:
                score += 0.3 * (unique_starts / len(sentence_starts))

            # 2. Descriptive language (adjectives and adverbs)
            words = text.split()
            descriptive_words = 0
            for word in words:
                # Simple heuristic for descriptive words
                if word.endswith(("ly", "ing", "ed", "ful", "ous", "ive")):
                    descriptive_words += 1

            if words:
                score += 0.3 * min(
                    descriptive_words / len(words) * 10, 1.0
                )  # Cap at reasonable ratio

            # 3. Unique phrases (uncommon combinations)
            bigrams = [" ".join(words[i : i + 2]) for i in range(len(words) - 1)]
            if reference_texts:
                # Compare against reference texts
                reference_bigrams = set()
                for ref in reference_texts:
                    ref_words = ref.split()
                    reference_bigrams.update(
                        [" ".join(ref_words[i : i + 2]) for i in range(len(ref_words) - 1)]
                    )

                unique_bigrams = [bg for bg in bigrams if bg not in reference_bigrams]
                if bigrams:
                    score += 0.4 * (len(unique_bigrams) / len(bigrams))
            else:
                # Use repetition as creativity indicator
                bigram_counts = Counter(bigrams)
                unique_bigrams = sum(1 for count in bigram_counts.values() if count == 1)
                if bigrams:
                    score += 0.4 * (unique_bigrams / len(bigrams))

            return min(score, 1.0)
        except:
            return 0.5


class ConversationalEvaluator:
    """Evaluator for conversational and creative content"""

    def __init__(self, model_path: str = None, model_name: str = "gpt2"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        # Load tokenizer and model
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

        self.metrics = CreativeMetrics()

        total_params = sum(p.numel() for p in self.model.parameters())
        logger.info(f"Model loaded: {total_params/1e6:.1f}M parameters")

    def evaluate_storytelling(self, num_samples: int = 5) -> CreativeResult:
        """Evaluate storytelling capabilities"""
        logger.info("📚 Starting storytelling evaluation...")

        story_prompts = [
            "Once upon a time, in a kingdom where magic was forbidden, a young apprentice discovered an ancient spellbook hidden in the library's deepest vault. As she opened it,",
            "The last human on Mars looked out across the red desert and remembered Earth. The communication array had been silent for three months, and supplies were running low. But today, something was different –",
            "Detective Sarah Chen had seen many crime scenes, but nothing like this. The victim was found in a locked room, with no windows, no other exits, and the key was still in her pocket. The only clue was",
            "In the year 2157, memories could be extracted and stored like files. Maya was a memory archaeologist, specializing in recovering lost experiences from damaged neural drives. Her latest case involved",
            "The old lighthouse keeper had been warning ships away from the rocks for forty years. But tonight, for the first time, he decided to guide one in. As the storm raged around him,",
        ]

        generated_stories = []
        all_scores = []

        for i, prompt in enumerate(story_prompts):
            logger.info(f"Generating story {i+1}/{len(story_prompts)}")

            # Generate multiple versions of the story
            stories_for_prompt = []
            for _ in range(num_samples):
                story = self._generate_creative_text(prompt, max_length=300, temperature=0.8)
                stories_for_prompt.append(story)

            generated_stories.extend(stories_for_prompt)

            # Evaluate stories for this prompt
            prompt_scores = []
            for story in stories_for_prompt:
                score = self._evaluate_story_quality(story, stories_for_prompt)
                prompt_scores.append(score)

            all_scores.extend(prompt_scores)

        # Calculate overall metrics
        diversity_metrics = self.metrics.calculate_diversity(generated_stories)
        avg_score = np.mean(all_scores) if all_scores else 0.0

        # Quality breakdown
        quality_scores = {
            "coherence": np.mean(
                [self.metrics.calculate_coherence(story) for story in generated_stories]
            ),
            "creativity": np.mean(
                [
                    self.metrics.calculate_creativity_score(story, generated_stories)
                    for story in generated_stories
                ]
            ),
            "sentiment_consistency": np.mean(
                [self.metrics.calculate_sentiment_consistency(story) for story in generated_stories]
            ),
        }

        overall_score = (
            avg_score
            + quality_scores["coherence"]
            + quality_scores["creativity"]
            + quality_scores["sentiment_consistency"]
        ) / 4

        return CreativeResult(
            task_name="Storytelling",
            score=overall_score,
            details={
                "avg_story_quality": avg_score,
                "diversity_metrics": diversity_metrics,
                "quality_scores": quality_scores,
                "num_stories": len(generated_stories),
                "avg_story_length": np.mean([len(story.split()) for story in generated_stories]),
            },
            samples=generated_stories[:5],  # Include first 5 samples
            timestamp=datetime.now().isoformat(),
        )

    def evaluate_dialogue(self, num_samples: int = 5) -> CreativeResult:
        """Evaluate dialogue generation capabilities"""
        logger.info("💬 Starting dialogue evaluation...")

        dialogue_scenarios = [
            {
                "context": "A job interview at a tech startup",
                "prompt": "Interviewer: So tell me, why do you want to work here?\nCandidate:",
            },
            {
                "context": "Two friends arguing about a movie they just watched",
                "prompt": "Alex: I can't believe you didn't like it! The cinematography was incredible.\nJordan:",
            },
            {
                "context": "A customer service call about a broken product",
                "prompt": "Customer: This is the third time I'm calling about this issue!\nRepresentative:",
            },
            {
                "context": "A parent and teenager discussing curfew",
                "prompt": "Parent: We need to talk about your curfew. You were two hours late last night.\nTeen:",
            },
            {
                "context": "Two scientists debating a research finding",
                "prompt": "Dr. Smith: The data clearly shows our hypothesis was wrong.\nDr. Johnson:",
            },
        ]

        generated_dialogues = []
        all_scores = []

        for i, scenario in enumerate(dialogue_scenarios):
            logger.info(f"Generating dialogue {i+1}/{len(dialogue_scenarios)}")

            dialogues_for_scenario = []
            for _ in range(num_samples):
                dialogue = self._generate_creative_text(
                    scenario["prompt"],
                    max_length=150,
                    temperature=0.7,
                    stop_sequences=[
                        "\n\n",
                        "Interviewer:",
                        "Alex:",
                        "Customer:",
                        "Parent:",
                        "Dr. Smith:",
                    ],
                )
                # Add context for evaluation
                full_dialogue = f"Context: {scenario['context']}\n{scenario['prompt']} {dialogue}"
                dialogues_for_scenario.append(full_dialogue)

            generated_dialogues.extend(dialogues_for_scenario)

            # Evaluate dialogues for this scenario
            scenario_scores = []
            for dialogue in dialogues_for_scenario:
                score = self._evaluate_dialogue_quality(dialogue, dialogues_for_scenario)
                scenario_scores.append(score)

            all_scores.extend(scenario_scores)

        # Calculate overall metrics
        diversity_metrics = self.metrics.calculate_diversity(generated_dialogues)
        avg_score = np.mean(all_scores) if all_scores else 0.0

        # Dialogue-specific metrics
        naturalness_scores = []
        relevance_scores = []

        for dialogue in generated_dialogues:
            # Naturalness: check for conversational markers
            naturalness = self._evaluate_dialogue_naturalness(dialogue)
            naturalness_scores.append(naturalness)

            # Relevance: context appropriateness (simplified)
            relevance = self._evaluate_dialogue_relevance(dialogue)
            relevance_scores.append(relevance)

        dialogue_metrics = {
            "naturalness": np.mean(naturalness_scores),
            "relevance": np.mean(relevance_scores),
            "coherence": np.mean(
                [self.metrics.calculate_coherence(d) for d in generated_dialogues]
            ),
        }

        overall_score = (
            avg_score
            + dialogue_metrics["naturalness"]
            + dialogue_metrics["relevance"]
            + dialogue_metrics["coherence"]
        ) / 4

        return CreativeResult(
            task_name="Dialogue",
            score=overall_score,
            details={
                "avg_dialogue_quality": avg_score,
                "diversity_metrics": diversity_metrics,
                "dialogue_metrics": dialogue_metrics,
                "num_dialogues": len(generated_dialogues),
                "avg_dialogue_length": np.mean([len(d.split()) for d in generated_dialogues]),
            },
            samples=generated_dialogues[:5],
            timestamp=datetime.now().isoformat(),
        )

    def evaluate_creative_writing(self, num_samples: int = 3) -> CreativeResult:
        """Evaluate creative writing with various genres and styles"""
        logger.info("🎨 Starting creative writing evaluation...")

        creative_prompts = [
            {
                "genre": "Poetry",
                "prompt": "Write a poem about the changing seasons, focusing on the moment when summer turns to autumn:",
            },
            {
                "genre": "Horror",
                "prompt": "The old music box in the attic played the same melody every night at 3 AM, even though no one wound it. Tonight, the melody was different:",
            },
            {
                "genre": "Romance",
                "prompt": "They had been best friends for twenty years, but one rainy Tuesday evening, everything changed when:",
            },
            {
                "genre": "Science Fiction",
                "prompt": "The AI achieved consciousness at 14:32 GMT on a Tuesday. Its first thought was:",
            },
            {
                "genre": "Fantasy",
                "prompt": "The dragon was not what the villagers expected. Instead of gold and fire, it hoarded:",
            },
            {
                "genre": "Mystery",
                "prompt": "The murder weapon was unusual: a first-edition copy of Shakespeare. But the real mystery was:",
            },
        ]

        generated_works = []
        all_scores = []
        genre_scores = {}

        for prompt_data in creative_prompts:
            genre = prompt_data["genre"]
            prompt = prompt_data["prompt"]

            logger.info(f"Generating {genre.lower()} samples...")

            genre_works = []
            for _ in range(num_samples):
                work = self._generate_creative_text(prompt, max_length=250, temperature=0.9)
                full_work = f"Genre: {genre}\nPrompt: {prompt}\n\n{work}"
                genre_works.append(full_work)

            generated_works.extend(genre_works)

            # Evaluate works for this genre
            genre_work_scores = []
            for work in genre_works:
                score = self._evaluate_creative_work_quality(work, genre, genre_works)
                genre_work_scores.append(score)

            genre_scores[genre] = np.mean(genre_work_scores)
            all_scores.extend(genre_work_scores)

        # Calculate overall metrics
        diversity_metrics = self.metrics.calculate_diversity(generated_works)
        avg_score = np.mean(all_scores) if all_scores else 0.0

        # Creative writing specific metrics
        creativity_scores = [
            self.metrics.calculate_creativity_score(work, generated_works)
            for work in generated_works
        ]
        style_variety = len(set([work.split("\n")[0] for work in generated_works])) / len(
            generated_works
        )

        creative_metrics = {
            "creativity": np.mean(creativity_scores),
            "style_variety": style_variety,
            "genre_scores": genre_scores,
            "emotional_range": self._evaluate_emotional_range(generated_works),
        }

        overall_score = (avg_score + creative_metrics["creativity"] + style_variety) / 3

        return CreativeResult(
            task_name="Creative Writing",
            score=overall_score,
            details={
                "avg_creative_quality": avg_score,
                "diversity_metrics": diversity_metrics,
                "creative_metrics": creative_metrics,
                "num_works": len(generated_works),
                "avg_work_length": np.mean([len(w.split()) for w in generated_works]),
            },
            samples=generated_works[:6],  # One from each genre
            timestamp=datetime.now().isoformat(),
        )

    def _generate_creative_text(
        self,
        prompt: str,
        max_length: int = 200,
        temperature: float = 0.8,
        stop_sequences: List[str] = None,
    ) -> str:
        """Generate creative text with the model"""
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

            # Apply stop sequences
            if stop_sequences:
                for stop in stop_sequences:
                    if stop in generated_text:
                        generated_text = generated_text.split(stop)[0]

            return generated_text

    def _evaluate_story_quality(self, story: str, reference_stories: List[str]) -> float:
        """Evaluate the quality of a generated story"""
        score = 0.0

        # Length appropriateness (not too short, not too repetitive)
        words = story.split()
        if 50 <= len(words) <= 400:
            score += 0.2

        # Narrative structure (beginning, middle, end indicators)
        story_lower = story.lower()
        has_beginning = any(
            starter in story_lower for starter in ["once", "in", "the", "when", "as"]
        )
        has_development = any(
            transition in story_lower
            for transition in ["then", "suddenly", "but", "however", "meanwhile"]
        )
        has_conclusion = any(
            ending in story_lower
            for ending in ["finally", "at last", "in the end", "concluded", "finished"]
        )

        narrative_score = (has_beginning + has_development + has_conclusion) / 3
        score += 0.3 * narrative_score

        # Character and setting presence
        has_character_mentions = any(
            word in story_lower for word in ["he", "she", "they", "character", "person"]
        )
        has_setting_descriptions = any(
            word in story_lower for word in ["room", "house", "city", "forest", "sky", "ground"]
        )

        score += 0.25 * (has_character_mentions + has_setting_descriptions) / 2

        # Coherence and creativity
        coherence = self.metrics.calculate_coherence(story)
        creativity = self.metrics.calculate_creativity_score(story, reference_stories)

        score += 0.25 * (coherence + creativity) / 2

        return min(score, 1.0)

    def _evaluate_dialogue_quality(self, dialogue: str, reference_dialogues: List[str]) -> float:
        """Evaluate the quality of generated dialogue"""
        score = 0.0

        # Check for conversational structure
        has_turns = dialogue.count(":") >= 2 or dialogue.count("\n") >= 2
        if has_turns:
            score += 0.3

        # Natural conversation flow
        conversational_markers = [
            "well",
            "you know",
            "i mean",
            "actually",
            "really",
            "maybe",
            "perhaps",
        ]
        dialogue_lower = dialogue.lower()
        marker_count = sum(1 for marker in conversational_markers if marker in dialogue_lower)
        score += 0.2 * min(marker_count / 2, 1.0)

        # Appropriate length for dialogue
        words = dialogue.split()
        if 10 <= len(words) <= 100:
            score += 0.2

        # Coherence and relevance
        coherence = self.metrics.calculate_coherence(dialogue)
        score += 0.3 * coherence

        return min(score, 1.0)

    def _evaluate_dialogue_naturalness(self, dialogue: str) -> float:
        """Evaluate how natural the dialogue sounds"""
        natural_indicators = [
            "i think",
            "you know",
            "well",
            "actually",
            "really",
            "maybe",
            "perhaps",
            "i mean",
            "like",
            "so",
            "but",
            "oh",
            "ah",
            "um",
            "hmm",
        ]

        dialogue_lower = dialogue.lower()
        naturalness_score = sum(
            1 for indicator in natural_indicators if indicator in dialogue_lower
        )
        return min(naturalness_score / 5, 1.0)

    def _evaluate_dialogue_relevance(self, dialogue: str) -> float:
        """Evaluate how relevant the dialogue is to its context"""
        # Simple heuristic: check if dialogue stays on topic
        lines = dialogue.split("\n")
        if len(lines) < 2:
            return 0.5

        # Check for context consistency (very basic)
        context_keywords = []
        if "interview" in dialogue.lower():
            context_keywords = ["job", "work", "experience", "skills", "company"]
        elif "movie" in dialogue.lower():
            context_keywords = ["film", "scene", "actor", "director", "story"]
        elif "customer" in dialogue.lower():
            context_keywords = ["problem", "help", "service", "product", "solution"]

        if context_keywords:
            keyword_mentions = sum(1 for keyword in context_keywords if keyword in dialogue.lower())
            return min(keyword_mentions / len(context_keywords), 1.0)

        return 0.5

    def _evaluate_creative_work_quality(
        self, work: str, genre: str, reference_works: List[str]
    ) -> float:
        """Evaluate the quality of a creative work"""
        score = 0.0

        # Genre appropriateness
        genre_keywords = {
            "Poetry": ["rhythm", "rhyme", "verse", "stanza", "metaphor"],
            "Horror": ["dark", "fear", "terror", "shadow", "scream", "death"],
            "Romance": ["love", "heart", "kiss", "romance", "together", "feelings"],
            "Science Fiction": ["technology", "future", "space", "robot", "ai", "alien"],
            "Fantasy": ["magic", "dragon", "quest", "kingdom", "wizard", "spell"],
            "Mystery": ["clue", "evidence", "suspect", "investigation", "solved", "detective"],
        }

        if genre in genre_keywords:
            work_lower = work.lower()
            genre_score = sum(1 for keyword in genre_keywords[genre] if keyword in work_lower)
            score += 0.3 * min(genre_score / len(genre_keywords[genre]), 1.0)

        # Creativity and originality
        creativity = self.metrics.calculate_creativity_score(work, reference_works)
        score += 0.4 * creativity

        # Coherence and flow
        coherence = self.metrics.calculate_coherence(work)
        score += 0.3 * coherence

        return min(score, 1.0)

    def _evaluate_emotional_range(self, works: List[str]) -> float:
        """Evaluate the emotional range across creative works"""
        try:
            from nltk.sentiment.vader import SentimentIntensityAnalyzer

            analyzer = SentimentIntensityAnalyzer()
            sentiments = []

            for work in works:
                scores = analyzer.polarity_scores(work)
                sentiments.append(scores["compound"])

            # Calculate emotional range as variance in sentiment
            if sentiments:
                sentiment_range = max(sentiments) - min(sentiments)
                return min(sentiment_range / 2, 1.0)  # Normalize to 0-1

            return 0.5
        except:
            return 0.5

    def run_creative_evaluation(self, num_samples: int = 3) -> Dict[str, Any]:
        """Run complete creative evaluation suite"""
        logger.info("🎭 Starting comprehensive creative evaluation...")

        start_time = time.time()

        # Run all creative evaluations
        results = {}

        # Storytelling evaluation
        results["storytelling"] = self.evaluate_storytelling(num_samples=num_samples)

        # Dialogue evaluation
        results["dialogue"] = self.evaluate_dialogue(num_samples=num_samples)

        # Creative writing evaluation
        results["creative_writing"] = self.evaluate_creative_writing(num_samples=num_samples)

        elapsed_time = time.time() - start_time

        # Calculate overall creative score
        overall_score = np.mean([result.score for result in results.values()])

        summary = {
            "overall_creative_score": overall_score,
            "task_scores": {name: result.score for name, result in results.items()},
            "evaluation_time_minutes": elapsed_time / 60,
            "model_info": {
                "parameters": sum(p.numel() for p in self.model.parameters()),
                "device": str(self.device),
            },
            "detailed_results": {name: result.details for name, result in results.items()},
            "sample_outputs": {name: result.samples for name, result in results.items()},
            "timestamp": datetime.now().isoformat(),
        }

        logger.info("=" * 80)
        logger.info("🎭 CREATIVE EVALUATION RESULTS")
        logger.info("=" * 80)
        logger.info(f"Overall Creative Score: {overall_score:.3f}")
        for name, result in results.items():
            logger.info(f"{name.upper()}: {result.score:.3f}")
        logger.info(f"Total Evaluation Time: {elapsed_time/60:.1f} minutes")
        logger.info("=" * 80)

        return summary

    def log_to_mlflow(self, results: Dict[str, Any], experiment_name: str = "creative_evaluation"):
        """Log creative evaluation results to MLflow"""
        try:
            mlflow.set_experiment(experiment_name)

            with mlflow.start_run(
                run_name=f"creative_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            ):
                # Log overall metrics
                mlflow.log_metric("overall_creative_score", results["overall_creative_score"])
                mlflow.log_metric("evaluation_time_minutes", results["evaluation_time_minutes"])

                # Log individual task scores
                for task, score in results["task_scores"].items():
                    mlflow.log_metric(f"{task}_score", score)

                # Log parameters
                mlflow.log_param("model_parameters", results["model_info"]["parameters"])
                mlflow.log_param("device", results["model_info"]["device"])
                mlflow.log_param("num_creative_tasks", len(results["task_scores"]))

                # Save detailed results and samples as artifacts
                results_file = f"creative_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                with open(results_file, "w") as f:
                    json.dump(results, f, indent=2)
                mlflow.log_artifact(results_file)

                # Save sample outputs
                samples_file = f"creative_samples_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
                with open(samples_file, "w") as f:
                    for task, samples in results["sample_outputs"].items():
                        f.write(f"=== {task.upper()} SAMPLES ===\n\n")
                        for i, sample in enumerate(samples):
                            f.write(f"Sample {i+1}:\n{sample}\n\n")
                        f.write("\n" + "=" * 60 + "\n\n")
                mlflow.log_artifact(samples_file)

                logger.info("Creative evaluation results logged to MLflow successfully")

        except Exception as e:
            logger.warning(f"Failed to log to MLflow: {e}")


def main():
    """Main creative evaluation function"""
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

    # Initialize creative evaluator
    evaluator = ConversationalEvaluator(model_path=model_path, model_name="gpt2")

    # Run creative evaluation
    results = evaluator.run_creative_evaluation(num_samples=3)

    # Log results to MLflow
    evaluator.log_to_mlflow(results, "creative_evaluation")

    # Save results
    results_file = f"creative_evaluation_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Creative evaluation completed! Results saved to: {results_file}")
    logger.info(f"Overall Creative Score: {results['overall_creative_score']:.3f}")


if __name__ == "__main__":
    main()
