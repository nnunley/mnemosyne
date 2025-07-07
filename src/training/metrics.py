"""
Training metrics for Mercury diffusion model.
Provides accuracy, precision, recall, F1 score, and other evaluation metrics.
Includes comprehensive LLM evaluation metrics: BLEU, ROUGE, BERTScore, perplexity variants, etc.
"""

import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from dataclasses import dataclass
from collections import defaultdict, Counter
import math
import re


@dataclass
class MetricResult:
    """Container for metric computation results."""
    
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    perplexity: float
    top_k_accuracy: Dict[int, float]
    token_accuracy: float
    sequence_accuracy: float
    
    # Additional LLM metrics
    bleu_score: Optional[float] = None
    rouge_scores: Optional[Dict[str, float]] = None
    meteor_score: Optional[float] = None
    bertscore: Optional[Dict[str, float]] = None
    
    # Perplexity variants
    adjusted_perplexity: Optional[float] = None
    bits_per_character: Optional[float] = None
    
    # Diversity metrics
    distinct_1: Optional[float] = None
    distinct_2: Optional[float] = None
    distinct_4: Optional[float] = None
    self_bleu: Optional[float] = None
    
    # Coherence metrics
    repetition_rate: Optional[float] = None
    avg_sentence_length: Optional[float] = None
    vocab_usage: Optional[float] = None
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary for logging."""
        result = {
            'accuracy': self.accuracy,
            'precision': self.precision,
            'recall': self.recall,
            'f1_score': self.f1_score,
            'perplexity': self.perplexity,
            'token_accuracy': self.token_accuracy,
            'sequence_accuracy': self.sequence_accuracy,
        }
        
        # Add top-k accuracies
        for k, acc in self.top_k_accuracy.items():
            result[f'top_{k}_accuracy'] = acc
            
        # Add optional metrics
        if self.bleu_score is not None:
            result['bleu_score'] = self.bleu_score
        
        if self.rouge_scores is not None:
            result.update(self.rouge_scores)
            
        if self.meteor_score is not None:
            result['meteor_score'] = self.meteor_score
            
        if self.bertscore is not None:
            result.update(self.bertscore)
            
        if self.adjusted_perplexity is not None:
            result['adjusted_perplexity'] = self.adjusted_perplexity
            
        if self.bits_per_character is not None:
            result['bits_per_character'] = self.bits_per_character
            
        # Diversity metrics
        for metric in ['distinct_1', 'distinct_2', 'distinct_4', 'self_bleu']:
            value = getattr(self, metric)
            if value is not None:
                result[metric] = value
                
        # Coherence metrics
        for metric in ['repetition_rate', 'avg_sentence_length', 'vocab_usage']:
            value = getattr(self, metric)
            if value is not None:
                result[metric] = value
            
        return result


class MetricsCalculator:
    """
    Calculates various metrics for language model evaluation.
    Handles both token-level and sequence-level metrics.
    """
    
    def __init__(self, vocab_size: int, ignore_index: int = -100, top_k_values: List[int] = None):
        """
        Initialize metrics calculator.
        
        Args:
            vocab_size: Size of vocabulary
            ignore_index: Index to ignore in calculations (padding tokens)
            top_k_values: List of k values for top-k accuracy (default: [1, 5, 10])
        """
        self.vocab_size = vocab_size
        self.ignore_index = ignore_index
        self.top_k_values = top_k_values or [1, 5, 10]
        
        # For accumulating metrics across batches
        self.reset()
    
    def reset(self):
        """Reset accumulated metrics."""
        self.total_samples = 0
        self.total_tokens = 0
        self.correct_tokens = 0
        self.correct_sequences = 0
        self.total_loss = 0.0
        
        # For precision/recall calculation
        self.true_positives = defaultdict(int)
        self.false_positives = defaultdict(int)
        self.false_negatives = defaultdict(int)
        
        # For top-k accuracy
        self.top_k_correct = {k: 0 for k in self.top_k_values}
    
    def update(self, logits: torch.Tensor, targets: torch.Tensor, loss: Optional[torch.Tensor] = None):
        """
        Update metrics with a batch of predictions and targets.
        
        Args:
            logits: Model logits [batch_size, seq_len, vocab_size]
            targets: Target token ids [batch_size, seq_len]
            loss: Optional loss value for perplexity calculation
        """
        batch_size, seq_len = targets.shape
        
        # Get predictions
        predictions = torch.argmax(logits, dim=-1)  # [batch_size, seq_len]
        
        # Create mask for valid tokens (not padding)
        valid_mask = (targets != self.ignore_index)
        
        # Token-level accuracy
        token_correct = (predictions == targets) & valid_mask
        self.correct_tokens += token_correct.sum().item()
        self.total_tokens += valid_mask.sum().item()
        
        # Sequence-level accuracy (all tokens in sequence must be correct)
        seq_correct = token_correct.all(dim=-1)  # [batch_size]
        self.correct_sequences += seq_correct.sum().item()
        self.total_samples += batch_size
        
        # Update precision/recall counts
        self._update_precision_recall(predictions, targets, valid_mask)
        
        # Update top-k accuracy
        self._update_top_k_accuracy(logits, targets, valid_mask)
        
        # Update loss for perplexity
        if loss is not None:
            self.total_loss += loss.item()
    
    def _update_precision_recall(self, predictions: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor):
        """Update precision and recall counts."""
        # Flatten tensors for easier calculation
        pred_flat = predictions[valid_mask].cpu().numpy()
        target_flat = targets[valid_mask].cpu().numpy()
        
        # Calculate per-class precision/recall
        for pred, target in zip(pred_flat, target_flat):
            if pred == target:
                self.true_positives[target] += 1
            else:
                self.false_positives[pred] += 1
                self.false_negatives[target] += 1
    
    def _update_top_k_accuracy(self, logits: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor):
        """Update top-k accuracy counts."""
        # Only consider valid tokens
        valid_logits = logits[valid_mask]  # [num_valid_tokens, vocab_size]
        valid_targets = targets[valid_mask]  # [num_valid_tokens]
        
        for k in self.top_k_values:
            # Get top-k predictions
            _, top_k_preds = torch.topk(valid_logits, k=min(k, self.vocab_size), dim=-1)
            
            # Check if target is in top-k predictions
            target_in_top_k = (valid_targets.unsqueeze(-1) == top_k_preds).any(dim=-1)
            self.top_k_correct[k] += target_in_top_k.sum().item()
    
    def compute(self) -> MetricResult:
        """
        Compute final metrics from accumulated statistics.
        
        Returns:
            MetricResult containing all computed metrics
        """
        if self.total_tokens == 0:
            # Return zero metrics if no data
            return MetricResult(
                accuracy=0.0,
                precision=0.0,
                recall=0.0,
                f1_score=0.0,
                perplexity=float('inf'),
                top_k_accuracy={k: 0.0 for k in self.top_k_values},
                token_accuracy=0.0,
                sequence_accuracy=0.0
            )
        
        # Token-level accuracy
        token_accuracy = self.correct_tokens / self.total_tokens
        
        # Sequence-level accuracy  
        sequence_accuracy = self.correct_sequences / self.total_samples if self.total_samples > 0 else 0.0
        
        # Overall accuracy (same as token accuracy for language modeling)
        accuracy = token_accuracy
        
        # Macro-averaged precision and recall
        precision = self._compute_macro_precision()
        recall = self._compute_macro_recall()
        
        # F1 score
        if precision + recall > 0:
            f1_score = 2 * (precision * recall) / (precision + recall)
        else:
            f1_score = 0.0
        
        # Perplexity
        if self.total_samples > 0:
            avg_loss = self.total_loss / self.total_samples
            perplexity = torch.exp(torch.tensor(avg_loss)).item()
        else:
            perplexity = float('inf')
        
        # Top-k accuracies
        top_k_accuracy = {}
        for k in self.top_k_values:
            top_k_accuracy[k] = self.top_k_correct[k] / self.total_tokens
        
        return MetricResult(
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1_score,
            perplexity=perplexity,
            top_k_accuracy=top_k_accuracy,
            token_accuracy=token_accuracy,
            sequence_accuracy=sequence_accuracy
        )
    
    def _compute_macro_precision(self) -> float:
        """Compute macro-averaged precision."""
        precisions = []
        
        for class_id in self.true_positives.keys():
            tp = self.true_positives[class_id]
            fp = self.false_positives[class_id]
            
            if tp + fp > 0:
                precision = tp / (tp + fp)
                precisions.append(precision)
        
        return np.mean(precisions) if precisions else 0.0
    
    def _compute_macro_recall(self) -> float:
        """Compute macro-averaged recall."""
        recalls = []
        
        for class_id in self.true_positives.keys():
            tp = self.true_positives[class_id]
            fn = self.false_negatives[class_id]
            
            if tp + fn > 0:
                recall = tp / (tp + fn)
                recalls.append(recall)
        
        return np.mean(recalls) if recalls else 0.0


class DiffusionMetrics:
    """
    Specialized metrics for diffusion models.
    Handles denoising accuracy and timestep-specific metrics.
    """
    
    def __init__(self, timesteps: int):
        """
        Initialize diffusion-specific metrics.
        
        Args:
            timesteps: Number of diffusion timesteps
        """
        self.timesteps = timesteps
        self.timestep_accuracies = defaultdict(list)
        self.timestep_losses = defaultdict(list)
    
    def update_timestep_metrics(self, timestep: int, accuracy: float, loss: float):
        """
        Update metrics for a specific timestep.
        
        Args:
            timestep: Current diffusion timestep
            accuracy: Accuracy at this timestep
            loss: Loss at this timestep
        """
        self.timestep_accuracies[timestep].append(accuracy)
        self.timestep_losses[timestep].append(loss)
    
    def compute_timestep_analysis(self) -> Dict[str, float]:
        """
        Compute timestep-specific analysis.
        
        Returns:
            Dictionary with timestep analysis results
        """
        results = {}
        
        # Average accuracy per timestep
        for t in range(self.timesteps):
            if t in self.timestep_accuracies:
                avg_acc = np.mean(self.timestep_accuracies[t])
                results[f'timestep_{t}_accuracy'] = avg_acc
        
        # Early vs late timestep comparison
        early_timesteps = list(range(0, self.timesteps // 4))
        late_timesteps = list(range(3 * self.timesteps // 4, self.timesteps))
        
        early_accs = []
        late_accs = []
        
        for t in early_timesteps:
            if t in self.timestep_accuracies:
                early_accs.extend(self.timestep_accuracies[t])
        
        for t in late_timesteps:
            if t in self.timestep_accuracies:
                late_accs.extend(self.timestep_accuracies[t])
        
        if early_accs and late_accs:
            results['early_timestep_accuracy'] = np.mean(early_accs)
            results['late_timestep_accuracy'] = np.mean(late_accs)
            results['timestep_accuracy_diff'] = np.mean(late_accs) - np.mean(early_accs)
        
        return results


def compute_batch_metrics(logits: torch.Tensor, targets: torch.Tensor, 
                         ignore_index: int = -100) -> Dict[str, float]:
    """
    Compute metrics for a single batch (for quick evaluation).
    
    Args:
        logits: Model logits [batch_size, seq_len, vocab_size]
        targets: Target token ids [batch_size, seq_len]
        ignore_index: Index to ignore in calculations
        
    Returns:
        Dictionary with computed metrics
    """
    calc = MetricsCalculator(vocab_size=logits.shape[-1], ignore_index=ignore_index)
    calc.update(logits, targets)
    result = calc.compute()
    return result.to_dict()


def compute_generation_metrics(generated_tokens: torch.Tensor, 
                              reference_tokens: torch.Tensor) -> Dict[str, float]:
    """
    Compute metrics for generated sequences vs reference.
    
    Args:
        generated_tokens: Generated token sequences [batch_size, seq_len]
        reference_tokens: Reference token sequences [batch_size, seq_len]
        
    Returns:
        Dictionary with generation metrics
    """
    batch_size, seq_len = generated_tokens.shape
    
    # Exact match accuracy
    exact_matches = (generated_tokens == reference_tokens).all(dim=-1)
    exact_match_rate = exact_matches.float().mean().item()
    
    # Token-level accuracy
    token_matches = (generated_tokens == reference_tokens)
    token_accuracy = token_matches.float().mean().item()
    
    # Prefix accuracy (how much of the beginning matches)
    prefix_accuracies = []
    for i in range(batch_size):
        gen_seq = generated_tokens[i]
        ref_seq = reference_tokens[i]
        
        # Find longest matching prefix
        prefix_len = 0
        for j in range(seq_len):
            if gen_seq[j] == ref_seq[j]:
                prefix_len += 1
            else:
                break
        
        prefix_accuracies.append(prefix_len / seq_len)
    
    avg_prefix_accuracy = np.mean(prefix_accuracies)
    
    return {
        'exact_match_rate': exact_match_rate,
        'token_accuracy': token_accuracy,
        'avg_prefix_accuracy': avg_prefix_accuracy,
        'avg_prefix_length': np.mean([acc * seq_len for acc in prefix_accuracies])
    }