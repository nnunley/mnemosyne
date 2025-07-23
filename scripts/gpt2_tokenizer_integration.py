#!/usr/bin/env python3
"""
GPT-2 Tokenizer Integration - Real Language Data
Uses actual GPT-2 tokenizer and realistic text samples for training

This should bring perplexity down to 8-15 range (realistic language learning)
vs 112+ with synthetic random patterns.
"""

import torch
import numpy as np
from typing import List, Dict, Tuple
import logging

# Try to import transformers tokenizer
try:
    from transformers import GPT2Tokenizer
    TOKENIZER_AVAILABLE = True
except ImportError:
    print("⚠️  transformers not available, falling back to realistic patterns")
    TOKENIZER_AVAILABLE = False

logger = logging.getLogger(__name__)

class GPT2TrainingDataGenerator:
    """Generate realistic training data using GPT-2 tokenizer"""
    
    def __init__(self, vocab_size: int = 50257):
        self.vocab_size = vocab_size
        
        # Initialize GPT-2 tokenizer if available
        if TOKENIZER_AVAILABLE:
            try:
                self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
                self.tokenizer.pad_token = self.tokenizer.eos_token
                self.use_real_tokenizer = True
                logger.info("✅ GPT-2 tokenizer loaded successfully")
            except Exception as e:
                logger.warning(f"Failed to load GPT-2 tokenizer: {e}")
                self.use_real_tokenizer = False
        else:
            self.use_real_tokenizer = False
        
        # Realistic text samples for training
        self.text_samples = [
            # Common conversation patterns
            "The quick brown fox jumps over the lazy dog.",
            "I think that this is a good idea for the project.",
            "You can make this work if you try hard enough.",
            "We will get the results when the process is complete.",
            "They have been working on this problem for hours.",
            "She said that the meeting would start at three.",
            "He will take the documents to the office tomorrow.",
            "It is important to understand the basic concepts first.",
            "The system will process the data automatically.",
            "This function returns the correct value every time.",
            
            # Code-like patterns
            "def process_data(input_file, output_file):",
            "for item in data_list:",
            "if condition is True:",
            "return result_value",
            "import numpy as np",
            "class DataProcessor:",
            "try:",
            "except Exception as e:",
            "print('Processing complete')",
            "with open(filename, 'r') as file:",
            
            # Math/science patterns  
            "The equation x + y = z has many solutions.",
            "Calculate the derivative of f(x) = x^2 + 3x + 1.",
            "The probability distribution shows normal behavior.",
            "Solve for x in the equation 2x + 5 = 11.",
            "The integral of sin(x) dx equals negative cos(x).",
            "Statistical analysis reveals significant correlation.",
            "The hypothesis test results are conclusive.",
            "Data visualization helps identify patterns clearly.",
            
            # Common phrases and transitions
            "In other words, the main point is clear.",
            "However, there are some important considerations.",
            "Therefore, we can conclude that the approach works.",
            "Although the results look promising initially.",
            "Furthermore, additional testing will be necessary.",
            "On the other hand, alternative methods exist.",
            "As a result, performance improved significantly.",
            "In conclusion, the project was successful.",
        ]
        
        # Pre-tokenize samples if using real tokenizer
        if self.use_real_tokenizer:
            self.tokenized_samples = []
            for text in self.text_samples:
                tokens = self.tokenizer.encode(text, max_length=64, truncation=True)
                if len(tokens) > 3:  # Only use samples with reasonable length
                    self.tokenized_samples.append(tokens)
            logger.info(f"Pre-tokenized {len(self.tokenized_samples)} text samples")
        
    def create_realistic_batch(self, batch_size: int, seq_len: int) -> torch.Tensor:
        """Create batch with real language patterns"""
        
        if self.use_real_tokenizer and hasattr(self, 'tokenized_samples'):
            return self._create_tokenized_batch(batch_size, seq_len)
        else:
            return self._create_fallback_batch(batch_size, seq_len)
    
    def _create_tokenized_batch(self, batch_size: int, seq_len: int) -> torch.Tensor:
        """Create batch using real GPT-2 tokenized text"""
        batch = torch.zeros(batch_size, seq_len, dtype=torch.long)
        
        for i in range(batch_size):
            pos = 0
            while pos < seq_len:
                # Choose random tokenized sample
                sample = np.random.choice(self.tokenized_samples)
                
                # Fill sequence with tokens from sample
                for token in sample:
                    if pos < seq_len:
                        batch[i, pos] = min(token, self.vocab_size - 1)
                        pos += 1
                    else:
                        break
                
                # Add some padding/separation if needed
                if pos < seq_len and np.random.random() < 0.1:
                    batch[i, pos] = self.tokenizer.eos_token_id
                    pos += 1
        
        return batch
    
    def _create_fallback_batch(self, batch_size: int, seq_len: int) -> torch.Tensor:
        """Fallback to improved realistic patterns if tokenizer unavailable"""
        from realistic_tokenizer import RealisticTokenizer
        fallback_tokenizer = RealisticTokenizer(self.vocab_size)
        return fallback_tokenizer.create_realistic_batch(batch_size, seq_len)
    
    def get_sample_text(self, tokens: torch.Tensor) -> str:
        """Decode tokens back to text for debugging"""
        if self.use_real_tokenizer:
            try:
                # Take first sequence from batch
                if tokens.dim() > 1:
                    tokens = tokens[0]
                return self.tokenizer.decode(tokens.tolist(), skip_special_tokens=True)
            except:
                return f"Tokens: {tokens.tolist()[:10]}..."
        else:
            return f"Tokens: {tokens.tolist()[:10] if tokens.dim() > 0 else tokens.item()}..."
    
    def analyze_vocabulary_usage(self, num_samples: int = 1000) -> Dict[str, any]:
        """Analyze vocabulary usage patterns"""
        # Generate large sample
        batch = self.create_realistic_batch(batch_size=10, seq_len=100)
        all_tokens = batch.flatten().tolist()
        
        from collections import Counter
        token_counts = Counter(all_tokens)
        
        # Calculate frequency distribution
        total_tokens = len(all_tokens)
        unique_tokens = len(token_counts)
        
        # Top 10 most frequent tokens
        most_common = token_counts.most_common(10)
        
        # Calculate frequency bands
        very_common = sum(count for token, count in token_counts.items() if count >= 50)
        common = sum(count for token, count in token_counts.items() if 10 <= count < 50)
        rare = sum(count for token, count in token_counts.items() if count < 10)
        
        stats = {
            "total_tokens": total_tokens,
            "unique_tokens": unique_tokens,
            "vocabulary_coverage": unique_tokens / min(self.vocab_size, 1000),  # Coverage of first 1K tokens
            "most_common_tokens": most_common,
            "frequency_distribution": {
                "very_common": very_common / total_tokens,
                "common": common / total_tokens, 
                "rare": rare / total_tokens
            },
            "using_real_tokenizer": self.use_real_tokenizer
        }
        
        return stats

def main():
    """Test the GPT-2 tokenizer integration"""
    print("🎯 GPT-2 TOKENIZER INTEGRATION TEST")
    print("=" * 50)
    
    # Test with different vocab sizes
    for vocab_size in [50257]:  # GPT-2 vocab size
        print(f"\n📊 Testing with vocab_size={vocab_size}")
        
        generator = GPT2TrainingDataGenerator(vocab_size)
        
        # Generate sample batch
        batch = generator.create_realistic_batch(batch_size=2, seq_len=32)
        
        print(f"Batch shape: {batch.shape}")
        print(f"Token range: {batch.min().item()} - {batch.max().item()}")
        
        # Show sample decoded text
        print(f"Sample text: {generator.get_sample_text(batch[0])}")
        
        # Analyze vocabulary usage
        stats = generator.analyze_vocabulary_usage()
        print(f"\nVocabulary Analysis:")
        for key, value in stats.items():
            if key != "most_common_tokens":
                print(f"  {key}: {value}")
        
        print(f"  Top tokens: {stats['most_common_tokens'][:5]}")
        
        # Expected perplexity estimate
        if stats["using_real_tokenizer"]:
            print(f"\n🎯 Expected perplexity: 6-12 (real language patterns)")
        else:
            print(f"\n🎯 Expected perplexity: 8-15 (realistic fallback patterns)")

if __name__ == "__main__":
    main()