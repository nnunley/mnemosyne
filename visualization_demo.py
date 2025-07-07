#!/usr/bin/env python3
"""
Interactive demonstration of Mercury diffusion model visualization.
Shows how the model progressively refines its responses.
"""

import torch
import matplotlib
import matplotlib.pyplot as plt
import argparse
from pathlib import Path

# Set matplotlib backend for different environments
try:
    # Try interactive backend first
    matplotlib.use('TkAgg')
except:
    try:
        matplotlib.use('Qt5Agg')
    except:
        # Fallback to non-interactive
        matplotlib.use('Agg')
        print("Using non-interactive matplotlib backend")

from src.models.mercury import MercuryModel
from src.config import ModelConfig
from src.visualization import DiffusionVisualizer, TokenEvolutionVisualizer, create_diffusion_demo


class MockTokenizer:
    """Simple tokenizer for demo purposes when transformers isn't available."""
    
    def __init__(self, vocab_size=1000):
        self.vocab_size = vocab_size
        self.word_to_id = {}
        self.id_to_word = {}
        self._build_vocab()
    
    def _build_vocab(self):
        """Build a simple vocabulary."""
        # Common words for demo
        words = [
            "the", "a", "an", "and", "or", "but", "is", "are", "was", "were",
            "i", "you", "he", "she", "it", "we", "they", "me", "him", "her",
            "this", "that", "these", "those", "here", "there", "when", "where",
            "what", "who", "why", "how", "can", "will", "would", "should",
            "future", "ai", "technology", "computer", "machine", "learning",
            "model", "neural", "network", "data", "algorithm", "intelligence",
            "artificial", "deep", "training", "prediction", "analysis",
            "hello", "world", "example", "test", "demo", "sample", "code",
            "python", "torch", "tensor", "matrix", "vector", "probability"
        ]
        
        # Add words to vocabulary
        for i, word in enumerate(words):
            self.word_to_id[word] = i
            self.id_to_word[i] = word
        
        # Fill remaining slots with generated tokens
        for i in range(len(words), self.vocab_size):
            token = f"tok_{i}"
            self.word_to_id[token] = i
            self.id_to_word[i] = token
    
    def encode(self, text, return_tensors=None):
        """Encode text to token IDs."""
        words = text.lower().split()
        token_ids = []
        
        for word in words:
            # Remove punctuation
            clean_word = ''.join(c for c in word if c.isalpha())
            if clean_word in self.word_to_id:
                token_ids.append(self.word_to_id[clean_word])
            else:
                # Use hash for unknown words
                token_ids.append(hash(clean_word) % self.vocab_size)
        
        if return_tensors == "pt":
            return torch.tensor([token_ids])
        return token_ids
    
    def decode(self, token_ids, skip_special_tokens=True):
        """Decode token IDs to text."""
        if torch.is_tensor(token_ids):
            token_ids = token_ids.tolist()
        
        words = []
        for token_id in token_ids:
            if token_id in self.id_to_word:
                words.append(self.id_to_word[token_id])
            else:
                words.append(f"unk_{token_id}")
        
        return " ".join(words)


def setup_model_and_tokenizer():
    """Set up model and tokenizer for demo."""
    print("Setting up Mercury model...")
    
    # Create small model for faster demo
    config = ModelConfig(
        vocab_size=1000,
        d_model=256,
        num_layers=4,
        num_heads=8,
        max_seq_len=128,
        timesteps=50,
        schedule_type="cosine"
    )
    
    model = MercuryModel(config=config)
    model.eval()
    
    # Try to use real tokenizer, fallback to mock
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        print("Using GPT-2 tokenizer")
    except ImportError:
        tokenizer = MockTokenizer(vocab_size=config.vocab_size)
        print("Using mock tokenizer (install transformers for better results)")
    
    return model, tokenizer


def demo_basic_visualization():
    """Demonstrate basic diffusion visualization."""
    print("\n=== Basic Diffusion Visualization Demo ===")
    
    model, tokenizer = setup_model_and_tokenizer()
    
    # Create visualizer
    visualizer = DiffusionVisualizer(model, tokenizer, figsize=(12, 8))
    
    # Capture denoising process
    prompt = "The future of artificial intelligence"
    print(f"Prompt: '{prompt}'")
    print("Capturing denoising process...")
    
    data = visualizer.capture_denoising_process(
        prompt_text=prompt,
        seq_len=24,
        num_steps=10,
        temperature=0.8
    )
    
    print(f"Final generated text: {data['final_text']}")
    print(f"Captured {data['num_steps']} denoising steps")
    
    # Create static summary
    print("Creating static visualization...")
    fig = visualizer.create_static_summary(data)
    plt.tight_layout()
    plt.savefig("diffusion_summary_demo.png", dpi=150, bbox_inches='tight')
    print("Saved: diffusion_summary_demo.png")
    
    return visualizer, data


def demo_interactive_visualization():
    """Demonstrate interactive visualization with controls."""
    print("\n=== Interactive Visualization Demo ===")
    
    model, tokenizer = setup_model_and_tokenizer()
    visualizer = DiffusionVisualizer(model, tokenizer)
    
    # Different prompt for variety
    prompt = "Machine learning will transform"
    print(f"Prompt: '{prompt}'")
    
    data = visualizer.capture_denoising_process(
        prompt_text=prompt,
        seq_len=20,
        num_steps=12,
        temperature=0.7
    )
    
    print("Creating interactive visualization...")
    print("Controls:")
    print("- Use slider to navigate through denoising steps")
    print("- Click 'Play' button for automatic animation")
    print("- Close window to continue")
    
    try:
        fig = visualizer.create_interactive_visualization(data)
        plt.show()
    except Exception as e:
        print(f"Interactive mode not available: {e}")
        print("Creating static version instead...")
        fig = visualizer.create_static_summary(data)
        plt.savefig("interactive_demo_static.png", dpi=150, bbox_inches='tight')
        print("Saved: interactive_demo_static.png")


def demo_token_evolution():
    """Demonstrate token evolution tracking."""
    print("\n=== Token Evolution Demo ===")
    
    model, tokenizer = setup_model_and_tokenizer()
    
    # Create token evolution visualizer
    token_viz = TokenEvolutionVisualizer(model, tokenizer)
    
    prompt = "AI systems are becoming"
    print(f"Prompt: '{prompt}'")
    
    # Track specific positions
    prompt_tokens = tokenizer.encode(prompt)
    if hasattr(prompt_tokens, 'shape'):
        prompt_len = prompt_tokens.shape[1] if len(prompt_tokens.shape) > 1 else len(prompt_tokens)
    else:
        prompt_len = len(prompt_tokens)
    
    target_positions = [prompt_len, prompt_len + 1, prompt_len + 2]
    print(f"Tracking token evolution at positions: {target_positions}")
    
    evolution_data = token_viz.track_token_evolution(
        prompt_text=prompt,
        target_positions=target_positions,
        num_steps=15
    )
    
    print("Creating token evolution visualization...")
    fig = token_viz.visualize_token_evolution(evolution_data)
    plt.savefig("token_evolution_demo.png", dpi=150, bbox_inches='tight')
    print("Saved: token_evolution_demo.png")
    
    # Analyze results
    print("\nToken Evolution Analysis:")
    for pos, data in evolution_data.items():
        tokens = data["tokens"]
        print(f"Position {pos}: {len(set(tokens))} unique tokens explored")


def demo_complete_workflow():
    """Demonstrate complete visualization workflow."""
    print("\n=== Complete Visualization Workflow ===")
    
    model, tokenizer = setup_model_and_tokenizer()
    
    # Create output directory
    output_dir = "visualization_outputs"
    Path(output_dir).mkdir(exist_ok=True)
    
    # Run complete demo
    prompt = "Deep learning models can"
    print(f"Creating complete visualization for: '{prompt}'")
    
    results = create_diffusion_demo(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        output_dir=output_dir,
        interactive=False  # Set to True for interactive mode
    )
    
    print("\nWorkflow completed!")
    print(f"Output directory: {results['output_dir']}")
    print("Files created:")
    for file_path in results['files_created']:
        print(f"  - {file_path}")
    
    print(f"\nFinal generated text: {results['data']['final_text']}")


def demo_comparison():
    """Compare different prompts and settings."""
    print("\n=== Comparison Demo ===")
    
    model, tokenizer = setup_model_and_tokenizer()
    
    prompts = [
        "The weather today is",
        "Programming languages are",
        "Quantum computing will"
    ]
    
    fig, axes = plt.subplots(len(prompts), 1, figsize=(15, 5 * len(prompts)))
    if len(prompts) == 1:
        axes = [axes]
    
    for i, prompt in enumerate(prompts):
        print(f"Processing: '{prompt}'")
        
        visualizer = DiffusionVisualizer(model, tokenizer)
        data = visualizer.capture_denoising_process(
            prompt_text=prompt,
            seq_len=16,
            num_steps=8,
            temperature=0.8
        )
        
        # Get final step probabilities
        final_probs = visualizer.denoising_steps[-1]["probabilities"][0]
        top_probs, _ = torch.topk(final_probs, k=10, dim=-1)
        
        # Plot heatmap
        im = axes[i].imshow(top_probs.numpy().T, cmap='viridis', aspect='auto')
        axes[i].set_title(f"Final Probabilities: '{prompt}'")
        axes[i].set_xlabel("Position")
        axes[i].set_ylabel("Top Tokens")
        
        # Add generated text as subtitle
        axes[i].text(0.5, -0.1, f"Generated: {data['final_text']}", 
                    transform=axes[i].transAxes, ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig("comparison_demo.png", dpi=150, bbox_inches='tight')
    print("Saved: comparison_demo.png")


def main():
    """Main demo function."""
    parser = argparse.ArgumentParser(description="Mercury Diffusion Visualization Demo")
    parser.add_argument("--demo", choices=[
        "basic", "interactive", "evolution", "complete", "comparison", "all"
    ], default="all", help="Which demo to run")
    parser.add_argument("--interactive", action="store_true", 
                       help="Enable interactive mode (requires GUI)")
    
    args = parser.parse_args()
    
    print("🔥 Mercury Diffusion Model Visualization Demo 🔥")
    print("=" * 50)
    
    # Set interactive mode based on argument
    if args.interactive:
        try:
            matplotlib.use('TkAgg')
        except:
            print("Interactive mode not available, using static mode")
    
    try:
        if args.demo == "all":
            demo_basic_visualization()
            if args.interactive:
                demo_interactive_visualization()
            demo_token_evolution()
            demo_complete_workflow()
            demo_comparison()
        elif args.demo == "basic":
            demo_basic_visualization()
        elif args.demo == "interactive":
            demo_interactive_visualization()
        elif args.demo == "evolution":
            demo_token_evolution()
        elif args.demo == "complete":
            demo_complete_workflow()
        elif args.demo == "comparison":
            demo_comparison()
        
        print("\n🎉 Demo completed successfully!")
        print("\nGenerated visualization files:")
        print("- diffusion_summary_demo.png")
        print("- token_evolution_demo.png") 
        print("- comparison_demo.png")
        print("- visualization_outputs/ (directory with complete workflow)")
        
        if args.interactive:
            print("\nNote: Interactive visualizations were shown in separate windows")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        print("This is expected in demo mode without a trained model")
        print("The visualization framework is ready for use with trained models!")


if __name__ == "__main__":
    main()