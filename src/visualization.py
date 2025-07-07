"""
Diffusion process visualization for Mercury model.
Shows how the model progressively refines responses through denoising.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Slider, Button
import torch
import torch.nn.functional as F
from typing import List, Dict, Optional, Tuple
import seaborn as sns
from pathlib import Path

from .models.mercury import MercuryModel
from .utils import ValidationError


class DiffusionVisualizer:
    """
    Visualizes the diffusion process step-by-step.
    Shows how noisy tokens are progressively refined into coherent text.
    """

    def __init__(
        self,
        model: MercuryModel,
        tokenizer,
        figsize: Tuple[int, int] = (15, 10),
        cmap: str = "viridis",
    ):
        """
        Initialize diffusion visualizer.

        Args:
            model: Mercury model instance
            tokenizer: Tokenizer for text conversion
            figsize: Figure size for plots
            cmap: Colormap for heatmaps
        """
        self.model = model
        self.tokenizer = tokenizer
        self.figsize = figsize
        self.cmap = cmap

        # Visualization state
        self.current_step = 0
        self.denoising_steps = []
        self.token_probabilities = []
        self.generated_tokens = []
        self.prompt_tokens = None

        # Interactive widgets
        self.fig = None
        self.axes = None
        self.step_slider = None
        self.play_button = None
        self.animation = None
        self.is_playing = False

    def capture_denoising_process(
        self,
        prompt_text: str,
        seq_len: int = 64,
        num_steps: int = 20,
        temperature: float = 1.0,
        save_all_steps: bool = True,
    ) -> Dict:
        """
        Capture the complete denoising process step by step.

        Args:
            prompt_text: Input prompt
            seq_len: Sequence length for generation
            num_steps: Number of denoising steps to visualize
            temperature: Sampling temperature
            save_all_steps: Whether to save intermediate steps

        Returns:
            Dictionary containing visualization data
        """
        device = next(self.model.parameters()).device

        # Tokenize prompt
        prompt_tokens = self.tokenizer.encode(prompt_text, return_tensors="pt")
        if prompt_tokens.shape[1] > seq_len // 2:
            prompt_tokens = prompt_tokens[:, : seq_len // 2]

        prompt_length = prompt_tokens.shape[1]
        self.prompt_tokens = prompt_tokens

        # Start from random noise
        current_tokens = torch.randint(
            0, self.model.vocab_size, (1, seq_len), device=device
        )
        current_tokens[:, :prompt_length] = prompt_tokens[:, :prompt_length]

        # Clear previous data
        self.denoising_steps = []
        self.token_probabilities = []
        self.generated_tokens = []

        # Denoising schedule
        step_size = max(1, self.model.timesteps // num_steps)
        timesteps_to_sample = list(range(self.model.timesteps - 1, 0, -step_size))

        print(f"Capturing {len(timesteps_to_sample)} denoising steps...")

        for i, t in enumerate(timesteps_to_sample):
            timestep_tensor = torch.full((1,), t, device=device, dtype=torch.long)

            with torch.no_grad():
                # Get model predictions
                predicted_logits = self.model(current_tokens, timestep_tensor)

                # Apply temperature
                if temperature != 1.0:
                    predicted_logits = predicted_logits / temperature

                # Get token probabilities
                probs = F.softmax(predicted_logits, dim=-1)

                # Sample new tokens
                new_tokens = torch.multinomial(
                    probs.view(-1, self.model.vocab_size), num_samples=1
                ).view(1, seq_len)

                # Preserve prompt
                new_tokens[:, :prompt_length] = prompt_tokens[:, :prompt_length]

                if save_all_steps:
                    # Save step data
                    step_data = {
                        "step": i,
                        "timestep": t,
                        "tokens": new_tokens.clone().cpu(),
                        "probabilities": probs.clone().cpu(),
                        "top_probs": torch.topk(probs, k=10, dim=-1),
                        "text": self._decode_tokens(new_tokens[0]),
                    }
                    self.denoising_steps.append(step_data)

                current_tokens = new_tokens

        # Final result
        final_text = self._decode_tokens(current_tokens[0])

        return {
            "prompt": prompt_text,
            "final_text": final_text,
            "num_steps": len(self.denoising_steps),
            "prompt_length": prompt_length,
            "seq_len": seq_len,
        }

    def _decode_tokens(self, tokens: torch.Tensor) -> str:
        """Safely decode tokens to text."""
        try:
            return self.tokenizer.decode(tokens, skip_special_tokens=True)
        except:
            # Fallback for mock tokenizers
            return " ".join([f"tok_{t.item()}" for t in tokens])

    def create_interactive_visualization(self, data: Dict):
        """
        Create interactive visualization with controls.

        Args:
            data: Visualization data from capture_denoising_process
        """
        if not self.denoising_steps:
            raise ValidationError(
                "No denoising steps captured. Run capture_denoising_process first."
            )

        # Set up the figure
        self.fig = plt.figure(figsize=self.figsize)
        self.fig.suptitle(
            f"Mercury Diffusion Process Visualization\nPrompt: '{data['prompt']}'",
            fontsize=14,
            fontweight="bold",
        )

        # Create grid layout
        gs = self.fig.add_gridspec(
            3, 2, height_ratios=[2, 1, 0.5], hspace=0.3, wspace=0.3
        )

        # Token probability heatmap
        self.ax_heatmap = self.fig.add_subplot(gs[0, :])

        # Text progression
        self.ax_text = self.fig.add_subplot(gs[1, 0])

        # Top token probabilities
        self.ax_probs = self.fig.add_subplot(gs[1, 1])

        # Controls
        self.ax_controls = self.fig.add_subplot(gs[2, :])

        # Initialize step slider
        self.step_slider = Slider(
            self.ax_controls,
            "Denoising Step",
            0,
            len(self.denoising_steps) - 1,
            valinit=0,
            valfmt="%d",
        )
        self.step_slider.on_changed(self._update_visualization)

        # Add play/pause button
        self.play_button = Button(plt.axes([0.02, 0.02, 0.1, 0.05]), "Play")
        self.play_button.on_clicked(self._toggle_animation)

        # Initial visualization
        self._update_visualization(0)

        return self.fig

    def _update_visualization(self, step_idx: int):
        """Update all visualization components for a given step."""
        step_idx = int(step_idx)
        if step_idx >= len(self.denoising_steps):
            return

        step_data = self.denoising_steps[step_idx]
        self.current_step = step_idx

        # Clear axes
        self.ax_heatmap.clear()
        self.ax_text.clear()
        self.ax_probs.clear()

        # 1. Token probability heatmap
        probs = step_data["probabilities"][0]  # Shape: (seq_len, vocab_size)

        # Show top 20 most probable tokens for visualization
        top_k = 20
        top_probs, top_indices = torch.topk(probs, k=top_k, dim=-1)

        # Create heatmap data
        heatmap_data = top_probs.numpy()

        im = self.ax_heatmap.imshow(
            heatmap_data.T, cmap=self.cmap, aspect="auto", interpolation="nearest"
        )

        self.ax_heatmap.set_title(
            f"Step {step_idx + 1}/{len(self.denoising_steps)} - "
            f"Token Probabilities (Top {top_k})\nTimestep: {step_data['timestep']}"
        )
        self.ax_heatmap.set_xlabel("Token Position")
        self.ax_heatmap.set_ylabel("Top Probable Tokens")

        # Add colorbar
        if not hasattr(self, "_colorbar"):
            self._colorbar = plt.colorbar(im, ax=self.ax_heatmap)

        # 2. Current text
        current_text = step_data["text"]
        prompt_text = self._decode_tokens(self.prompt_tokens[0])

        # Highlight prompt vs generated
        self.ax_text.text(
            0.02, 0.7, "Prompt:", fontweight="bold", transform=self.ax_text.transAxes
        )
        self.ax_text.text(
            0.02,
            0.5,
            prompt_text,
            fontsize=10,
            color="blue",
            transform=self.ax_text.transAxes,
            wrap=True,
        )

        self.ax_text.text(
            0.02,
            0.3,
            "Current Generation:",
            fontweight="bold",
            transform=self.ax_text.transAxes,
        )
        self.ax_text.text(
            0.02,
            0.1,
            current_text[len(prompt_text) :],
            fontsize=10,
            color="green",
            transform=self.ax_text.transAxes,
            wrap=True,
        )

        self.ax_text.set_title("Text Progression")
        self.ax_text.set_xlim(0, 1)
        self.ax_text.set_ylim(0, 1)
        self.ax_text.axis("off")

        # 3. Top token probabilities for current position
        # Show distribution for the last generated token
        last_pos = min(len(prompt_text.split()) + step_idx, probs.shape[0] - 1)
        pos_probs = probs[last_pos]
        top_5_probs, top_5_indices = torch.topk(pos_probs, k=5)

        # Get token strings (fallback for mock tokenizer)
        try:
            top_tokens = [self.tokenizer.decode([idx]) for idx in top_5_indices]
        except:
            top_tokens = [f"tok_{idx.item()}" for idx in top_5_indices]

        bars = self.ax_probs.bar(range(5), top_5_probs.numpy())
        self.ax_probs.set_xticks(range(5))
        self.ax_probs.set_xticklabels(top_tokens, rotation=45, ha="right")
        self.ax_probs.set_title(f"Top 5 Tokens at Position {last_pos}")
        self.ax_probs.set_ylabel("Probability")

        # Color bars by probability
        for bar, prob in zip(bars, top_5_probs):
            bar.set_color(plt.cm.viridis(prob.item()))

        # Refresh display
        self.fig.canvas.draw()

    def _toggle_animation(self, event):
        """Toggle animation play/pause."""
        if self.is_playing:
            if self.animation:
                self.animation.pause()
            self.play_button.label.set_text("Play")
            self.is_playing = False
        else:
            self.animation = animation.FuncAnimation(
                self.fig,
                self._animate_step,
                frames=len(self.denoising_steps),
                interval=1000,
                repeat=True,
            )
            self.play_button.label.set_text("Pause")
            self.is_playing = True

    def _animate_step(self, frame):
        """Animation function for automatic stepping."""
        self.step_slider.set_val(frame)
        return []

    def save_visualization_gif(
        self, output_path: str, fps: int = 2, quality: str = "medium"
    ):
        """
        Save the visualization as an animated GIF.

        Args:
            output_path: Path to save GIF
            fps: Frames per second
            quality: Animation quality ("low", "medium", "high")
        """
        if not self.denoising_steps:
            raise ValidationError("No visualization data to save")

        print(f"Creating animated GIF with {len(self.denoising_steps)} frames...")

        def animate(frame):
            self._update_visualization(frame)
            return []

        # Create animation
        anim = animation.FuncAnimation(
            self.fig,
            animate,
            frames=len(self.denoising_steps),
            interval=1000 // fps,
            repeat=True,
            blit=False,
        )

        # Save with different quality settings
        if quality == "high":
            writer = animation.PillowWriter(fps=fps, bitrate=1800)
        elif quality == "medium":
            writer = animation.PillowWriter(fps=fps, bitrate=1200)
        else:  # low
            writer = animation.PillowWriter(fps=fps, bitrate=600)

        anim.save(output_path, writer=writer)
        print(f"Saved visualization GIF to {output_path}")

    def create_static_summary(self, data: Dict, save_path: Optional[str] = None):
        """
        Create a static summary visualization showing key steps.

        Args:
            data: Visualization data
            save_path: Optional path to save the figure
        """
        if not self.denoising_steps:
            raise ValidationError("No denoising steps captured")

        # Select key steps to show
        num_steps_to_show = min(6, len(self.denoising_steps))
        step_indices = np.linspace(
            0, len(self.denoising_steps) - 1, num_steps_to_show, dtype=int
        )

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(
            f"Mercury Diffusion Process Summary\nPrompt: '{data['prompt']}'",
            fontsize=16,
            fontweight="bold",
        )

        axes = axes.flatten()

        for i, step_idx in enumerate(step_indices):
            if i >= len(axes):
                break

            step_data = self.denoising_steps[step_idx]
            ax = axes[i]

            # Show token probability heatmap for this step
            probs = step_data["probabilities"][0]
            top_k = 10
            top_probs, _ = torch.topk(probs, k=top_k, dim=-1)

            im = ax.imshow(top_probs.numpy().T, cmap=self.cmap, aspect="auto")
            ax.set_title(f"Step {step_idx + 1}\nTimestep: {step_data['timestep']}")
            ax.set_xlabel("Position")
            ax.set_ylabel("Top Tokens")

            # Add text below
            text = (
                step_data["text"][:100] + "..."
                if len(step_data["text"]) > 100
                else step_data["text"]
            )
            ax.text(
                0.5,
                -0.15,
                text,
                transform=ax.transAxes,
                ha="center",
                fontsize=8,
                wrap=True,
            )

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Saved static summary to {save_path}")

        return fig


class TokenEvolutionVisualizer:
    """
    Specialized visualizer for tracking how individual tokens evolve.
    """

    def __init__(self, model: MercuryModel, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def track_token_evolution(
        self, prompt_text: str, target_positions: List[int], num_steps: int = 20
    ) -> Dict:
        """
        Track how specific token positions evolve through denoising.

        Args:
            prompt_text: Input prompt
            target_positions: Token positions to track
            num_steps: Number of denoising steps

        Returns:
            Evolution data for visualization
        """
        device = next(self.model.parameters()).device
        seq_len = max(target_positions) + 10

        # Tokenize prompt
        prompt_tokens = self.tokenizer.encode(prompt_text, return_tensors="pt")
        prompt_length = prompt_tokens.shape[1]

        # Initialize tracking
        evolution_data = {pos: {"tokens": [], "probs": []} for pos in target_positions}

        # Start from noise
        current_tokens = torch.randint(
            0, self.model.vocab_size, (1, seq_len), device=device
        )
        current_tokens[:, :prompt_length] = prompt_tokens[:, :prompt_length]

        # Denoising steps
        step_size = max(1, self.model.timesteps // num_steps)
        timesteps = list(range(self.model.timesteps - 1, 0, -step_size))

        for t in timesteps:
            timestep_tensor = torch.full((1,), t, device=device, dtype=torch.long)

            with torch.no_grad():
                predicted_logits = self.model(current_tokens, timestep_tensor)
                probs = F.softmax(predicted_logits, dim=-1)

                # Track target positions
                for pos in target_positions:
                    if pos < seq_len:
                        token = current_tokens[0, pos].item()
                        prob_dist = probs[0, pos].cpu()

                        evolution_data[pos]["tokens"].append(token)
                        evolution_data[pos]["probs"].append(prob_dist)

                # Sample next tokens
                new_tokens = torch.multinomial(
                    probs.view(-1, self.model.vocab_size), num_samples=1
                ).view(1, seq_len)

                new_tokens[:, :prompt_length] = prompt_tokens[:, :prompt_length]
                current_tokens = new_tokens

        return evolution_data

    def visualize_token_evolution(
        self, evolution_data: Dict, save_path: Optional[str] = None
    ):
        """Create visualization of token evolution."""
        num_positions = len(evolution_data)
        fig, axes = plt.subplots(num_positions, 2, figsize=(15, 4 * num_positions))

        if num_positions == 1:
            axes = axes.reshape(1, -1)

        for i, (pos, data) in enumerate(evolution_data.items()):
            # Token sequence
            axes[i, 0].plot(data["tokens"], marker="o")
            axes[i, 0].set_title(f"Token Evolution at Position {pos}")
            axes[i, 0].set_xlabel("Denoising Step")
            axes[i, 0].set_ylabel("Token ID")
            axes[i, 0].grid(True)

            # Probability entropy
            entropies = []
            for prob_dist in data["probs"]:
                entropy = -torch.sum(prob_dist * torch.log(prob_dist + 1e-8)).item()
                entropies.append(entropy)

            axes[i, 1].plot(entropies, marker="s", color="red")
            axes[i, 1].set_title(f"Probability Entropy at Position {pos}")
            axes[i, 1].set_xlabel("Denoising Step")
            axes[i, 1].set_ylabel("Entropy")
            axes[i, 1].grid(True)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")

        return fig


def create_diffusion_demo(
    model: MercuryModel,
    tokenizer,
    prompt: str = "The future of AI is",
    output_dir: str = "visualizations",
    interactive: bool = True,
) -> Dict:
    """
    Create a complete diffusion visualization demo.

    Args:
        model: Mercury model
        tokenizer: Tokenizer
        prompt: Input prompt
        output_dir: Directory to save outputs
        interactive: Whether to show interactive visualization

    Returns:
        Dictionary with visualization results
    """
    # Create output directory
    Path(output_dir).mkdir(exist_ok=True)

    # Create visualizer
    visualizer = DiffusionVisualizer(model, tokenizer)

    # Capture denoising process
    print("Capturing diffusion process...")
    data = visualizer.capture_denoising_process(
        prompt_text=prompt, seq_len=32, num_steps=15, temperature=0.8
    )

    print(f"Generated text: {data['final_text']}")

    # Create static summary
    print("Creating static summary...")
    summary_fig = visualizer.create_static_summary(
        data, save_path=f"{output_dir}/diffusion_summary.png"
    )

    # Save animated GIF
    print("Creating animated visualization...")
    if interactive:
        interactive_fig = visualizer.create_interactive_visualization(data)
        plt.show()

    # Create GIF
    if not interactive:
        fig = visualizer.create_interactive_visualization(data)
        visualizer.save_visualization_gif(
            f"{output_dir}/diffusion_animation.gif", fps=2, quality="medium"
        )
        plt.close(fig)

    # Token evolution analysis
    print("Analyzing token evolution...")
    token_viz = TokenEvolutionVisualizer(model, tokenizer)
    prompt_len = len(tokenizer.encode(prompt))
    target_positions = [prompt_len, prompt_len + 2, prompt_len + 4]

    evolution_data = token_viz.track_token_evolution(
        prompt, target_positions, num_steps=15
    )

    evolution_fig = token_viz.visualize_token_evolution(
        evolution_data, save_path=f"{output_dir}/token_evolution.png"
    )

    if not interactive:
        plt.close(evolution_fig)

    return {
        "data": data,
        "output_dir": output_dir,
        "files_created": [
            f"{output_dir}/diffusion_summary.png",
            f"{output_dir}/diffusion_animation.gif",
            f"{output_dir}/token_evolution.png",
        ],
    }
