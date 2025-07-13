"""
Advanced infilling capabilities for SEDD models.

Based on SEDD paper Section 4.3: "Infilling with Discrete Diffusion Models"
Implements arbitrary position infilling using Bayes rule conditioning without
requiring special training data or modified architectures.
"""

import logging
import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .sedd_sampling import DiscreteTweedie, SEDDSampler

logger = logging.getLogger(__name__)


class BayesianInfiller:
    """
    Implements Bayesian infilling using the SEDD conditional generation formula.

    Uses Bayes rule: p(x_Ω̄|x_Ω = y) ∝ p(x_Ω̄ = z', x_Ω = y) / p(x_Ω̄ = z, x_Ω = y)
    where Ω is the observed positions and Ω̄ is positions to fill.
    """

    def __init__(self, sedd_sampler: SEDDSampler, temperature: float = 1.0):
        self.sampler = sedd_sampler
        self.temperature = temperature

    def infill_sequence(
        self,
        sequence: Tensor,
        mask: Tensor,
        num_candidates: int = 5,
        return_scores: bool = False,
        device: Optional[torch.device] = None,
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """
        Fill masked positions in a sequence using Bayesian conditioning.

        Args:
            sequence: Input sequence [seq_len] with some positions to fill
            mask: Boolean mask [seq_len] where True = positions to fill
            num_candidates: Number of candidate completions to consider
            return_scores: Whether to return log probabilities
            device: Device to run on

        Returns:
            Completed sequence [seq_len] or (sequence, log_probs)
        """
        if device is None:
            device = sequence.device

        # Expand to batch format
        sequence = sequence.unsqueeze(0).to(device)  # [1, seq_len]
        mask = mask.unsqueeze(0).to(device)  # [1, seq_len]

        # Generate multiple candidates
        candidates = []
        log_probs = []

        for _ in range(num_candidates):
            # Sample a completion
            completion = self.sampler.sample_conditional(
                condition=sequence, mask=mask, device=device
            )

            # Compute log probability of this completion
            log_prob = self._compute_conditional_log_prob(completion, sequence, mask, device)

            candidates.append(completion)
            log_probs.append(log_prob)

        # Select best candidate
        log_probs = torch.stack(log_probs)
        best_idx = torch.argmax(log_probs).item()
        best_sequence = candidates[best_idx].squeeze(0)

        if return_scores:
            return best_sequence, log_probs
        else:
            return best_sequence

    def _compute_conditional_log_prob(
        self, completion: Tensor, condition: Tensor, mask: Tensor, device: torch.device
    ) -> Tensor:
        """
        Compute log p(completion | condition) using the score network.

        This is an approximation since we don't have the exact likelihood,
        but we can use the learned scores as a proxy.
        """
        batch_size, seq_len = completion.shape

        # Use mid-diffusion time to get reasonable scores
        t = torch.full((batch_size,), 0.5, device=device)

        # Get scores for the completion
        scores = self.sampler.score_network(completion, t)

        # Compute log probability as average score for filled positions
        filled_scores = scores[mask].mean()

        return filled_scores / self.temperature


class MiddleOutGenerator:
    """
    Implements middle-out generation strategy.

    Generates text by starting from a central seed and expanding outward,
    demonstrating SEDD's ability to generate in arbitrary order.
    """

    def __init__(self, sedd_sampler: SEDDSampler):
        self.sampler = sedd_sampler

    def generate_middle_out(
        self,
        seed_tokens: Tensor,
        target_length: int,
        device: torch.device,
        expansion_strategy: str = "balanced",
    ) -> Tuple[Tensor, List[Tensor]]:
        """
        Generate sequence by expanding from central seed tokens.

        Args:
            seed_tokens: Central tokens to expand from [seed_len]
            target_length: Target final sequence length
            device: Device to run on
            expansion_strategy: "balanced", "left_first", or "right_first"

        Returns:
            (final_sequence, trajectory) showing expansion steps
        """
        seed_len = len(seed_tokens)

        if target_length <= seed_len:
            return seed_tokens[:target_length], [seed_tokens[:target_length]]

        # Initialize sequence with padding
        sequence = torch.full((target_length,), -1, dtype=torch.long, device=device)

        # Place seed in the middle
        start_pos = (target_length - seed_len) // 2
        sequence[start_pos : start_pos + seed_len] = seed_tokens.to(device)

        # Track which positions are filled
        filled = torch.zeros(target_length, dtype=torch.bool, device=device)
        filled[start_pos : start_pos + seed_len] = True

        trajectory = [sequence.clone()]

        # Expand outward
        while not filled.all():
            # Choose next position to fill based on strategy
            next_pos = self._choose_next_position(filled, expansion_strategy)

            if next_pos is None:
                break

            # Create mask for just this position
            mask = torch.zeros_like(filled)
            mask[next_pos] = True

            # Fill this position
            # Replace unfilled positions with random tokens for conditioning
            condition = sequence.clone()
            unfilled_mask = ~filled
            if unfilled_mask.any():
                random_tokens = torch.randint(
                    0, self.sampler.vocab_size, (unfilled_mask.sum(),), device=device
                )
                condition[unfilled_mask] = random_tokens

            # Generate completion for this position
            completion = self.sampler.sample_conditional(
                condition=condition.unsqueeze(0), mask=mask.unsqueeze(0), device=device
            )

            # Update sequence
            sequence[next_pos] = completion[0, next_pos]
            filled[next_pos] = True

            trajectory.append(sequence.clone())

        return sequence, trajectory

    def _choose_next_position(self, filled: Tensor, strategy: str) -> Optional[int]:
        """Choose next position to fill based on expansion strategy."""
        unfilled = (~filled).nonzero(as_tuple=True)[0]

        if len(unfilled) == 0:
            return None

        if strategy == "balanced":
            # Find unfilled positions adjacent to filled ones
            adjacent = []
            for pos in unfilled:
                if pos > 0 and filled[pos - 1]:
                    adjacent.append(pos.item())
                elif pos < len(filled) - 1 and filled[pos + 1]:
                    adjacent.append(pos.item())

            if adjacent:
                # Choose randomly from adjacent positions
                return adjacent[torch.randint(len(adjacent), (1,)).item()]
            else:
                # No adjacent positions, choose randomly
                return unfilled[torch.randint(len(unfilled), (1,))].item()

        elif strategy == "left_first":
            return unfilled[0].item()

        elif strategy == "right_first":
            return unfilled[-1].item()

        else:
            raise ValueError(f"Unknown strategy: {strategy}")


class AdvancedInfillingDemo:
    """
    Demonstration class showcasing advanced infilling capabilities.
    """

    def __init__(self, sedd_sampler: SEDDSampler):
        self.sampler = sedd_sampler
        self.infiller = BayesianInfiller(sedd_sampler)
        self.middle_out = MiddleOutGenerator(sedd_sampler)

    def demo_code_completion(self, device: torch.device) -> Dict[str, Tensor]:
        """Demo: Complete missing parts of code snippets."""
        print("🔧 Code Completion Demo")

        # Simulate tokenized code with missing parts
        # In practice, you'd use a real tokenizer
        vocab_size = self.sampler.vocab_size

        # Create a "function signature" with missing body
        function_start = torch.randint(0, vocab_size, (5,), device=device)  # "def func():"
        missing_body = torch.full((8,), -1, device=device)  # Missing function body
        function_end = torch.randint(0, vocab_size, (3,), device=device)  # "return x"

        sequence = torch.cat([function_start, missing_body, function_end])
        mask = torch.cat(
            [
                torch.zeros(5, dtype=torch.bool),
                torch.ones(8, dtype=torch.bool),  # Fill the body
                torch.zeros(3, dtype=torch.bool),
            ]
        ).to(device)

        print(f"Original: {sequence}")
        print(f"Mask (fill): {mask}")

        completed = self.infiller.infill_sequence(sequence, mask, device=device)
        print(f"Completed: {completed}")

        return {"original": sequence, "mask": mask, "completed": completed}

    def demo_middle_out_generation(self, device: torch.device) -> Dict[str, List[Tensor]]:
        """Demo: Generate text middle-out from a seed phrase."""
        print("\n🎯 Middle-Out Generation Demo")

        # Start with a central concept
        seed = torch.randint(0, self.sampler.vocab_size, (3,), device=device)
        target_length = 12

        print(f"Seed tokens: {seed}")
        print(f"Target length: {target_length}")

        final_seq, trajectory = self.middle_out.generate_middle_out(
            seed, target_length, device, expansion_strategy="balanced"
        )

        print(f"Final sequence: {final_seq}")
        print(f"Generation steps: {len(trajectory)}")

        for i, step in enumerate(trajectory):
            print(f"  Step {i}: {step}")

        return {"seed": seed, "trajectory": trajectory, "final": final_seq}

    def demo_arbitrary_patterns(self, device: torch.device) -> Dict[str, Tensor]:
        """Demo: Fill arbitrary missing patterns."""
        print("\n🎨 Arbitrary Pattern Infilling Demo")

        patterns = {
            "every_other": [True, False, True, False, True, False, True, False],
            "beginning_end": [True, True, False, False, False, False, True, True],
            "center_gap": [False, False, False, True, True, True, False, False],
            "random_holes": [True, False, True, True, False, True, False, True],
        }

        results = {}

        for pattern_name, mask_pattern in patterns.items():
            print(f"\n  Pattern: {pattern_name}")

            # Create sequence with known and unknown parts
            full_length = len(mask_pattern)
            sequence = torch.randint(0, self.sampler.vocab_size, (full_length,), device=device)
            mask = torch.tensor(mask_pattern, dtype=torch.bool, device=device)

            # Set masked positions to placeholder value
            original = sequence.clone()
            sequence[mask] = -1

            print(f"    Input:     {sequence}")
            print(f"    Mask:      {mask}")

            completed = self.infiller.infill_sequence(sequence, mask, device=device)
            print(f"    Completed: {completed}")

            results[pattern_name] = {
                "original": original,
                "input": sequence.clone(),
                "mask": mask,
                "completed": completed,
            }

        return results

    def run_all_demos(self, device: torch.device) -> Dict[str, any]:
        """Run all infilling demonstrations."""
        print("🚀 SEDD Advanced Infilling Demonstrations")
        print("=" * 50)

        results = {}

        try:
            results["code_completion"] = self.demo_code_completion(device)
            results["middle_out"] = self.demo_middle_out_generation(device)
            results["arbitrary_patterns"] = self.demo_arbitrary_patterns(device)

            print("\n" + "=" * 50)
            print("✅ All infilling demos completed successfully!")

        except Exception as e:
            print(f"\n❌ Demo failed: {e}")
            import traceback

            traceback.print_exc()

        return results


def create_infilling_system(
    sedd_sampler: SEDDSampler, infilling_config: Optional[Dict] = None
) -> AdvancedInfillingDemo:
    """
    Factory function to create complete infilling system.

    Args:
        sedd_sampler: Trained SEDD sampler
        infilling_config: Configuration for infilling parameters

    Returns:
        Configured infilling demonstration system
    """
    if infilling_config is None:
        infilling_config = {"temperature": 1.0}

    return AdvancedInfillingDemo(sedd_sampler)


# Example usage and testing
if __name__ == "__main__":
    # This would typically use a trained model
    print("Testing infilling components...")

    # Mock components for testing
    class MockScoreNetwork:
        def __init__(self, vocab_size):
            self.vocab_size = vocab_size

        def __call__(self, input_ids, time):
            batch_size, seq_len = input_ids.shape
            return torch.rand(batch_size, seq_len, self.vocab_size)

    class MockTransitionMatrix:
        def __init__(self, vocab_size):
            self.vocab_size = vocab_size

        def get_stationary_distribution(self):
            return torch.ones(self.vocab_size) / self.vocab_size

    vocab_size = 20
    device = torch.device("cpu")

    # Create mock sampler
    score_network = MockScoreNetwork(vocab_size)
    transition_matrix = MockTransitionMatrix(vocab_size)

    from .sedd_sampling import SEDDSampler

    sampler = SEDDSampler(
        score_network=score_network,
        transition_matrix=transition_matrix,
        vocab_size=vocab_size,
        num_steps=5,  # Small for testing
    )

    # Test infilling system
    infilling_system = create_infilling_system(sampler)
    results = infilling_system.run_all_demos(device)

    print("Infilling system test completed!")
