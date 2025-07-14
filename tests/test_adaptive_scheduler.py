#!/usr/bin/env python3
"""
Test adaptive scheduler implementation for SEDD sampling.
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Add project root to path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.models.sedd_sampling import SEDDSampler
from src.models.discrete_diffusion import UniformTransitionMatrix


def test_adaptive_schedule():
    """Test that adaptive schedule works and has the expected properties."""
    
    # Create a dummy score network (not used for schedule testing)
    class DummyScoreNetwork:
        def __call__(self, x, t):
            return torch.zeros_like(x)
    
    # Create transition matrix
    vocab_size = 100
    transition_matrix = UniformTransitionMatrix(vocab_size=vocab_size)
    
    # Create samplers with different schedules
    num_steps = 100
    samplers = {}
    
    for schedule_type in ["linear", "cosine", "exponential", "adaptive"]:
        sampler = SEDDSampler(
            score_network=DummyScoreNetwork(),
            transition_matrix=transition_matrix,
            vocab_size=vocab_size,
            num_steps=num_steps,
            schedule=schedule_type,
            sampler_type="euler"
        )
        samplers[schedule_type] = sampler
    
    # Plot the schedules
    plt.figure(figsize=(10, 6))
    
    for name, sampler in samplers.items():
        schedule = sampler.schedule.numpy()
        plt.plot(schedule, label=name, linewidth=2)
    
    plt.xlabel('Step')
    plt.ylabel('Schedule Value')
    plt.title('SEDD Sampling Schedules')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save plot
    plt.savefig('adaptive_schedule_comparison.png', dpi=150)
    print("Saved schedule comparison plot to adaptive_schedule_comparison.png")
    
    # Verify adaptive schedule properties
    adaptive_schedule = samplers["adaptive"].schedule
    
    # 1. Should start at 1 and end at 0
    assert torch.isclose(adaptive_schedule[0], torch.tensor(1.0), atol=1e-6), \
        f"Adaptive schedule should start at 1.0, got {adaptive_schedule[0]}"
    assert torch.isclose(adaptive_schedule[-1], torch.tensor(0.0), atol=1e-6), \
        f"Adaptive schedule should end at 0.0, got {adaptive_schedule[-1]}"
    
    # 2. Should be monotonically decreasing
    diff = adaptive_schedule[1:] - adaptive_schedule[:-1]
    assert (diff <= 0).all(), "Adaptive schedule should be monotonically decreasing"
    
    # 3. Should have slower decay in the middle compared to linear
    linear_schedule = samplers["linear"].schedule
    mid_point = num_steps // 2
    
    # Adaptive should have higher values (slower decay) in the middle
    adaptive_mid = adaptive_schedule[mid_point-10:mid_point+10].mean()
    linear_mid = linear_schedule[mid_point-10:mid_point+10].mean()
    
    print(f"Adaptive schedule mid-point average: {adaptive_mid:.4f}")
    print(f"Linear schedule mid-point average: {linear_mid:.4f}")
    
    # The adaptive schedule focuses more on middle steps
    assert adaptive_mid > linear_mid, \
        "Adaptive schedule should spend more time in middle steps"
    
    print("✅ All adaptive schedule tests passed!")
    
    # Print schedule statistics
    print("\nSchedule Statistics:")
    for name, sampler in samplers.items():
        schedule = sampler.schedule
        print(f"\n{name.capitalize()} Schedule:")
        print(f"  Start: {schedule[0]:.4f}")
        print(f"  End: {schedule[-1]:.4f}")
        print(f"  Mean: {schedule.mean():.4f}")
        print(f"  Std: {schedule.std():.4f}")
        
        # Calculate "acceleration" (second derivative approximation)
        if len(schedule) > 2:
            accel = schedule[:-2] - 2*schedule[1:-1] + schedule[2:]
            print(f"  Max acceleration: {accel.abs().max():.4f}")


if __name__ == "__main__":
    test_adaptive_schedule()