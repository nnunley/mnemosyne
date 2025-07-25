#!/usr/bin/env python3
"""
Test and visualize different PWA methods
"""

import matplotlib.pyplot as plt
import numpy as np
from advanced_pwa_coordinator import CheckpointMetadata, PerformanceWeightedAverager


def create_test_checkpoints():
    """Create test checkpoints with varying performance"""
    checkpoints = [
        CheckpointMetadata(
            checkpoint_id="worker1_cp1",
            worker_id="gpu-0",
            loss=2.5,
            perplexity=12.18,
            memory_score=0.75,
            training_time=100,
            batches_processed=10,
            created_at=1000,
        ),
        CheckpointMetadata(
            checkpoint_id="worker2_cp1",
            worker_id="gpu-1",
            loss=3.2,
            perplexity=24.53,
            memory_score=0.65,
            training_time=95,
            batches_processed=10,
            created_at=1001,
        ),
        CheckpointMetadata(
            checkpoint_id="worker1_cp2",
            worker_id="gpu-0",
            loss=2.1,
            perplexity=8.17,
            memory_score=0.82,
            training_time=102,
            batches_processed=10,
            created_at=1002,
        ),
        CheckpointMetadata(
            checkpoint_id="worker2_cp2",
            worker_id="gpu-1",
            loss=2.8,
            perplexity=16.44,
            memory_score=0.70,
            training_time=98,
            batches_processed=10,
            created_at=1003,
        ),
        CheckpointMetadata(
            checkpoint_id="worker1_cp3",
            worker_id="gpu-0",
            loss=1.9,
            perplexity=6.69,
            memory_score=0.88,
            training_time=105,
            batches_processed=10,
            created_at=1004,
        ),
    ]
    return checkpoints


def visualize_pwa_methods():
    """Visualize different PWA weighting methods"""
    checkpoints = create_test_checkpoints()
    averager = PerformanceWeightedAverager()

    methods = ["loss_inverse", "perplexity_inverse", "exponential_loss", "combined", "adaptive"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, method in enumerate(methods):
        weights_dict = averager.calculate_weights(checkpoints, method)

        # Extract data for plotting
        checkpoint_ids = [cp.checkpoint_id for cp in checkpoints]
        losses = [cp.loss for cp in checkpoints]
        weights = [weights_dict[cp_id] for cp_id in checkpoint_ids]

        ax = axes[idx]

        # Create bar plot
        x = np.arange(len(checkpoint_ids))
        width = 0.35

        ax2 = ax.twinx()

        # Plot losses and weights
        bars1 = ax.bar(x - width / 2, losses, width, label="Loss", alpha=0.7, color="red")
        bars2 = ax2.bar(x + width / 2, weights, width, label="Weight", alpha=0.7, color="blue")

        ax.set_xlabel("Checkpoint")
        ax.set_ylabel("Loss", color="red")
        ax2.set_ylabel("Weight", color="blue")
        ax.set_title(f"PWA Method: {method}")
        ax.set_xticks(x)
        ax.set_xticklabels([cp_id.split("_")[-1] for cp_id in checkpoint_ids], rotation=45)

        ax.tick_params(axis="y", labelcolor="red")
        ax2.tick_params(axis="y", labelcolor="blue")

        # Add legend
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    # Use the last subplot for a comparison table
    ax = axes[-1]
    ax.axis("off")

    # Create comparison table
    table_data = []
    for method in methods:
        weights_dict = averager.calculate_weights(checkpoints, method)
        weights = [weights_dict[cp.checkpoint_id] for cp in checkpoints]
        avg_weight = np.mean(weights)
        std_weight = np.std(weights)
        max_weight = max(weights)
        min_weight = min(weights)
        table_data.append(
            [
                method,
                f"{avg_weight:.3f}",
                f"{std_weight:.3f}",
                f"{max_weight:.3f}",
                f"{min_weight:.3f}",
            ]
        )

    table = ax.table(
        cellText=table_data,
        colLabels=["Method", "Avg Weight", "Std Weight", "Max Weight", "Min Weight"],
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)

    plt.tight_layout()
    plt.savefig("/tmp/pwa_methods_comparison.png", dpi=150, bbox_inches="tight")
    print("Saved visualization to /tmp/pwa_methods_comparison.png")

    # Print detailed analysis
    print("\nDetailed PWA Method Analysis:")
    print("=" * 80)

    for method in methods:
        weights_dict = averager.calculate_weights(checkpoints, method)
        print(f"\n{method.upper()}:")
        print("-" * 40)

        for cp in checkpoints:
            weight = weights_dict[cp.checkpoint_id]
            print(
                f"{cp.checkpoint_id}: loss={cp.loss:.2f}, perplexity={cp.perplexity:.2f}, "
                f"weight={weight:.4f} ({weight*100:.1f}%)"
            )

        # Calculate effective loss after PWA
        effective_loss = sum(cp.loss * weights_dict[cp.checkpoint_id] for cp in checkpoints)
        effective_perplexity = sum(
            cp.perplexity * weights_dict[cp.checkpoint_id] for cp in checkpoints
        )
        print(f"\nEffective loss after PWA: {effective_loss:.3f}")
        print(f"Effective perplexity after PWA: {effective_perplexity:.3f}")


def simulate_pwa_convergence():
    """Simulate how different PWA methods affect convergence"""
    print("\n\nSimulating PWA Convergence Over Multiple Rounds:")
    print("=" * 80)

    averager = PerformanceWeightedAverager()
    methods = ["loss_inverse", "combined", "adaptive"]

    # Simulate multiple PWA rounds
    rounds = 10
    results = {method: {"losses": [], "perplexities": []} for method in methods}

    for method in methods:
        print(f"\n{method.upper()} convergence:")
        print("-" * 40)

        # Start with initial checkpoints
        current_loss = 3.0
        current_perplexity = 20.0

        for round_idx in range(rounds):
            # Create checkpoints with some variance
            checkpoints = []
            for i in range(5):
                # Workers have different learning rates
                worker_variance = np.random.normal(0, 0.2)
                loss = current_loss + worker_variance
                perplexity = np.exp(loss)

                checkpoints.append(
                    CheckpointMetadata(
                        checkpoint_id=f"round{round_idx}_cp{i}",
                        worker_id=f"gpu-{i%2}",
                        loss=loss,
                        perplexity=perplexity,
                        memory_score=0.7 + np.random.normal(0, 0.1),
                        training_time=100,
                        batches_processed=10,
                        created_at=round_idx * 1000 + i,
                    )
                )

            # Apply PWA
            weights_dict = averager.calculate_weights(checkpoints, method)

            # Calculate effective metrics
            effective_loss = sum(cp.loss * weights_dict[cp.checkpoint_id] for cp in checkpoints)
            effective_perplexity = sum(
                cp.perplexity * weights_dict[cp.checkpoint_id] for cp in checkpoints
            )

            results[method]["losses"].append(effective_loss)
            results[method]["perplexities"].append(effective_perplexity)

            # Update for next round (with some improvement)
            current_loss = effective_loss * 0.85  # 15% improvement per round
            current_perplexity = np.exp(current_loss)

            print(
                f"Round {round_idx + 1}: loss={effective_loss:.3f}, perplexity={effective_perplexity:.2f}"
            )

    # Plot convergence
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for method in methods:
        ax1.plot(results[method]["losses"], label=method, marker="o")
        ax2.plot(results[method]["perplexities"], label=method, marker="s")

    ax1.set_xlabel("PWA Round")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss Convergence with Different PWA Methods")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel("PWA Round")
    ax2.set_ylabel("Perplexity")
    ax2.set_title("Perplexity Convergence with Different PWA Methods")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("/tmp/pwa_convergence.png", dpi=150, bbox_inches="tight")
    print("\nSaved convergence plot to /tmp/pwa_convergence.png")


if __name__ == "__main__":
    print("Testing PWA Methods...")
    visualize_pwa_methods()
    simulate_pwa_convergence()

    print("\n\nKey Insights:")
    print("=" * 80)
    print("1. loss_inverse: Simple but effective, directly rewards low loss")
    print("2. perplexity_inverse: Similar to loss_inverse but on perplexity scale")
    print("3. exponential_loss: More aggressive weighting, strongly favors best checkpoints")
    print("4. combined: Balances multiple metrics, good for multi-objective optimization")
    print("5. adaptive: Rewards improvement over baseline, encourages exploration")
    print("\nRecommendation: Use 'combined' for balanced performance or 'adaptive' for")
    print("encouraging diverse exploration across workers.")
