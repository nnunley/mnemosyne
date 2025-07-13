"""
Simplified Surprise Policy Configuration

This module provides a streamlined surprise detection and memory management system
that maintains the core functionality while reducing complexity.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional


@dataclass
class SimplifiedSurpriseConfig:
    """Simplified surprise detection and memory management configuration."""

    # Core Surprise Detection
    surprise_method: Literal["unified", "adaptive"] = "unified"
    surprise_threshold: float = 0.5  # Single threshold, dynamically adjusted
    surprise_window: int = 128  # Context window for surprise calculation

    # Memory Management
    memory_priority: Literal["recency", "importance", "balanced"] = "balanced"
    memory_decay_rate: float = 0.95  # Single decay rate, adjusted by importance

    # Simple Content Categories (optional)
    use_content_awareness: bool = True
    content_boost: Dict[str, float] = field(
        default_factory=lambda: {
            "code": 1.2,  # 20% boost for code
            "factual": 1.1,  # 10% boost for facts
            "default": 1.0,  # No boost
        }
    )

    # Adaptive Settings
    enable_adaptation: bool = True
    adaptation_rate: float = 0.01  # How quickly thresholds adapt
    adaptation_window: int = 1000  # Tokens to consider for adaptation

    def get_effective_threshold(self, content_type: str = "default") -> float:
        """Get effective surprise threshold for content type."""
        if self.use_content_awareness and content_type in self.content_boost:
            # Lower threshold for boosted content (easier to store)
            return self.surprise_threshold / self.content_boost[content_type]
        return self.surprise_threshold

    def get_effective_decay(self, importance: float, content_type: str = "default") -> float:
        """Get effective decay rate based on importance and content type."""
        # Higher importance = slower decay
        base_decay = self.memory_decay_rate + (1 - self.memory_decay_rate) * importance * 0.5

        # Apply content boost if enabled
        if self.use_content_awareness and content_type in self.content_boost:
            boost = self.content_boost[content_type]
            # Higher boost = slower decay
            base_decay = base_decay + (1 - base_decay) * (boost - 1) * 0.5

        return min(0.99, base_decay)  # Cap at 0.99


@dataclass
class SimplifiedMnemosyneConfig:
    """Streamlined Titans configuration focusing on essential parameters."""

    # Model Architecture
    model_dim: int = 4096
    vocab_size: int = 128256
    num_layers: int = 32
    num_heads: int = 32

    # Memory System
    memory_dim: int = 2048
    memory_capacity: int = 1_000_000  # Total memory slots
    memory_layers: int = 4  # Simplified from 8

    # Surprise Policy
    surprise_config: SimplifiedSurpriseConfig = field(default_factory=SimplifiedSurpriseConfig)

    # Integration
    memory_integration: Literal["gate", "add", "concat"] = "gate"

    # Training
    learning_rate: float = 4e-4
    batch_size: int = 32

    # Efficiency
    use_flash_attention: bool = True
    gradient_checkpointing: bool = True

    @classmethod
    def small(cls):
        """Small configuration for testing."""
        return cls(
            model_dim=768, memory_dim=512, memory_capacity=10_000, num_layers=12, num_heads=12
        )

    @classmethod
    def medium(cls):
        """Medium configuration for experiments."""
        return cls(
            model_dim=2048, memory_dim=1024, memory_capacity=100_000, num_layers=24, num_heads=16
        )

    @classmethod
    def large(cls):
        """Large configuration for production."""
        return cls()  # Uses defaults which are the large settings


def migrate_from_complex_config(old_config) -> SimplifiedMnemosyneConfig:
    """Migrate from complex configuration to simplified version."""
    # Map old surprise method to new unified approach
    surprise_method = "adaptive" if old_config.memory_decay_adaptive else "unified"

    # Create simplified surprise config
    surprise_config = SimplifiedSurpriseConfig(
        surprise_method=surprise_method,
        surprise_threshold=old_config.surprise_threshold_medium,  # Use medium as default
        surprise_window=old_config.surprise_window_size,
        memory_decay_rate=old_config.memory_decay_base,
        enable_adaptation=old_config.memory_decay_adaptive,
    )

    # Map integration method
    integration_map = {"MAG": "gate", "MAC": "concat", "MAL": "add"}
    memory_integration = integration_map.get(old_config.integration_method, "gate")

    # Create simplified config
    return SimplifiedMnemosyneConfig(
        model_dim=old_config.model_dim,
        vocab_size=old_config.vocab_size,
        num_layers=old_config.num_attention_layers,
        num_heads=old_config.num_attention_heads,
        memory_dim=old_config.memory_dim,
        memory_capacity=old_config.memory_capacity,
        memory_layers=old_config.memory_num_layers,
        surprise_config=surprise_config,
        memory_integration=memory_integration,
        learning_rate=old_config.learning_rate,
        batch_size=old_config.batch_size,
        use_flash_attention=old_config.use_flash_attention,
        gradient_checkpointing=old_config.use_gradient_checkpointing,
    )


if __name__ == "__main__":
    # Example usage
    config = SimplifiedMnemosyneConfig.medium()
    print(f"Model config: {config.model_dim}D, {config.memory_capacity:,} memory slots")
    print(f"Surprise threshold: {config.surprise_config.surprise_threshold}")

    # Test content-aware thresholds
    print("\nEffective thresholds:")
    for content_type in ["code", "factual", "default"]:
        threshold = config.surprise_config.get_effective_threshold(content_type)
        print(f"  {content_type}: {threshold:.3f}")

    # Test importance-based decay
    print("\nEffective decay rates:")
    for importance in [0.1, 0.5, 0.9]:
        for content_type in ["code", "default"]:
            decay = config.surprise_config.get_effective_decay(importance, content_type)
            print(f"  importance={importance}, {content_type}: {decay:.3f}")
