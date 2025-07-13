"""
Titans-Augmented Diffusion Model Configuration System

This module provides comprehensive configuration for all components of the
Mnemosyne diffusion model, including model architecture, memory system,
surprise detection, training, and evaluation settings.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional


@dataclass
class MnemosyneConfig:
    """Main configuration for Mnemosyne diffusion model."""

    # Model Architecture
    model_dim: int = 4096
    num_attention_layers: int = 32
    num_attention_heads: int = 32
    attention_window_size: int = 4096
    vocab_size: int = 128256
    max_position_embeddings: int = 2_000_000
    hidden_act: str = "gelu"
    layer_norm_eps: float = 1e-5
    tie_word_embeddings: bool = True

    # Memory System
    memory_dim: int = 2048
    memory_num_layers: int = 8
    memory_capacity: int = 2_000_000  # Number of "slots" in memory
    memory_compression_ratio: int = 4
    memory_dropout: float = 0.1

    # Surprise Detection
    surprise_threshold_high: float = 0.8  # "Very surprising"
    surprise_threshold_medium: float = 0.5  # "Somewhat surprising"
    surprise_threshold_low: float = 0.2  # "Not surprising"
    surprise_computation_method: str = "gradient_norm"  # or "reconstruction_error" or "both"
    surprise_window_size: int = 128  # Tokens to consider for surprise
    surprise_smoothing_factor: float = 0.1  # Smooth surprise scores over time

    # Memory Update Policy
    memory_update_method: str = "adaptive"  # or "fixed" or "scheduled"
    memory_learning_rate: float = 0.01
    memory_decay_base: float = 0.99
    memory_decay_adaptive: bool = True
    memory_momentum: float = 0.9
    memory_update_frequency: int = 100  # Update every N tokens
    memory_gradient_clip: float = 1.0

    # Integration Strategy
    integration_method: Literal["MAC", "MAL", "MAG"] = "MAG"  # Memory as Gate
    integration_gate_bias: float = 0.0
    integration_temperature: float = 1.0
    integration_dropout: float = 0.1

    # Diffusion Process
    diffusion_timesteps: int = 1000
    noise_schedule: Literal["cosine", "linear", "quadratic"] = "cosine"
    beta_start: float = 0.0001
    beta_end: float = 0.02
    sampling_method: Literal["tweedie", "ddpm", "ddim"] = "tweedie"
    sampling_steps_min: int = 10
    sampling_steps_max: int = 1000
    sampling_eta: float = 0.0  # For DDIM

    # Training Configuration
    batch_size: int = 32
    micro_batch_size: int = 4
    learning_rate: float = 4e-4
    min_learning_rate: float = 1e-5
    warmup_steps: int = 2000
    weight_decay: float = 0.1
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    gradient_clip: float = 1.0
    mixed_precision: bool = True
    fp16_opt_level: str = "O2"
    gradient_accumulation_steps: int = 8

    # Loss Weights
    score_entropy_weight: float = 0.7
    mask_prediction_weight: float = 0.3
    memory_reconstruction_weight: float = 0.1
    memory_coherence_weight: float = 0.05
    kl_divergence_weight: float = 0.01

    # Hierarchical Processing (Mercury-style)
    use_hierarchical: bool = True
    coarse_layers: int = 8
    fine_layers: int = 24
    coarse_to_fine_ratio: float = 0.25
    hierarchical_dropout: float = 0.1

    # Efficiency Settings
    use_flash_attention: bool = True
    use_gradient_checkpointing: bool = True
    memory_sharding_gpus: int = 1
    compile_model: bool = True  # PyTorch 2.0 compile
    compile_mode: str = "max-autotune"
    use_fused_adam: bool = True
    use_apex: bool = False

    # Data Configuration
    max_seq_length: int = 4096
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    mask_token_id: int = 3

    # Evaluation Configuration
    eval_batch_size: int = 8
    eval_memory_retrieval: bool = True
    eval_long_range_coherence: bool = True
    eval_surprise_calibration: bool = True
    eval_generation_speed: bool = True
    eval_steps: int = 500

    # Checkpointing
    save_steps: int = 1000
    save_total_limit: int = 5
    checkpoint_dir: Path = Path("checkpoints/titans")
    resume_from_checkpoint: Optional[str] = None

    # Logging
    logging_steps: int = 10
    logging_first_step: bool = True
    report_to: List[str] = field(default_factory=lambda: ["tensorboard", "wandb"])
    run_name: Optional[str] = None

    # Distributed Training
    local_rank: int = -1
    distributed_backend: str = "nccl"
    world_size: int = 1
    ddp_find_unused_parameters: bool = False

    # Ray Configuration (if using Ray)
    use_ray: bool = True
    ray_address: Optional[str] = None
    ray_num_workers: int = 4
    ray_use_gpu: bool = True

    def __post_init__(self):
        """Validate configuration after initialization."""
        # Validate surprise thresholds
        assert (
            0
            <= self.surprise_threshold_low
            < self.surprise_threshold_medium
            < self.surprise_threshold_high
            <= 1.0
        )

        # Validate memory dimensions
        assert self.memory_dim <= self.model_dim

        # Validate batch sizes
        assert self.batch_size % self.micro_batch_size == 0

        # Create checkpoint directory if it doesn't exist
        self.checkpoint_dir = Path(self.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class SurprisePolicyConfig:
    """Fine-grained control over surprise detection and response."""

    # Surprise Computation Methods
    surprise_methods: List[str] = field(
        default_factory=lambda: ["gradient_norm", "reconstruction_error", "prediction_error"]
    )
    surprise_combination: Literal["weighted_average", "max", "learned"] = "weighted_average"
    surprise_weights: List[float] = field(default_factory=lambda: [0.5, 0.3, 0.2])

    # Adaptive Thresholds
    adaptive_thresholds: bool = True
    threshold_update_rate: float = 0.01
    threshold_momentum: float = 0.95
    threshold_window_size: int = 1000  # Tokens to consider for statistics

    # Per-Category Policies
    category_policies: Dict[str, Dict[str, float]] = field(
        default_factory=lambda: {
            "factual": {
                "threshold_high": 0.7,
                "threshold_low": 0.3,
                "storage_priority": 0.9,
                "decay_rate": 0.99,
            },
            "conversational": {
                "threshold_high": 0.8,
                "threshold_low": 0.4,
                "storage_priority": 0.5,
                "decay_rate": 0.95,
            },
            "code": {
                "threshold_high": 0.6,
                "threshold_low": 0.2,
                "storage_priority": 1.0,
                "decay_rate": 0.99,
            },
            "general": {
                "threshold_high": 0.75,
                "threshold_low": 0.35,
                "storage_priority": 0.7,
                "decay_rate": 0.97,
            },
        }
    )

    # Memory Allocation Policy
    allocation_strategy: Literal[
        "surprise_proportional", "fixed", "adaptive"
    ] = "surprise_proportional"
    high_surprise_allocation: float = 0.5  # 50% of memory for high surprise
    medium_surprise_allocation: float = 0.3  # 30% for medium
    low_surprise_allocation: float = 0.2  # 20% for low

    # Decay Policies
    decay_policy: Literal["exponential", "linear", "step", "adaptive"] = "exponential"
    decay_rates: Dict[str, float] = field(
        default_factory=lambda: {
            "high_surprise": 0.99,  # Decay slowly
            "medium_surprise": 0.95,  # Decay moderately
            "low_surprise": 0.90,  # Decay quickly
        }
    )

    # Advanced Settings
    use_importance_sampling: bool = True
    importance_temperature: float = 1.0
    surprise_history_size: int = 10000
    surprise_ema_alpha: float = 0.1  # Exponential moving average


@dataclass
class BenchmarkConfig:
    """Configuration for State-of-the-Art testing."""

    # Standard LLM Benchmarks
    run_mmlu: bool = True
    run_gsm8k: bool = True
    run_humaneval: bool = True
    run_hellaswag: bool = True
    run_arc: bool = True
    run_truthfulqa: bool = True

    # Long-Context Benchmarks
    run_scrolls: bool = True  # Long document tasks
    run_zeroscrolls: bool = True  # Zero-shot long context
    run_long_bench: bool = True  # Various long-context tasks
    run_infbench: bool = True  # Infinite context benchmark
    max_context_test: int = 2_000_000  # Test up to 2M tokens

    # Memory-Specific Benchmarks
    run_needle_haystack: bool = True
    needle_positions: List[float] = field(default_factory=lambda: [0.1, 0.25, 0.5, 0.75, 0.9])
    haystack_sizes: List[int] = field(
        default_factory=lambda: [1_000, 10_000, 100_000, 500_000, 1_000_000, 2_000_000]
    )
    needle_types: List[str] = field(
        default_factory=lambda: ["fact", "number", "code", "instruction"]
    )

    # Coherence Testing
    run_coherence_tests: bool = True
    coherence_distances: List[int] = field(
        default_factory=lambda: [100, 1_000, 10_000, 100_000, 1_000_000]
    )
    coherence_method: Literal["semantic_similarity", "perplexity_based", "both"] = "both"
    coherence_model: str = "sentence-transformers/all-mpnet-base-v2"

    # Speed Benchmarks
    measure_throughput: bool = True
    throughput_context_sizes: List[int] = field(
        default_factory=lambda: [1024, 4096, 16384, 65536, 262144, 1048576]
    )
    target_throughput: Dict[str, int] = field(
        default_factory=lambda: {
            "short": 500,  # tokens/sec for < 4K context
            "medium": 200,  # tokens/sec for 4K-64K context
            "long": 100,  # tokens/sec for 64K-256K context
            "ultra": 50,  # tokens/sec for > 256K context
        }
    )

    # Ablation Studies
    ablation_components: List[str] = field(
        default_factory=lambda: [
            "full_model",
            "memory_only",
            "attention_only",
            "no_surprise_detection",
            "fixed_decay",
            "no_hierarchical",
            "no_memory_update",
            "random_surprise",
        ]
    )

    # Benchmark Settings
    num_samples: int = 100  # Samples per benchmark
    seed: int = 42
    use_cache: bool = True
    cache_dir: Path = Path("benchmark_cache")
    output_dir: Path = Path("benchmark_results")
    save_predictions: bool = True
    save_metrics: bool = True


@dataclass
class DeploymentConfig:
    """Settings for production deployment."""

    # Model Serving
    serving_backend: Literal["ray_serve", "triton", "torchserve", "fastapi"] = "ray_serve"
    num_replicas: int = 4
    batch_timeout_ms: int = 50
    max_batch_size: int = 32
    max_concurrent_requests: int = 100

    # Memory Management
    memory_persistence: bool = True
    memory_checkpoint_interval: int = 10_000  # tokens
    memory_cache_size_gb: int = 32
    memory_eviction_policy: Literal["lru", "lfu", "fifo"] = "lru"

    # Model Optimization
    use_int8_quantization: bool = True
    use_torch_compile: bool = True
    compile_mode: str = "max-autotune"
    use_better_transformer: bool = True

    # API Configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 4
    enable_cors: bool = True
    api_key_required: bool = True
    rate_limit_per_minute: int = 60

    # Monitoring
    enable_monitoring: bool = True
    log_surprise_scores: bool = True
    log_memory_usage: bool = True
    log_generation_metrics: bool = True
    prometheus_port: int = 9090

    # Health Checks
    enable_health_checks: bool = True
    health_check_interval: int = 30  # seconds
    memory_usage_threshold: float = 0.9  # Alert if > 90% memory used

    # Security
    enable_ssl: bool = True
    ssl_cert_path: Optional[Path] = None
    ssl_key_path: Optional[Path] = None
    allowed_origins: List[str] = field(default_factory=lambda: ["*"])


@dataclass
class HyperparameterSearchConfig:
    """Configuration for hyperparameter optimization."""

    # Search Space Definition
    search_space: Dict[str, List] = field(
        default_factory=lambda: {
            # Memory dimensions
            "memory_dim": [512, 1024, 2048, 4096],
            "memory_layers": [4, 6, 8, 12],
            # Surprise thresholds
            "surprise_high": [0.6, 0.7, 0.8, 0.9],
            "surprise_low": [0.1, 0.2, 0.3, 0.4],
            # Learning rates
            "memory_lr": [0.001, 0.01, 0.1],
            "decay_rate": [0.9, 0.95, 0.99],
            # Integration strategies
            "integration": ["MAC", "MAL", "MAG"],
            "gate_temperature": [0.5, 1.0, 2.0],
            # Loss weights
            "score_weight": [0.5, 0.7, 0.9],
            "memory_weight": [0.05, 0.1, 0.2],
            # Hierarchical settings
            "coarse_layers": [4, 6, 8],
            "coarse_to_fine_ratio": [0.2, 0.25, 0.3],
        }
    )

    # Search Configuration
    search_method: Literal["bayesian", "grid", "random", "optuna"] = "bayesian"
    num_trials: int = 100
    num_parallel_trials: int = 4

    # Evaluation Settings
    optimization_target: str = "combined_score"
    metric_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "perplexity": 0.3,
            "long_context_retrieval": 0.3,
            "generation_speed": 0.2,
            "memory_efficiency": 0.2,
        }
    )

    # Early Stopping
    early_stopping_rounds: int = 10
    early_stopping_metric: str = "perplexity"
    early_stopping_mode: Literal["min", "max"] = "min"

    # Resource Management
    max_concurrent_trials: int = 4
    trial_gpu_limit: float = 0.5  # GPUs per trial
    trial_time_limit_hours: float = 2.0

    # Logging
    log_dir: Path = Path("hyperparam_search")
    save_all_trials: bool = True
    save_best_only: bool = False


def create_default_configs():
    """Create all default configuration objects."""
    return {
        "model": MnemosyneConfig(),
        "surprise": SurprisePolicyConfig(),
        "benchmark": BenchmarkConfig(),
        "deployment": DeploymentConfig(),
        "hyperparam": HyperparameterSearchConfig(),
    }


def load_config_from_file(config_path: Path) -> Dict:
    """Load configuration from JSON or YAML file."""
    import json

    import yaml

    if config_path.suffix == ".json":
        with open(config_path, "r") as f:
            config_dict = json.load(f)
    elif config_path.suffix in [".yaml", ".yml"]:
        with open(config_path, "r") as f:
            config_dict = yaml.safe_load(f)
    else:
        raise ValueError(f"Unsupported config file format: {config_path.suffix}")

    # Create config objects from dict
    configs = {}
    if "model" in config_dict:
        configs["model"] = MnemosyneConfig(**config_dict["model"])
    if "surprise" in config_dict:
        configs["surprise"] = SurprisePolicyConfig(**config_dict["surprise"])
    if "benchmark" in config_dict:
        configs["benchmark"] = BenchmarkConfig(**config_dict["benchmark"])
    if "deployment" in config_dict:
        configs["deployment"] = DeploymentConfig(**config_dict["deployment"])
    if "hyperparam" in config_dict:
        configs["hyperparam"] = HyperparameterSearchConfig(**config_dict["hyperparam"])

    return configs


def save_config_to_file(configs: Dict, config_path: Path):
    """Save configuration to JSON or YAML file."""
    import json
    from dataclasses import asdict

    import yaml

    # Convert configs to dict
    config_dict = {}
    for key, config in configs.items():
        config_dict[key] = asdict(config)

    if config_path.suffix == ".json":
        with open(config_path, "w") as f:
            json.dump(config_dict, f, indent=2, default=str)
    elif config_path.suffix in [".yaml", ".yml"]:
        with open(config_path, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False)
    else:
        raise ValueError(f"Unsupported config file format: {config_path.suffix}")


if __name__ == "__main__":
    # Example usage
    configs = create_default_configs()

    # Print model config
    print("Model Configuration:")
    print(f"  Model dim: {configs['model'].model_dim}")
    print(f"  Memory capacity: {configs['model'].memory_capacity:,}")
    print(f"  Integration method: {configs['model'].integration_method}")

    # Save to file
    save_config_to_file(configs, Path("mnemosyne_config.yaml"))
    print("\nConfiguration saved to mnemosyne_config.yaml")
