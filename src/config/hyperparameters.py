"""
Comprehensive Hyperparameter Management for Mnemosyne

Provides structured hyperparameter configurations for all model combinations:
- Standard models (Phase 1)
- Memory-enhanced models (Phase 2)
- Efficiency-optimized models (Phase 3)
- All combinations thereof

Includes MLflow integration and hyperparameter sweeps.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml


@dataclass
class ModelHyperparams:
    """Core model architecture hyperparameters."""

    vocab_size: int = 50257
    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    d_ff: int = 3072
    max_seq_len: int = 2048
    dropout: float = 0.1
    use_rotary_embeddings: bool = True
    use_flash_attention: bool = True


@dataclass
class DiffusionHyperparams:
    """Discrete diffusion hyperparameters."""

    max_timesteps: int = 1000
    schedule_type: str = "cosine"  # cosine, linear, absorbing
    absorbing_state: int = 0
    temperature: float = 1.0
    score_entropy_weight: float = 1.0
    ratio_estimation_type: str = "mlp"
    loss_type: str = "score_entropy"  # score_entropy, elbo, hybrid


@dataclass
class MemoryHyperparams:
    """Mnemosyne memory system hyperparameters."""

    use_memory: bool = False
    memory_layers: Optional[List[int]] = None
    memory_dim: int = 768
    memory_heads: int = 12
    max_memories: int = 1000
    memory_decay: float = 0.95
    surprise_threshold: float = 0.1
    learning_rate_memory: float = 1e-3
    enable_test_time_learning: bool = True
    memory_consolidation_steps: int = 100


@dataclass
class EfficiencyHyperparams:
    """Efficiency optimization hyperparameters (MLA + MoE)."""

    use_mla: bool = False
    use_moe: bool = False
    efficient_layers: Optional[List[int]] = None

    # MLA settings
    mla_latent_dim: Optional[int] = None  # Auto-computed if None
    mla_compression_ratio: float = 6.0  # d_model / latent_dim

    # MoE settings
    moe_n_experts: int = 8
    moe_top_k: int = 2
    moe_expert_dropout: float = 0.1
    moe_router_dropout: float = 0.1
    moe_load_balancing_weight: float = 0.01


@dataclass
class NeuroSymbolicHyperparams:
    """Neurosymbolic reasoning hyperparameters (Phase 4)."""

    use_neurosymbolic: bool = False
    neurosymbolic_layers: Optional[List[int]] = None

    # Latent reasoning
    use_latent_reasoning: bool = False
    reasoning_dim: int = 512
    reasoning_layers: int = 4
    max_reasoning_steps: int = 8

    # Symbolic computation
    use_symbolic_computation: bool = False
    symbol_vocab_size: int = 1000
    symbolic_operations: List[str] = field(
        default_factory=lambda: ["add", "multiply", "compare", "abstract", "compose"]
    )

    # Chain-of-thought
    use_chain_of_thought: bool = False
    thought_token_id: int = 50256
    verification_layers: int = 2

    # Abstract concepts
    use_concept_learning: bool = False
    concept_dim: int = 256
    max_concepts: int = 100


@dataclass
class TrainingHyperparams:
    """Training hyperparameters."""

    learning_rate: float = 3e-4
    batch_size: int = 32
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    warmup_steps: int = 1000
    lr_schedule: str = "cosine_restarts"  # cosine_restarts, linear, constant
    epochs: int = 10


@dataclass
class OptimizationHyperparams:
    """Advanced optimization settings."""

    use_mixed_precision: bool = True
    use_gradient_checkpointing: bool = False
    use_deepspeed: bool = False
    deepspeed_stage: int = 2
    use_8bit_optimizer: bool = False
    compile_model: bool = False  # torch.compile

    # Distributed training
    use_ddp: bool = False
    use_fsdp: bool = False

    # Memory optimization
    cpu_offload: bool = False
    pin_memory: bool = True
    prefetch_factor: int = 2


@dataclass
class DataHyperparams:
    """Data loading and preprocessing hyperparameters."""

    max_length: int = 512
    stride: int = 256
    num_workers: int = 4
    shuffle: bool = True
    drop_last: bool = True
    preprocessing_num_workers: int = 8

    # Data augmentation
    use_data_augmentation: bool = False
    augmentation_probability: float = 0.1

    # Tokenization
    tokenizer_name: str = "gpt2"
    add_special_tokens: bool = True


@dataclass
class ExperimentHyperparams:
    """Experiment tracking and evaluation."""

    experiment_name: str = "mnemosyne_experiment"
    run_name: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    description: str = ""

    # Logging
    log_every_n_steps: int = 10
    eval_every_n_steps: int = 100
    save_every_n_steps: int = 1000

    # Evaluation
    eval_batch_size: int = 16
    generation_max_length: int = 100
    generation_temperature: float = 1.0
    generation_top_k: Optional[int] = None
    generation_top_p: Optional[float] = None

    # Checkpointing
    save_total_limit: int = 3
    save_best_metric: str = "val_loss"
    early_stopping_patience: int = 5


@dataclass
class MnemosyneHyperparams:
    """Complete hyperparameter configuration for Mnemosyne."""

    model: ModelHyperparams = field(default_factory=ModelHyperparams)
    diffusion: DiffusionHyperparams = field(default_factory=DiffusionHyperparams)
    memory: MemoryHyperparams = field(default_factory=MemoryHyperparams)
    efficiency: EfficiencyHyperparams = field(default_factory=EfficiencyHyperparams)
    neurosymbolic: NeuroSymbolicHyperparams = field(default_factory=NeuroSymbolicHyperparams)
    training: TrainingHyperparams = field(default_factory=TrainingHyperparams)
    optimization: OptimizationHyperparams = field(default_factory=OptimizationHyperparams)
    data: DataHyperparams = field(default_factory=DataHyperparams)
    experiment: ExperimentHyperparams = field(default_factory=ExperimentHyperparams)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            "model": asdict(self.model),
            "diffusion": asdict(self.diffusion),
            "memory": asdict(self.memory),
            "efficiency": asdict(self.efficiency),
            "neurosymbolic": asdict(self.neurosymbolic),
            "training": asdict(self.training),
            "optimization": asdict(self.optimization),
            "data": asdict(self.data),
            "experiment": asdict(self.experiment),
        }

    def to_flat_dict(self) -> Dict[str, Any]:
        """Convert to flat dictionary for MLflow logging."""
        flat_dict = {}
        for category, params in self.to_dict().items():
            for key, value in params.items():
                # Handle lists and complex types
                if isinstance(value, (list, dict)):
                    flat_dict[f"{category}.{key}"] = str(value)
                else:
                    flat_dict[f"{category}.{key}"] = value
        return flat_dict

    def save(self, path: Union[str, Path]) -> None:
        """Save hyperparameters to YAML file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, indent=2)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "MnemosyneHyperparams":
        """Load hyperparameters from YAML file."""
        with open(path, "r") as f:
            config_dict = yaml.safe_load(f)

        return cls(
            model=ModelHyperparams(**config_dict.get("model", {})),
            diffusion=DiffusionHyperparams(**config_dict.get("diffusion", {})),
            memory=MemoryHyperparams(**config_dict.get("memory", {})),
            efficiency=EfficiencyHyperparams(**config_dict.get("efficiency", {})),
            neurosymbolic=NeuroSymbolicHyperparams(**config_dict.get("neurosymbolic", {})),
            training=TrainingHyperparams(**config_dict.get("training", {})),
            optimization=OptimizationHyperparams(**config_dict.get("optimization", {})),
            data=DataHyperparams(**config_dict.get("data", {})),
            experiment=ExperimentHyperparams(**config_dict.get("experiment", {})),
        )


# Preset configurations for different use cases
def get_baseline_hyperparams() -> MnemosyneHyperparams:
    """Baseline configuration for comparison."""
    return MnemosyneHyperparams(
        experiment=ExperimentHyperparams(
            experiment_name="mnemosyne_baseline",
            tags=["baseline", "phase1"],
            description="Baseline discrete diffusion model",
        )
    )


def get_memory_hyperparams() -> MnemosyneHyperparams:
    """Configuration with Mnemosyne memory enabled."""
    hyperparams = get_baseline_hyperparams()
    hyperparams.memory.use_memory = True
    hyperparams.memory.memory_layers = [2, 5, 8, 11]
    hyperparams.experiment.experiment_name = "mnemosyne_memory"
    hyperparams.experiment.tags = ["memory", "phase2", "titans"]
    hyperparams.experiment.description = "Model with Mnemosyne memory system"
    return hyperparams


def get_efficiency_hyperparams() -> MnemosyneHyperparams:
    """Configuration with efficiency optimizations."""
    hyperparams = get_baseline_hyperparams()
    hyperparams.efficiency.use_mla = True
    hyperparams.efficiency.use_moe = True
    hyperparams.efficiency.efficient_layers = [1, 3, 5, 7]
    hyperparams.experiment.experiment_name = "mnemosyne_efficient"
    hyperparams.experiment.tags = ["efficiency", "phase3", "mla", "moe"]
    hyperparams.experiment.description = "Model with MLA and MoE optimizations"
    return hyperparams


def get_neurosymbolic_hyperparams() -> MnemosyneHyperparams:
    """Configuration with neurosymbolic reasoning enabled."""
    hyperparams = get_baseline_hyperparams()
    hyperparams.neurosymbolic.use_neurosymbolic = True
    hyperparams.neurosymbolic.neurosymbolic_layers = [0, 3, 6, 9]
    hyperparams.neurosymbolic.use_latent_reasoning = True
    hyperparams.neurosymbolic.use_symbolic_computation = True
    hyperparams.neurosymbolic.use_chain_of_thought = True
    hyperparams.neurosymbolic.use_concept_learning = True
    hyperparams.experiment.experiment_name = "mnemosyne_neurosymbolic"
    hyperparams.experiment.tags = ["neurosymbolic", "phase4", "reasoning", "symbolic"]
    hyperparams.experiment.description = "Model with neurosymbolic reasoning capabilities"
    return hyperparams


def get_full_hyperparams() -> MnemosyneHyperparams:
    """Configuration with all features enabled."""
    hyperparams = get_baseline_hyperparams()
    hyperparams.memory.use_memory = True
    hyperparams.memory.memory_layers = [2, 5, 8, 11]
    hyperparams.efficiency.use_mla = True
    hyperparams.efficiency.use_moe = True
    hyperparams.efficiency.efficient_layers = [1, 3, 5, 7]
    hyperparams.neurosymbolic.use_neurosymbolic = True
    hyperparams.neurosymbolic.neurosymbolic_layers = [0, 3, 6, 9]
    hyperparams.neurosymbolic.use_latent_reasoning = True
    hyperparams.neurosymbolic.use_chain_of_thought = True
    hyperparams.experiment.experiment_name = "mnemosyne_full"
    hyperparams.experiment.tags = [
        "full",
        "phase2",
        "phase3",
        "phase4",
        "memory",
        "efficiency",
        "neurosymbolic",
    ]
    hyperparams.experiment.description = "Complete Mnemosyne with all optimizations"
    return hyperparams


def get_small_hyperparams() -> MnemosyneHyperparams:
    """Small model configuration for testing."""
    hyperparams = get_baseline_hyperparams()
    hyperparams.model.d_model = 512
    hyperparams.model.n_heads = 8
    hyperparams.model.n_layers = 6
    hyperparams.model.d_ff = 2048
    hyperparams.model.max_seq_len = 1024
    hyperparams.training.batch_size = 16
    hyperparams.experiment.experiment_name = "mnemosyne_small"
    hyperparams.experiment.tags = ["small", "testing"]
    return hyperparams


def get_large_hyperparams() -> MnemosyneHyperparams:
    """Large model configuration for performance."""
    hyperparams = get_baseline_hyperparams()
    hyperparams.model.d_model = 1024
    hyperparams.model.n_heads = 16
    hyperparams.model.n_layers = 24
    hyperparams.model.d_ff = 4096
    hyperparams.model.max_seq_len = 4096
    hyperparams.training.batch_size = 8
    hyperparams.training.gradient_accumulation_steps = 4
    hyperparams.optimization.use_gradient_checkpointing = True
    hyperparams.experiment.experiment_name = "mnemosyne_large"
    hyperparams.experiment.tags = ["large", "performance"]
    return hyperparams


def get_distributed_hyperparams() -> MnemosyneHyperparams:
    """Configuration optimized for distributed training."""
    hyperparams = get_full_hyperparams()
    hyperparams.optimization.use_ddp = True
    hyperparams.optimization.use_mixed_precision = True
    hyperparams.optimization.use_gradient_checkpointing = True
    hyperparams.training.batch_size = 16  # Per device
    hyperparams.training.gradient_accumulation_steps = 2
    hyperparams.experiment.experiment_name = "mnemosyne_distributed"
    hyperparams.experiment.tags.extend(["distributed", "ddp", "mixed_precision"])
    return hyperparams


# Hyperparameter sweeps for optimization
def get_learning_rate_sweep() -> List[MnemosyneHyperparams]:
    """Generate hyperparameter sweep for learning rate optimization."""
    base_hyperparams = get_baseline_hyperparams()
    learning_rates = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]

    sweep_configs = []
    for lr in learning_rates:
        # Create a deep copy by reconstructing from dict
        base_dict = base_hyperparams.to_dict()
        base_dict["training"]["learning_rate"] = lr
        base_dict["experiment"]["run_name"] = f"lr_{lr:.0e}"
        base_dict["experiment"]["tags"] = base_dict["experiment"]["tags"] + ["lr_sweep"]

        config = MnemosyneHyperparams(
            model=ModelHyperparams(**base_dict["model"]),
            diffusion=DiffusionHyperparams(**base_dict["diffusion"]),
            memory=MemoryHyperparams(**base_dict["memory"]),
            efficiency=EfficiencyHyperparams(**base_dict["efficiency"]),
            neurosymbolic=NeuroSymbolicHyperparams(**base_dict["neurosymbolic"]),
            training=TrainingHyperparams(**base_dict["training"]),
            optimization=OptimizationHyperparams(**base_dict["optimization"]),
            data=DataHyperparams(**base_dict["data"]),
            experiment=ExperimentHyperparams(**base_dict["experiment"]),
        )
        sweep_configs.append(config)

    return sweep_configs


def get_architecture_sweep() -> List[MnemosyneHyperparams]:
    """Generate hyperparameter sweep for architecture optimization."""
    base_hyperparams = get_baseline_hyperparams()

    architectures = [
        {"d_model": 512, "n_heads": 8, "n_layers": 6},
        {"d_model": 768, "n_heads": 12, "n_layers": 12},
        {"d_model": 1024, "n_heads": 16, "n_layers": 18},
    ]

    sweep_configs = []
    for i, arch in enumerate(architectures):
        base_dict = base_hyperparams.to_dict()
        base_dict["model"]["d_model"] = arch["d_model"]
        base_dict["model"]["n_heads"] = arch["n_heads"]
        base_dict["model"]["n_layers"] = arch["n_layers"]
        base_dict["model"]["d_ff"] = arch["d_model"] * 4
        base_dict["experiment"]["run_name"] = f"arch_{i}"
        base_dict["experiment"]["tags"] = base_dict["experiment"]["tags"] + ["arch_sweep"]

        config = MnemosyneHyperparams(
            model=ModelHyperparams(**base_dict["model"]),
            diffusion=DiffusionHyperparams(**base_dict["diffusion"]),
            memory=MemoryHyperparams(**base_dict["memory"]),
            efficiency=EfficiencyHyperparams(**base_dict["efficiency"]),
            neurosymbolic=NeuroSymbolicHyperparams(**base_dict["neurosymbolic"]),
            training=TrainingHyperparams(**base_dict["training"]),
            optimization=OptimizationHyperparams(**base_dict["optimization"]),
            data=DataHyperparams(**base_dict["data"]),
            experiment=ExperimentHyperparams(**base_dict["experiment"]),
        )
        sweep_configs.append(config)

    return sweep_configs


def get_efficiency_sweep() -> List[MnemosyneHyperparams]:
    """Generate sweep for efficiency optimization combinations."""
    base_hyperparams = get_baseline_hyperparams()

    # Different combinations of efficiency features
    combinations = [
        {"use_mla": False, "use_moe": False, "name": "baseline"},
        {"use_mla": True, "use_moe": False, "name": "mla_only"},
        {"use_mla": False, "use_moe": True, "name": "moe_only"},
        {"use_mla": True, "use_moe": True, "name": "mla_moe"},
    ]

    sweep_configs = []
    for combo in combinations:
        base_dict = base_hyperparams.to_dict()
        base_dict["efficiency"]["use_mla"] = combo["use_mla"]
        base_dict["efficiency"]["use_moe"] = combo["use_moe"]
        if combo["use_mla"] or combo["use_moe"]:
            base_dict["efficiency"]["efficient_layers"] = [1, 3, 5]
        base_dict["experiment"]["run_name"] = combo["name"]
        base_dict["experiment"]["tags"] = base_dict["experiment"]["tags"] + [
            "efficiency_sweep",
            combo["name"],
        ]

        config = MnemosyneHyperparams(
            model=ModelHyperparams(**base_dict["model"]),
            diffusion=DiffusionHyperparams(**base_dict["diffusion"]),
            memory=MemoryHyperparams(**base_dict["memory"]),
            efficiency=EfficiencyHyperparams(**base_dict["efficiency"]),
            neurosymbolic=NeuroSymbolicHyperparams(**base_dict["neurosymbolic"]),
            training=TrainingHyperparams(**base_dict["training"]),
            optimization=OptimizationHyperparams(**base_dict["optimization"]),
            data=DataHyperparams(**base_dict["data"]),
            experiment=ExperimentHyperparams(**base_dict["experiment"]),
        )
        sweep_configs.append(config)

    return sweep_configs


# Example usage and testing
if __name__ == "__main__":
    # Test hyperparameter configurations
    print("Testing hyperparameter configurations...")

    # Test all preset configurations
    configs = {
        "baseline": get_baseline_hyperparams(),
        "memory": get_memory_hyperparams(),
        "efficiency": get_efficiency_hyperparams(),
        "neurosymbolic": get_neurosymbolic_hyperparams(),
        "full": get_full_hyperparams(),
        "small": get_small_hyperparams(),
        "large": get_large_hyperparams(),
        "distributed": get_distributed_hyperparams(),
    }

    for name, config in configs.items():
        print(f"\n{name.upper()} Configuration:")
        print(
            f"  Model: {config.model.d_model}d, {config.model.n_layers}L, {config.model.n_heads}H"
        )
        print(f"  Memory: {config.memory.use_memory}")
        print(f"  Efficiency: MLA={config.efficiency.use_mla}, MoE={config.efficiency.use_moe}")
        print(f"  NeuroSymbolic: {config.neurosymbolic.use_neurosymbolic}")
        print(f"  Training: LR={config.training.learning_rate}, BS={config.training.batch_size}")

        # Test serialization
        flat_dict = config.to_flat_dict()
        print(f"  Flat params: {len(flat_dict)} entries")

    # Test sweep generation
    print(f"\nSweep configurations:")
    lr_sweep = get_learning_rate_sweep()
    print(f"  Learning rate sweep: {len(lr_sweep)} configs")

    arch_sweep = get_architecture_sweep()
    print(f"  Architecture sweep: {len(arch_sweep)} configs")

    eff_sweep = get_efficiency_sweep()
    print(f"  Efficiency sweep: {len(eff_sweep)} configs")

    # Test file I/O
    test_config = get_full_hyperparams()
    test_path = Path("test_hyperparams.yaml")
    test_config.save(test_path)
    loaded_config = MnemosyneHyperparams.load(test_path)
    test_path.unlink()  # Clean up

    print("\n✅ All hyperparameter configurations working!")
    print(f"Total parameter combinations: {len(configs)} presets + sweeps")
