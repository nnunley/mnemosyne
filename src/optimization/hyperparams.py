"""
Hyperparameter optimization for Mercury diffusion model.
Provides comprehensive parameter tuning, search strategies, and performance optimization.
"""

import itertools
import json
import logging
import random
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import yaml

logger = logging.getLogger(__name__)

# Advanced non-linear optimizers
try:
    from .advanced_optimizers import DifferentialEvolutionOptimizer, ParticleSwarmOptimizer

    ADVANCED_OPTIMIZERS_AVAILABLE = True
except ImportError:
    ADVANCED_OPTIMIZERS_AVAILABLE = False
    logger.warning("Advanced optimizers not available. Run: pip install optuna scikit-optimize")


class SearchStrategy(Enum):
    """Available hyperparameter search strategies."""

    GRID = "grid"
    RANDOM = "random"
    BAYESIAN = "bayesian"
    EVOLUTIONARY = "evolutionary"
    HALVING = "halving"  # Successive halving
    PSO = "pso"  # Particle Swarm Optimization
    DIFFERENTIAL_EVOLUTION = "differential_evolution"  # Differential Evolution


class ParamType(Enum):
    """Types of hyperparameters."""

    CONTINUOUS = "continuous"
    DISCRETE = "discrete"
    CATEGORICAL = "categorical"
    BOOLEAN = "boolean"


@dataclass
class HyperParam:
    """Definition of a single hyperparameter."""

    name: str
    param_type: ParamType
    default: Any
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    choices: Optional[List[Any]] = None
    log_scale: bool = False
    description: str = ""

    def __post_init__(self):
        """Validate parameter definition."""
        if self.param_type == ParamType.CONTINUOUS:
            if self.min_val is None or self.max_val is None:
                raise ValueError(f"Continuous parameter {self.name} must have min_val and max_val")
        elif self.param_type == ParamType.DISCRETE:
            if self.min_val is None or self.max_val is None:
                raise ValueError(f"Discrete parameter {self.name} must have min_val and max_val")
        elif self.param_type == ParamType.CATEGORICAL:
            if not self.choices:
                raise ValueError(f"Categorical parameter {self.name} must have choices")

    def sample(self) -> Any:
        """Sample a value from this parameter's distribution."""
        if self.param_type == ParamType.CONTINUOUS:
            if self.log_scale and self.min_val > 0 and self.max_val > 0:
                log_min = np.log(self.min_val)
                log_max = np.log(self.max_val)
                return np.exp(np.random.uniform(log_min, log_max))
            else:
                return np.random.uniform(self.min_val, self.max_val)

        elif self.param_type == ParamType.DISCRETE:
            return np.random.randint(self.min_val, self.max_val + 1)

        elif self.param_type == ParamType.CATEGORICAL:
            return np.random.choice(self.choices)

        elif self.param_type == ParamType.BOOLEAN:
            return bool(np.random.choice([True, False]))

        else:
            raise ValueError(f"Unknown parameter type: {self.param_type}")

    def validate(self, value: Any) -> bool:
        """Validate if a value is valid for this parameter."""
        if self.param_type == ParamType.CONTINUOUS:
            return isinstance(value, (int, float)) and self.min_val <= value <= self.max_val
        elif self.param_type == ParamType.DISCRETE:
            return isinstance(value, int) and self.min_val <= value <= self.max_val
        elif self.param_type == ParamType.CATEGORICAL:
            return value in self.choices
        elif self.param_type == ParamType.BOOLEAN:
            return isinstance(value, bool)
        return False


@dataclass
class HyperParamConfig:
    """Complete hyperparameter configuration for Mercury model."""

    # Model architecture parameters
    model_params: Dict[str, HyperParam] = field(default_factory=dict)

    # Training parameters
    training_params: Dict[str, HyperParam] = field(default_factory=dict)

    # Optimization parameters
    optimizer_params: Dict[str, HyperParam] = field(default_factory=dict)

    # Diffusion parameters
    diffusion_params: Dict[str, HyperParam] = field(default_factory=dict)

    # Dataset parameters
    dataset_params: Dict[str, HyperParam] = field(default_factory=dict)

    def __post_init__(self):
        """Initialize default hyperparameters if not provided."""
        if not self.model_params:
            self.model_params = self._get_default_model_params()
        if not self.training_params:
            self.training_params = self._get_default_training_params()
        if not self.optimizer_params:
            self.optimizer_params = self._get_default_optimizer_params()
        if not self.diffusion_params:
            self.diffusion_params = self._get_default_diffusion_params()
        if not self.dataset_params:
            self.dataset_params = self._get_default_dataset_params()

    def _get_default_model_params(self) -> Dict[str, HyperParam]:
        """Get default model architecture parameters."""
        return {
            "d_model": HyperParam(
                name="d_model",
                param_type=ParamType.DISCRETE,
                default=512,
                min_val=128,
                max_val=1024,
                description="Model dimension (must be divisible by num_heads)",
            ),
            "num_layers": HyperParam(
                name="num_layers",
                param_type=ParamType.DISCRETE,
                default=6,
                min_val=2,
                max_val=12,
                description="Number of transformer layers",
            ),
            "num_heads": HyperParam(
                name="num_heads",
                param_type=ParamType.DISCRETE,
                default=8,
                min_val=4,
                max_val=16,
                description="Number of attention heads",
            ),
            "dropout": HyperParam(
                name="dropout",
                param_type=ParamType.CONTINUOUS,
                default=0.1,
                min_val=0.0,
                max_val=0.5,
                description="Dropout rate",
            ),
            "max_seq_len": HyperParam(
                name="max_seq_len",
                param_type=ParamType.CATEGORICAL,
                default=256,
                choices=[128, 256, 512, 1024],
                description="Maximum sequence length",
            ),
        }

    def _get_default_training_params(self) -> Dict[str, HyperParam]:
        """Get default training parameters."""
        return {
            "batch_size": HyperParam(
                name="batch_size",
                param_type=ParamType.CATEGORICAL,
                default=8,
                choices=[2, 4, 8, 16, 32],
                description="Training batch size",
            ),
            "num_epochs": HyperParam(
                name="num_epochs",
                param_type=ParamType.DISCRETE,
                default=10,
                min_val=1,
                max_val=50,
                description="Number of training epochs",
            ),
            "gradient_clip": HyperParam(
                name="gradient_clip",
                param_type=ParamType.CONTINUOUS,
                default=1.0,
                min_val=0.1,
                max_val=10.0,
                description="Gradient clipping threshold",
            ),
            "warmup_steps": HyperParam(
                name="warmup_steps",
                param_type=ParamType.DISCRETE,
                default=1000,
                min_val=100,
                max_val=10000,
                description="Learning rate warmup steps",
            ),
        }

    def _get_default_optimizer_params(self) -> Dict[str, HyperParam]:
        """Get default optimizer parameters."""
        return {
            "learning_rate": HyperParam(
                name="learning_rate",
                param_type=ParamType.CONTINUOUS,
                default=5e-4,
                min_val=1e-5,
                max_val=1e-2,
                log_scale=True,
                description="Learning rate",
            ),
            "weight_decay": HyperParam(
                name="weight_decay",
                param_type=ParamType.CONTINUOUS,
                default=0.01,
                min_val=1e-6,  # Fixed: use small positive value instead of 0.0
                max_val=0.1,
                log_scale=True,
                description="Weight decay (L2 regularization)",
            ),
            "beta1": HyperParam(
                name="beta1",
                param_type=ParamType.CONTINUOUS,
                default=0.9,
                min_val=0.8,
                max_val=0.99,
                description="Adam beta1 parameter",
            ),
            "beta2": HyperParam(
                name="beta2",
                param_type=ParamType.CONTINUOUS,
                default=0.999,
                min_val=0.99,
                max_val=0.9999,
                description="Adam beta2 parameter",
            ),
            "optimizer_type": HyperParam(
                name="optimizer_type",
                param_type=ParamType.CATEGORICAL,
                default="adam",
                choices=["adam", "adamw", "sgd", "rmsprop"],
                description="Optimizer type",
            ),
        }

    def _get_default_diffusion_params(self) -> Dict[str, HyperParam]:
        """Get default diffusion parameters."""
        return {
            "timesteps": HyperParam(
                name="timesteps",
                param_type=ParamType.CATEGORICAL,
                default=1000,
                choices=[50, 100, 500, 1000],
                description="Number of diffusion timesteps",
            ),
            "schedule_type": HyperParam(
                name="schedule_type",
                param_type=ParamType.CATEGORICAL,
                default="cosine",
                choices=["linear", "cosine"],
                description="Noise schedule type",
            ),
            "beta_start": HyperParam(
                name="beta_start",
                param_type=ParamType.CONTINUOUS,
                default=1e-4,
                min_val=1e-5,
                max_val=1e-3,
                log_scale=True,
                description="Starting beta value",
            ),
            "beta_end": HyperParam(
                name="beta_end",
                param_type=ParamType.CONTINUOUS,
                default=0.02,
                min_val=0.01,
                max_val=0.1,
                description="Ending beta value",
            ),
        }

    def _get_default_dataset_params(self) -> Dict[str, HyperParam]:
        """Get default dataset parameters."""
        return {
            "max_length": HyperParam(
                name="max_length",
                param_type=ParamType.CATEGORICAL,
                default=512,
                choices=[128, 256, 512, 1024],
                description="Maximum sequence length for dataset",
            ),
            "language": HyperParam(
                name="language",
                param_type=ParamType.CATEGORICAL,
                default="python",
                choices=["python", "java", "javascript", "php", "ruby", "go"],
                description="Programming language",
            ),
        }

    def get_all_params(self) -> Dict[str, HyperParam]:
        """Get all hyperparameters as a single dictionary."""
        # Check if we have a unified hyperparams dict (new style)
        if hasattr(self, "hyperparams") and isinstance(self.hyperparams, dict):
            return self.hyperparams

        # Otherwise use categorized params (old style)
        all_params = {}
        all_params.update(self.model_params)
        all_params.update(self.training_params)
        all_params.update(self.optimizer_params)
        all_params.update(self.diffusion_params)
        all_params.update(self.dataset_params)
        return all_params

    def get_param_names(self) -> List[str]:
        """Get all parameter names."""
        return list(self.get_all_params().keys())

    def sample_config(self) -> Dict[str, Any]:
        """Sample a complete configuration."""
        config = {}
        for param_name, param in self.get_all_params().items():
            config[param_name] = param.sample()

        # Ensure d_model is divisible by num_heads
        if "d_model" in config and "num_heads" in config:
            d_model = config["d_model"]
            num_heads = config["num_heads"]
            # Adjust d_model to be divisible by num_heads
            config["d_model"] = (d_model // num_heads) * num_heads
            if config["d_model"] < 64:  # Minimum reasonable d_model
                config["d_model"] = 64

        return config

    def validate_config(self, config: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Validate a configuration."""
        errors = []
        all_params = self.get_all_params()

        for param_name, value in config.items():
            if param_name in all_params:
                param = all_params[param_name]
                if not param.validate(value):
                    errors.append(f"Invalid value for {param_name}: {value}")
            else:
                errors.append(f"Unknown parameter: {param_name}")

        # Check model-specific constraints
        if "d_model" in config and "num_heads" in config:
            if config["d_model"] % config["num_heads"] != 0:
                errors.append(
                    f"d_model ({config['d_model']}) must be divisible by num_heads ({config['num_heads']})"
                )

        return len(errors) == 0, errors

    def save_config(self, path: Path, format: str = "yaml"):
        """Save hyperparameter configuration to file."""

        def _convert_enum(obj):
            """Convert enums to their string values for serialization."""
            if isinstance(obj, dict):
                return {k: _convert_enum(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [_convert_enum(v) for v in obj]
            elif isinstance(obj, Enum):
                return obj.value
            else:
                return obj

        config_dict = {
            "model_params": {k: _convert_enum(asdict(v)) for k, v in self.model_params.items()},
            "training_params": {
                k: _convert_enum(asdict(v)) for k, v in self.training_params.items()
            },
            "optimizer_params": {
                k: _convert_enum(asdict(v)) for k, v in self.optimizer_params.items()
            },
            "diffusion_params": {
                k: _convert_enum(asdict(v)) for k, v in self.diffusion_params.items()
            },
            "dataset_params": {k: _convert_enum(asdict(v)) for k, v in self.dataset_params.items()},
        }

        if format.lower() == "yaml":
            with open(path, "w") as f:
                yaml.dump(config_dict, f, default_flow_style=False)
        elif format.lower() == "json":
            with open(path, "w") as f:
                json.dump(config_dict, f, indent=2)
        else:
            raise ValueError(f"Unsupported format: {format}")

    @classmethod
    def load_config(cls, path: Path) -> "HyperParamConfig":
        """Load hyperparameter configuration from file."""
        with open(path, "r") as f:
            if path.suffix.lower() in [".yaml", ".yml"]:
                config_dict = yaml.safe_load(f)
            elif path.suffix.lower() == ".json":
                config_dict = json.load(f)
            else:
                raise ValueError(f"Unsupported file format: {path.suffix}")

        # Reconstruct HyperParam objects
        def reconstruct_params(param_dict):
            params = {}
            for name, param_data in param_dict.items():
                # Convert string enum back to enum
                param_data["param_type"] = ParamType(param_data["param_type"])
                params[name] = HyperParam(**param_data)
            return params

        return cls(
            model_params=reconstruct_params(config_dict["model_params"]),
            training_params=reconstruct_params(config_dict["training_params"]),
            optimizer_params=reconstruct_params(config_dict["optimizer_params"]),
            diffusion_params=reconstruct_params(config_dict["diffusion_params"]),
            dataset_params=reconstruct_params(config_dict["dataset_params"]),
        )


@dataclass
class OptimizationResult:
    """Result of hyperparameter optimization."""

    best_config: Dict[str, Any]
    best_score: float
    best_metrics: Dict[str, float]
    all_trials: List[Dict[str, Any]]
    optimization_time: float
    strategy: SearchStrategy

    def save(self, path: Path):
        """Save optimization results."""
        result_dict = {
            "best_config": self.best_config,
            "best_score": self.best_score,
            "best_metrics": self.best_metrics,
            "all_trials": self.all_trials,
            "optimization_time": self.optimization_time,
            "strategy": self.strategy.value,
        }

        with open(path, "w") as f:
            json.dump(result_dict, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "OptimizationResult":
        """Load optimization results."""
        with open(path, "r") as f:
            result_dict = json.load(f)

        return cls(
            best_config=result_dict["best_config"],
            best_score=result_dict["best_score"],
            best_metrics=result_dict["best_metrics"],
            all_trials=result_dict["all_trials"],
            optimization_time=result_dict["optimization_time"],
            strategy=SearchStrategy(result_dict["strategy"]),
        )


class HyperParameterOptimizer:
    """
    Hyperparameter optimizer with multiple search strategies.
    """

    def __init__(
        self,
        hyperparams: HyperParamConfig,
        objective_function: Callable[[Dict[str, Any]], float],
        strategy: SearchStrategy = SearchStrategy.RANDOM,
        maximize: bool = True,
        n_trials: int = 50,
        random_state: Optional[int] = None,
    ):
        """
        Initialize optimizer.

        Args:
            hyperparams: Hyperparameter configuration
            objective_function: Function to optimize (takes config dict, returns score)
            strategy: Search strategy to use
            maximize: Whether to maximize or minimize the objective
            n_trials: Number of trials to run
            random_state: Random seed for reproducibility
        """
        self.hyperparams = hyperparams
        self.objective_function = objective_function
        self.strategy = strategy
        self.maximize = maximize
        self.n_trials = n_trials
        self.random_state = random_state

        if random_state is not None:
            np.random.seed(random_state)
            random.seed(random_state)

        self.trials = []
        self.best_score = float("-inf") if maximize else float("inf")
        self.best_config = None
        self.best_metrics = None

    def optimize(self, save_path: Optional[Path] = None) -> OptimizationResult:
        """
        Run hyperparameter optimization.

        Args:
            save_path: Optional path to save results

        Returns:
            Optimization results
        """
        import time

        start_time = time.time()

        logger.info(f"Starting hyperparameter optimization with {self.strategy.value} strategy")
        logger.info(f"Running {self.n_trials} trials")

        if self.strategy == SearchStrategy.GRID:
            self._grid_search()
        elif self.strategy == SearchStrategy.RANDOM:
            self._random_search()
        elif self.strategy == SearchStrategy.BAYESIAN:
            self._bayesian_search()
        elif self.strategy == SearchStrategy.EVOLUTIONARY:
            self._evolutionary_search()
        elif self.strategy == SearchStrategy.HALVING:
            self._halving_search()
        elif self.strategy == SearchStrategy.PSO:
            self._particle_swarm_search()
        elif self.strategy == SearchStrategy.DIFFERENTIAL_EVOLUTION:
            self._differential_evolution_search()
        else:
            raise ValueError(f"Unknown search strategy: {self.strategy}")

        optimization_time = time.time() - start_time

        result = OptimizationResult(
            best_config=self.best_config,
            best_score=self.best_score,
            best_metrics=self.best_metrics,
            all_trials=self.trials,
            optimization_time=optimization_time,
            strategy=self.strategy,
        )

        if save_path:
            result.save(save_path)

        logger.info(f"Optimization completed in {optimization_time:.2f} seconds")
        logger.info(f"Best score: {self.best_score:.4f}")

        return result

    def _evaluate_config(self, config: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
        """Evaluate a configuration and return score and metrics."""
        try:
            # Validate configuration
            is_valid, errors = self.hyperparams.validate_config(config)
            if not is_valid:
                logger.warning(f"Invalid configuration: {errors}")
                return float("-inf") if self.maximize else float("inf"), {}

            # Run objective function
            result = self.objective_function(config)

            if isinstance(result, tuple):
                score, metrics = result
            else:
                score, metrics = result, {}

            # Update best score
            is_better = (score > self.best_score) if self.maximize else (score < self.best_score)
            if is_better:
                self.best_score = score
                self.best_config = config.copy()
                self.best_metrics = metrics.copy()

            # Record trial
            self.trials.append(
                {"config": config, "score": score, "metrics": metrics, "trial_id": len(self.trials)}
            )

            return score, metrics

        except Exception as e:
            logger.error(f"Error evaluating configuration: {e}")
            return float("-inf") if self.maximize else float("inf"), {}

    def _random_search(self):
        """Random search strategy."""
        for i in range(self.n_trials):
            config = self.hyperparams.sample_config()
            score, metrics = self._evaluate_config(config)
            logger.info(f"Trial {i+1}/{self.n_trials}: score={score:.4f}")

    def _grid_search(self):
        """Grid search strategy (limited to avoid explosion)."""
        # Create a reduced grid for practical grid search
        reduced_params = {}
        all_params = self.hyperparams.get_all_params()

        for name, param in all_params.items():
            if param.param_type == ParamType.CATEGORICAL:
                reduced_params[name] = param.choices
            elif param.param_type == ParamType.BOOLEAN:
                reduced_params[name] = [True, False]
            elif param.param_type == ParamType.DISCRETE:
                # Take 3-5 values across the range
                values = np.linspace(param.min_val, param.max_val, 3, dtype=int)
                reduced_params[name] = values.tolist()
            elif param.param_type == ParamType.CONTINUOUS:
                # Take 3 values across the range
                if param.log_scale:
                    values = np.logspace(np.log10(param.min_val), np.log10(param.max_val), 3)
                else:
                    values = np.linspace(param.min_val, param.max_val, 3)
                reduced_params[name] = values.tolist()

        # Generate all combinations (limited to avoid explosion)
        param_names = list(reduced_params.keys())
        param_values = list(reduced_params.values())

        # Limit total combinations
        total_combinations = 1
        for values in param_values:
            total_combinations *= len(values)

        if total_combinations > self.n_trials:
            logger.warning(
                f"Grid search would generate {total_combinations} combinations, limiting to {self.n_trials}"
            )
            # Sample random combinations instead
            for i in range(self.n_trials):
                # Start with a complete sample config
                config = self.hyperparams.sample_config()

                # Override with grid search values
                for name in param_names:
                    if name in reduced_params:
                        config[name] = np.random.choice(reduced_params[name])

                # Apply same adjustments as sample_config
                if "d_model" in config and "num_heads" in config:
                    d_model = config["d_model"]
                    num_heads = config["num_heads"]
                    # Adjust d_model to be divisible by num_heads
                    config["d_model"] = (d_model // num_heads) * num_heads
                    if config["d_model"] < 64:  # Minimum reasonable d_model
                        config["d_model"] = 64

                score, metrics = self._evaluate_config(config)
                if score != float("-inf") and score != float("inf"):
                    logger.info(f"Trial {i+1}/{self.n_trials}: score={score:.4f}")
        else:
            # Generate all combinations
            for i, combination in enumerate(itertools.product(*param_values)):
                if i >= self.n_trials:
                    break

                # Start with a complete sample config
                config = self.hyperparams.sample_config()

                # Override with grid values
                grid_config = dict(zip(param_names, combination))
                config.update(grid_config)

                # Apply same adjustments as sample_config
                if "d_model" in config and "num_heads" in config:
                    d_model = config["d_model"]
                    num_heads = config["num_heads"]
                    # Adjust d_model to be divisible by num_heads
                    config["d_model"] = (d_model // num_heads) * num_heads
                    if config["d_model"] < 64:  # Minimum reasonable d_model
                        config["d_model"] = 64

                score, metrics = self._evaluate_config(config)
                if score != float("-inf") and score != float("inf"):
                    logger.info(f"Trial {i+1}: score={score:.4f}")

    def _bayesian_search(self):
        """Simple Bayesian optimization (placeholder - would need scikit-optimize)."""
        logger.warning("Bayesian optimization not fully implemented, falling back to random search")
        self._random_search()

    def _evolutionary_search(self):
        """Evolutionary/genetic algorithm search."""
        population_size = min(20, self.n_trials // 4)
        generations = self.n_trials // population_size

        # Initialize population
        population = []
        for _ in range(population_size):
            config = self.hyperparams.sample_config()
            score, metrics = self._evaluate_config(config)
            population.append((config, score, metrics))

        # Evolution
        for generation in range(generations):
            # Selection (tournament)
            new_population = []
            for _ in range(population_size):
                # Tournament selection
                tournament_size = 3
                tournament = random.sample(population, min(tournament_size, len(population)))
                if self.maximize:
                    winner = max(tournament, key=lambda x: x[1])
                else:
                    winner = min(tournament, key=lambda x: x[1])
                new_population.append(winner)

            # Mutation
            for i in range(len(new_population)):
                config = new_population[i][0].copy()
                # Mutate 1-2 parameters
                params_to_mutate = random.sample(list(config.keys()), min(2, len(config)))
                for param_name in params_to_mutate:
                    if param_name in self.hyperparams.get_all_params():
                        param = self.hyperparams.get_all_params()[param_name]
                        config[param_name] = param.sample()

                score, metrics = self._evaluate_config(config)
                new_population[i] = (config, score, metrics)

            population = new_population

            best_in_gen = (
                max(population, key=lambda x: x[1])
                if self.maximize
                else min(population, key=lambda x: x[1])
            )
            logger.info(f"Generation {generation+1}: best_score={best_in_gen[1]:.4f}")

    def _halving_search(self):
        """Successive halving search."""
        # Start with many random configurations
        configs = []
        for _ in range(self.n_trials):
            configs.append(self.hyperparams.sample_config())

        # Successive halving
        remaining_configs = configs
        round_num = 1

        while len(remaining_configs) > 1:
            # Evaluate all remaining configs
            results = []
            for config in remaining_configs:
                score, metrics = self._evaluate_config(config)
                results.append((config, score, metrics))

            # Sort by score and keep top half
            results.sort(key=lambda x: x[1], reverse=self.maximize)
            remaining_configs = [r[0] for r in results[: len(results) // 2]]

            logger.info(f"Halving round {round_num}: {len(remaining_configs)} configs remaining")
            round_num += 1

        # Final evaluation of the best config
        if remaining_configs:
            final_config = remaining_configs[0]
            score, metrics = self._evaluate_config(final_config)
            logger.info(f"Final best configuration: score={score:.4f}")

    def _particle_swarm_search(self):
        """Particle Swarm Optimization."""
        if not ADVANCED_OPTIMIZERS_AVAILABLE:
            logger.warning("Advanced optimizers not available, falling back to random search")
            self._random_search()
            return

        logger.info("Using Particle Swarm Optimization")
        optimizer = ParticleSwarmOptimizer(
            self.hyperparams,
            self._objective_wrapper,
            n_particles=min(20, self.n_trials // 3),
            n_iterations=max(10, self.n_trials // 20),
            maximize=self.maximize,
        )

        result = optimizer.optimize()
        self.best_config = result["best_config"]
        self.best_score = result["best_score"]

    def _differential_evolution_search(self):
        """Differential Evolution optimization."""
        if not ADVANCED_OPTIMIZERS_AVAILABLE:
            logger.warning("Advanced optimizers not available, falling back to random search")
            self._random_search()
            return

        logger.info("Using Differential Evolution")
        optimizer = DifferentialEvolutionOptimizer(
            self.hyperparams,
            self._objective_wrapper,
            population_size=min(15, self.n_trials // 4),
            max_generations=max(10, self.n_trials // 15),
            maximize=self.maximize,
        )

        result = optimizer.optimize()
        self.best_config = result["best_config"]
        self.best_score = result["best_score"]

    def _objective_wrapper(self, config):
        """Wrapper for objective function to handle advanced optimizers."""
        try:
            result = self.objective_function(config)
            if isinstance(result, tuple):
                score, metrics = result
                # Record trial
                self.trials.append(
                    {
                        "config": config,
                        "score": score,
                        "metrics": metrics,
                        "trial_id": len(self.trials),
                    }
                )
                return score
            else:
                self.trials.append(
                    {"config": config, "score": result, "metrics": {}, "trial_id": len(self.trials)}
                )
                return result
        except Exception as e:
            logger.error(f"Error in objective function: {e}")
            return float("-inf") if self.maximize else float("inf")


def create_m2_optimized_config() -> HyperParamConfig:
    """Create a hyperparameter configuration optimized for M2 hardware."""
    config = HyperParamConfig()

    # Adjust ranges for M2 hardware constraints
    config.model_params["d_model"].max_val = 768  # Smaller for M2
    config.model_params["num_layers"].max_val = 8  # Fewer layers for M2
    config.training_params["batch_size"].choices = [2, 4, 8, 16]  # Smaller batches
    config.diffusion_params["timesteps"].choices = [50, 100, 200, 500]  # Fewer timesteps

    return config


def create_mercury_inspired_config() -> HyperParamConfig:
    """Create a hyperparameter configuration inspired by Mercury paper specifications."""
    config = HyperParamConfig()

    # Mercury paper mentions context lengths
    config.model_params["max_seq_len"] = HyperParam(
        name="max_seq_len",
        param_type=ParamType.CATEGORICAL,
        default=32768,  # Mercury standard context length
        choices=[512, 1024, 2048, 4096, 8192, 16384, 32768],  # Up to Mercury standard
        description="Maximum sequence length (Mercury supports 32,768 out of box)",
    )

    # Focus on speed-optimized parameters based on Mercury's emphasis
    config.training_params["learning_rate"] = HyperParam(
        name="learning_rate",
        param_type=ParamType.CONTINUOUS,
        default=1e-4,  # Conservative for diffusion models
        min_val=1e-6,
        max_val=1e-3,
        log_scale=True,
        description="Learning rate (conservative for diffusion training)",
    )

    # Mercury uses Transformer architecture, optimize for parallel generation
    config.model_params["num_heads"] = HyperParam(
        name="num_heads",
        param_type=ParamType.CATEGORICAL,
        default=8,
        choices=[8, 12, 16, 20, 24],  # Values that allow good parallelization
        description="Number of attention heads (optimized for parallel generation)",
    )

    # Diffusion timesteps - Mercury doesn't specify exact values
    config.diffusion_params["timesteps"] = HyperParam(
        name="timesteps",
        param_type=ParamType.CATEGORICAL,
        default=1000,
        choices=[50, 100, 200, 500, 1000],  # Range for speed vs quality tradeoff
        description="Diffusion timesteps (fewer = faster, more = higher quality)",
    )

    # Add Mercury-specific target metrics parameters
    config.model_params["target_throughput"] = HyperParam(
        name="target_throughput",
        param_type=ParamType.DISCRETE,
        default=500,
        min_val=100,
        max_val=1200,  # Mercury Coder Mini achieves 1109 tokens/sec
        description="Target throughput in tokens/second",
    )

    # Code-specific parameters (Mercury focuses on coding)
    config.dataset_params["code_languages"] = HyperParam(
        name="code_languages",
        param_type=ParamType.CATEGORICAL,
        default="python",
        choices=["python", "javascript", "java", "cpp", "typescript", "php", "bash"],
        description="Programming languages (Mercury tested on MultiPL-E)",
    )

    return config


def create_quick_test_config() -> HyperParamConfig:
    """Create a minimal hyperparameter configuration for quick testing."""
    config = HyperParamConfig()

    # Very limited ranges for quick testing
    # Use d_model values that are divisible by common num_heads values
    config.model_params["d_model"].choices = [128, 256]
    config.model_params["d_model"].param_type = ParamType.CATEGORICAL
    config.model_params["num_heads"].choices = [4, 8, 16]  # All divide evenly into 128 and 256
    config.model_params["num_heads"].param_type = ParamType.CATEGORICAL
    config.model_params["num_layers"].min_val = 2
    config.model_params["num_layers"].max_val = 4
    config.training_params["batch_size"].choices = [2, 4]
    config.training_params["num_epochs"].max_val = 5
    config.diffusion_params["timesteps"].choices = [10, 50]

    return config


def create_performance_focused_config() -> HyperParamConfig:
    """Create hyperparameter config focused on performance optimization metrics."""
    config = HyperParamConfig()

    # Performance-oriented model parameters
    config.model_params.update(
        {
            "throughput_weight": HyperParam(
                name="throughput_weight",
                param_type=ParamType.CONTINUOUS,
                default=0.5,
                min_val=0.0,
                max_val=1.0,
                description="Weight for throughput vs quality tradeoff",
            ),
            "memory_efficiency": HyperParam(
                name="memory_efficiency",
                param_type=ParamType.CATEGORICAL,
                default="balanced",
                choices=["memory_optimized", "balanced", "speed_optimized"],
                description="Memory vs speed optimization strategy",
            ),
            "parallel_factor": HyperParam(
                name="parallel_factor",
                param_type=ParamType.DISCRETE,
                default=4,
                min_val=1,
                max_val=16,
                description="Parallel generation factor for diffusion",
            ),
        }
    )

    # Performance metrics targets
    config.training_params.update(
        {
            "target_accuracy": HyperParam(
                name="target_accuracy",
                param_type=ParamType.CONTINUOUS,
                default=0.85,
                min_val=0.7,
                max_val=0.95,
                description="Target accuracy threshold",
            ),
            "target_f1_score": HyperParam(
                name="target_f1_score",
                param_type=ParamType.CONTINUOUS,
                default=0.80,
                min_val=0.6,
                max_val=0.95,
                description="Target F1 score threshold",
            ),
            "max_inference_time": HyperParam(
                name="max_inference_time",
                param_type=ParamType.CONTINUOUS,
                default=100.0,  # milliseconds
                min_val=10.0,
                max_val=1000.0,
                description="Maximum acceptable inference time (ms)",
            ),
        }
    )

    return config
