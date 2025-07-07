"""
Tests for hyperparameter optimization system.
"""

import pytest
import torch
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from src.optimization.hyperparams import (
    HyperParam,
    ParamType,
    HyperParamConfig,
    HyperParameterOptimizer,
    SearchStrategy,
    create_mercury_inspired_config,
    create_m2_optimized_config,
    create_quick_test_config
)
from src.optimization.integration import (
    MercuryOptimizer,
    OptimizationConfig,
    run_mercury_optimization
)


class TestHyperParam:
    """Test HyperParam class."""
    
    def test_continuous_param(self):
        """Test continuous parameter."""
        param = HyperParam(
            name="learning_rate",
            param_type=ParamType.CONTINUOUS,
            default=1e-4,
            min_val=1e-6,
            max_val=1e-2,
            log_scale=True
        )
        
        # Test validation
        assert param.validate(1e-4)
        assert param.validate(1e-5)
        assert not param.validate(1e-1)  # Too high
        assert not param.validate(1e-7)  # Too low
        
        # Test sampling
        samples = [param.sample() for _ in range(100)]
        assert all(param.min_val <= s <= param.max_val for s in samples)
    
    def test_discrete_param(self):
        """Test discrete parameter."""
        param = HyperParam(
            name="num_layers",
            param_type=ParamType.DISCRETE,
            default=6,
            min_val=2,
            max_val=12
        )
        
        # Test validation
        assert param.validate(6)
        assert param.validate(2)
        assert param.validate(12)
        assert not param.validate(1)
        assert not param.validate(13)
        
        # Test sampling
        samples = [param.sample() for _ in range(100)]
        assert all(isinstance(s, int) for s in samples)
        assert all(param.min_val <= s <= param.max_val for s in samples)
    
    def test_categorical_param(self):
        """Test categorical parameter."""
        param = HyperParam(
            name="optimizer",
            param_type=ParamType.CATEGORICAL,
            default="adam",
            choices=["adam", "sgd", "rmsprop"]
        )
        
        # Test validation
        assert param.validate("adam")
        assert param.validate("sgd")
        assert not param.validate("adagrad")
        
        # Test sampling
        samples = [param.sample() for _ in range(100)]
        assert all(s in param.choices for s in samples)
    
    def test_boolean_param(self):
        """Test boolean parameter."""
        param = HyperParam(
            name="use_dropout",
            param_type=ParamType.BOOLEAN,
            default=True
        )
        
        # Test validation
        assert param.validate(True)
        assert param.validate(False)
        assert not param.validate("true")
        assert not param.validate(1)
        
        # Test sampling
        samples = [param.sample() for _ in range(100)]
        assert all(isinstance(s, bool) for s in samples)


class TestHyperParamConfig:
    """Test HyperParamConfig class."""
    
    def test_default_config(self):
        """Test default configuration creation."""
        config = HyperParamConfig()
        
        # Check that all parameter categories are present
        assert len(config.model_params) > 0
        assert len(config.training_params) > 0
        assert len(config.optimizer_params) > 0
        assert len(config.diffusion_params) > 0
        
        # Check specific parameters
        assert "d_model" in config.model_params
        assert "learning_rate" in config.optimizer_params
        assert "timesteps" in config.diffusion_params
    
    def test_sample_config(self):
        """Test configuration sampling."""
        config = HyperParamConfig()
        
        # Sample multiple configurations
        for _ in range(10):
            sampled = config.sample_config()
            
            # Check that all parameters are present
            assert "d_model" in sampled
            assert "num_heads" in sampled
            assert "learning_rate" in sampled
            
            # Check d_model divisibility constraint
            assert sampled["d_model"] % sampled["num_heads"] == 0
            assert sampled["d_model"] >= 64  # Minimum reasonable value
    
    def test_validate_config(self):
        """Test configuration validation."""
        config = HyperParamConfig()
        
        # Valid configuration
        valid_config = {
            "d_model": 512,
            "num_heads": 8,
            "learning_rate": 1e-4,
            "batch_size": 8
        }
        is_valid, errors = config.validate_config(valid_config)
        assert is_valid
        assert len(errors) == 0
        
        # Invalid configuration (d_model not divisible by num_heads)
        invalid_config = {
            "d_model": 511,
            "num_heads": 8,
            "learning_rate": 1e-4
        }
        is_valid, errors = config.validate_config(invalid_config)
        assert not is_valid
        assert len(errors) > 0
    
    def test_save_load_config(self):
        """Test saving and loading configuration."""
        config = HyperParamConfig()
        
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "test_config.yaml"
            
            # Save configuration
            config.save_config(config_path, format="yaml")
            assert config_path.exists()
            
            # Load configuration
            loaded_config = HyperParamConfig.load_config(config_path)
            
            # Check that parameters match
            assert len(loaded_config.model_params) == len(config.model_params)
            assert len(loaded_config.training_params) == len(config.training_params)


class TestPresetConfigs:
    """Test preset configurations."""
    
    def test_mercury_inspired_config(self):
        """Test Mercury-inspired configuration."""
        config = create_mercury_inspired_config()
        
        # Check Mercury-specific parameters
        assert config.model_params["max_seq_len"].default == 32768
        assert 32768 in config.model_params["max_seq_len"].choices
        
        # Check that target throughput is included
        assert "target_throughput" in config.model_params
        assert config.model_params["target_throughput"].max_val == 1200  # Mercury Coder Mini level
        
        # Check code languages
        assert "code_languages" in config.dataset_params
        assert "python" in config.dataset_params["code_languages"].choices
        assert "javascript" in config.dataset_params["code_languages"].choices
    
    def test_m2_optimized_config(self):
        """Test M2-optimized configuration."""
        config = create_m2_optimized_config()
        
        # Check M2-specific constraints
        assert config.model_params["d_model"].max_val <= 768  # Smaller for M2
        assert config.model_params["num_layers"].max_val <= 8  # Fewer layers
        assert 16 in config.training_params["batch_size"].choices  # Reasonable for M2
    
    def test_quick_test_config(self):
        """Test quick test configuration."""
        config = create_quick_test_config()
        
        # Check that ranges are limited
        assert config.model_params["d_model"].param_type == ParamType.CATEGORICAL
        assert len(config.model_params["d_model"].choices) <= 2
        assert config.training_params["num_epochs"].max_val <= 5
        assert len(config.diffusion_params["timesteps"].choices) <= 2


class TestHyperParameterOptimizer:
    """Test HyperParameterOptimizer class."""
    
    def test_random_search(self):
        """Test random search strategy."""
        config = create_quick_test_config()
        
        # Mock objective function
        def mock_objective(hyperparams):
            # Return a score based on d_model (higher is better)
            return hyperparams.get("d_model", 128) / 256.0
        
        optimizer = HyperParameterOptimizer(
            hyperparams=config,
            objective_function=mock_objective,
            strategy=SearchStrategy.RANDOM,
            maximize=True,
            n_trials=5,
            random_state=42
        )
        
        result = optimizer.optimize()
        
        # Check results
        assert result.best_config is not None
        assert result.best_score > 0
        assert result.strategy == SearchStrategy.RANDOM
        assert len(result.all_trials) == 5
    
    def test_grid_search_limited(self):
        """Test grid search with limited parameters."""
        config = create_quick_test_config()
        
        # Mock objective function
        def mock_objective(hyperparams):
            return hyperparams.get("d_model", 128) / 256.0
        
        optimizer = HyperParameterOptimizer(
            hyperparams=config,
            objective_function=mock_objective,
            strategy=SearchStrategy.GRID,
            maximize=True,
            n_trials=10,
            random_state=42
        )
        
        result = optimizer.optimize()
        
        # Check results
        assert result.best_config is not None
        assert result.best_score > 0
        assert len(result.all_trials) <= 10


class TestMercuryOptimizer:
    """Test MercuryOptimizer integration class."""
    
    @patch('src.optimization.integration.MercuryTrainer')
    def test_objective_function(self, mock_trainer_class):
        """Test objective function with mocked training."""
        # Setup mocks
        mock_trainer = Mock()
        mock_trainer_class.return_value = mock_trainer
        
        # Mock dataset and model setup
        mock_trainer.setup_dataset.return_value = None
        mock_trainer.setup_model.return_value = None
        mock_trainer.setup_optimizer.return_value = None
        
        # Mock model
        mock_model = Mock()
        mock_model.parameters.return_value = [torch.randn(100, 100), torch.randn(50)]  # ~10k params
        mock_trainer.model = mock_model
        
        # Mock dataloader
        mock_batch = {"input_ids": torch.randint(0, 1000, (2, 64))}
        mock_trainer.train_dataloader = [mock_batch] * 3  # 3 batches
        
        # Mock training step
        mock_trainer.training_step.return_value = torch.tensor(2.5)
        
        # Create optimizer
        config = create_quick_test_config()
        opt_config = OptimizationConfig(n_trials=1)
        optimizer = MercuryOptimizer(base_config=config, optimization_config=opt_config)
        
        # Test objective function
        hyperparams = config.sample_config()
        score, metrics = optimizer.objective_function(hyperparams)
        
        # Check results
        assert isinstance(score, float)
        assert isinstance(metrics, dict)
        assert "f1_score" in metrics  # Default primary metric
        assert "training_loss" in metrics
        assert "estimated_throughput" in metrics
    
    def test_convert_hyperparams(self):
        """Test hyperparameter conversion to configs."""
        config = create_quick_test_config()
        optimizer = MercuryOptimizer(base_config=config)
        
        hyperparams = {
            "d_model": 256,
            "num_layers": 4,
            "learning_rate": 1e-4,
            "batch_size": 4,
            "timesteps": 50
        }
        
        model_config, training_config = optimizer._convert_hyperparams(hyperparams)
        
        # Check conversions
        assert model_config.d_model == 256
        assert model_config.num_layers == 4
        assert model_config.timesteps == 50
        assert training_config.learning_rate == 1e-4
        assert training_config.batch_size == 4
    
    def test_apply_constraints(self):
        """Test constraint application."""
        config = create_quick_test_config()
        opt_config = OptimizationConfig(
            max_training_time=100.0,
            max_memory_gb=4.0,
            target_throughput=200.0
        )
        optimizer = MercuryOptimizer(base_config=config, optimization_config=opt_config)
        
        # Test with good metrics
        good_metrics = {
            "params_millions": 1.0,  # 4GB memory usage
            "estimated_throughput": 250.0,  # Above target
            "training_loss": 1.5  # Reasonable loss
        }
        
        score = optimizer._apply_constraints(0.8, good_metrics, {}, 50.0)  # Fast training
        assert score >= 0.8  # Should get throughput bonus
        
        # Test with bad metrics
        bad_metrics = {
            "params_millions": 3.0,  # 12GB memory usage (over limit)
            "estimated_throughput": 50.0,  # Below target
            "training_loss": 10.0  # High loss
        }
        
        score = optimizer._apply_constraints(0.8, bad_metrics, {}, 200.0)  # Slow training
        assert score < 0.8  # Should get penalties


@pytest.mark.integration
class TestOptimizationIntegration:
    """Integration tests for optimization system."""
    
    def test_run_mercury_optimization_minimal(self):
        """Test minimal optimization run."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Run very minimal optimization
            results = run_mercury_optimization(
                strategy=SearchStrategy.RANDOM,
                n_trials=2,  # Minimal trials
                save_dir=Path(temp_dir)
            )
            
            # Check results structure
            assert "best_hyperparams" in results
            assert "best_score" in results
            assert "best_metrics" in results
            assert "total_trials" in results
            
            # Check files were created
            result_dir = Path(temp_dir)
            assert (result_dir / "optimization_results.json").exists()
            assert (result_dir / "trial_history.json").exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])