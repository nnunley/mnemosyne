"""
Unit tests for visualization functionality.
"""

import pytest
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for testing
import matplotlib.pyplot as plt
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
import tempfile

from src.models.mercury import MercuryModel
from src.config import ModelConfig
from src.visualization import (
    DiffusionVisualizer, 
    TokenEvolutionVisualizer,
    create_diffusion_demo
)


class MockTokenizer:
    """Mock tokenizer for testing."""
    
    def __init__(self, vocab_size=100):
        self.vocab_size = vocab_size
    
    def encode(self, text, return_tensors=None):
        # Simple hash-based encoding for consistent results
        tokens = [hash(word) % self.vocab_size for word in text.split()]
        if return_tensors == "pt":
            return torch.tensor([tokens])
        return tokens
    
    def decode(self, token_ids, skip_special_tokens=True):
        if torch.is_tensor(token_ids):
            token_ids = token_ids.tolist()
        return " ".join([f"word_{tid}" for tid in token_ids])


@pytest.fixture
def mock_model():
    """Create a mock Mercury model for testing."""
    config = ModelConfig(
        vocab_size=100,
        d_model=64,
        num_layers=2,
        num_heads=4,
        max_seq_len=32,
        timesteps=10
    )
    model = MercuryModel(config=config)
    model.eval()
    return model


@pytest.fixture
def mock_tokenizer():
    """Create a mock tokenizer."""
    return MockTokenizer(vocab_size=100)


@pytest.fixture
def diffusion_visualizer(mock_model, mock_tokenizer):
    """Create a diffusion visualizer for testing."""
    return DiffusionVisualizer(mock_model, mock_tokenizer, figsize=(8, 6))


class TestDiffusionVisualizer:
    """Test diffusion visualizer functionality."""
    
    def test_initialization(self, diffusion_visualizer, mock_model, mock_tokenizer):
        """Test visualizer initialization."""
        viz = diffusion_visualizer
        assert viz.model == mock_model
        assert viz.tokenizer == mock_tokenizer
        assert viz.figsize == (8, 6)
        assert viz.cmap == "viridis"
        assert viz.current_step == 0
        assert viz.denoising_steps == []
    
    def test_decode_tokens(self, diffusion_visualizer):
        """Test token decoding."""
        viz = diffusion_visualizer
        tokens = torch.tensor([1, 2, 3, 4])
        
        decoded = viz._decode_tokens(tokens)
        assert isinstance(decoded, str)
        assert "word_" in decoded
    
    def test_capture_denoising_process(self, diffusion_visualizer):
        """Test capturing denoising process."""
        viz = diffusion_visualizer
        
        # Mock model forward pass
        with patch.object(viz.model, 'forward') as mock_forward:
            # Create mock output with correct shape
            batch_size, seq_len, vocab_size = 1, 16, 100
            mock_logits = torch.randn(batch_size, seq_len, vocab_size)
            mock_forward.return_value = mock_logits
            
            data = viz.capture_denoising_process(
                prompt_text="test prompt",
                seq_len=16,
                num_steps=5,
                temperature=1.0
            )
            
            # Check returned data structure
            assert "prompt" in data
            assert "final_text" in data
            assert "num_steps" in data
            assert data["prompt"] == "test prompt"
            assert data["num_steps"] == 5
            assert len(viz.denoising_steps) == 5
            
            # Check step data structure
            step = viz.denoising_steps[0]
            assert "step" in step
            assert "timestep" in step
            assert "tokens" in step
            assert "probabilities" in step
            assert "text" in step
    
    def test_capture_denoising_short_text(self, diffusion_visualizer):
        """Test denoising with short text that doesn't need multiple steps."""
        viz = diffusion_visualizer
        
        with patch.object(viz.model, 'forward') as mock_forward:
            mock_logits = torch.randn(1, 8, 100)
            mock_forward.return_value = mock_logits
            
            data = viz.capture_denoising_process(
                prompt_text="short",
                seq_len=8,
                num_steps=3,
                save_all_steps=False
            )
            
            assert data["num_steps"] == 0  # No steps saved
            assert len(viz.denoising_steps) == 0
    
    def test_create_static_summary_no_data(self, diffusion_visualizer):
        """Test static summary creation without captured data."""
        viz = diffusion_visualizer
        
        with pytest.raises(Exception):  # ValidationError
            viz.create_static_summary({})
    
    def test_create_static_summary_with_data(self, diffusion_visualizer):
        """Test static summary creation with data."""
        viz = diffusion_visualizer
        
        # Create mock denoising steps
        viz.denoising_steps = []
        for i in range(3):
            step_data = {
                "step": i,
                "timestep": 10 - i,
                "tokens": torch.randint(0, 100, (1, 16)),
                "probabilities": torch.rand(1, 16, 100),
                "text": f"step {i} text"
            }
            viz.denoising_steps.append(step_data)
        
        data = {"prompt": "test prompt"}
        
        fig = viz.create_static_summary(data)
        assert fig is not None
        plt.close(fig)
    
    def test_save_visualization_gif_no_data(self, diffusion_visualizer):
        """Test GIF saving without data."""
        viz = diffusion_visualizer
        
        with pytest.raises(Exception):  # ValidationError
            viz.save_visualization_gif("test.gif")
    
    @patch('matplotlib.animation.PillowWriter')
    @patch('matplotlib.animation.FuncAnimation')
    def test_save_visualization_gif_with_data(self, mock_anim, mock_writer, diffusion_visualizer):
        """Test GIF saving with data."""
        viz = diffusion_visualizer
        
        # Create mock data
        viz.denoising_steps = [{"step": 0, "timestep": 10}]
        viz.fig = plt.figure()
        
        # Mock animation save
        mock_anim_instance = MagicMock()
        mock_anim.return_value = mock_anim_instance
        
        with tempfile.NamedTemporaryFile(suffix=".gif") as tmp:
            viz.save_visualization_gif(tmp.name, fps=1, quality="low")
            
            # Verify animation was created and saved
            mock_anim.assert_called_once()
            mock_anim_instance.save.assert_called_once()
        
        plt.close(viz.fig)


class TestTokenEvolutionVisualizer:
    """Test token evolution visualizer."""
    
    def test_initialization(self, mock_model, mock_tokenizer):
        """Test token evolution visualizer initialization."""
        viz = TokenEvolutionVisualizer(mock_model, mock_tokenizer)
        assert viz.model == mock_model
        assert viz.tokenizer == mock_tokenizer
    
    def test_track_token_evolution(self, mock_model, mock_tokenizer):
        """Test token evolution tracking."""
        viz = TokenEvolutionVisualizer(mock_model, mock_tokenizer)
        
        with patch.object(mock_model, 'forward') as mock_forward:
            # Mock model output
            mock_logits = torch.randn(1, 20, 100)
            mock_forward.return_value = mock_logits
            
            evolution_data = viz.track_token_evolution(
                prompt_text="test prompt",
                target_positions=[5, 6, 7],
                num_steps=3
            )
            
            # Check data structure
            assert isinstance(evolution_data, dict)
            assert 5 in evolution_data
            assert 6 in evolution_data
            assert 7 in evolution_data
            
            # Check position data
            pos_data = evolution_data[5]
            assert "tokens" in pos_data
            assert "probs" in pos_data
            assert len(pos_data["tokens"]) == 3  # num_steps
            assert len(pos_data["probs"]) == 3
    
    def test_visualize_token_evolution(self, mock_model, mock_tokenizer):
        """Test token evolution visualization."""
        viz = TokenEvolutionVisualizer(mock_model, mock_tokenizer)
        
        # Create mock evolution data
        evolution_data = {
            5: {
                "tokens": [10, 15, 20],
                "probs": [torch.rand(100) for _ in range(3)]
            },
            6: {
                "tokens": [25, 30, 35],
                "probs": [torch.rand(100) for _ in range(3)]
            }
        }
        
        fig = viz.visualize_token_evolution(evolution_data)
        assert fig is not None
        plt.close(fig)
    
    def test_visualize_single_position(self, mock_model, mock_tokenizer):
        """Test visualization with single position."""
        viz = TokenEvolutionVisualizer(mock_model, mock_tokenizer)
        
        evolution_data = {
            3: {
                "tokens": [1, 2, 3, 4],
                "probs": [torch.rand(100) for _ in range(4)]
            }
        }
        
        fig = viz.visualize_token_evolution(evolution_data)
        assert fig is not None
        plt.close(fig)


class TestCreateDiffusionDemo:
    """Test complete diffusion demo creation."""
    
    @patch('pathlib.Path.mkdir')
    @patch('matplotlib.pyplot.savefig')
    @patch('matplotlib.pyplot.show')
    def test_create_diffusion_demo_non_interactive(
        self, mock_show, mock_savefig, mock_mkdir, mock_model, mock_tokenizer
    ):
        """Test complete demo creation in non-interactive mode."""
        
        with patch.object(mock_model, 'forward') as mock_forward:
            mock_logits = torch.randn(1, 32, 100)
            mock_forward.return_value = mock_logits
            
            with tempfile.TemporaryDirectory() as tmp_dir:
                results = create_diffusion_demo(
                    model=mock_model,
                    tokenizer=mock_tokenizer,
                    prompt="test prompt",
                    output_dir=tmp_dir,
                    interactive=False
                )
                
                # Check results structure
                assert "data" in results
                assert "output_dir" in results
                assert "files_created" in results
                
                assert results["output_dir"] == tmp_dir
                assert len(results["files_created"]) >= 3
                
                # Check data structure
                data = results["data"]
                assert "prompt" in data
                assert "final_text" in data
                assert data["prompt"] == "test prompt"
    
    @patch('pathlib.Path.mkdir')
    @patch('matplotlib.pyplot.show')
    def test_create_diffusion_demo_interactive(
        self, mock_show, mock_mkdir, mock_model, mock_tokenizer
    ):
        """Test demo creation in interactive mode."""
        
        with patch.object(mock_model, 'forward') as mock_forward:
            mock_logits = torch.randn(1, 32, 100)
            mock_forward.return_value = mock_logits
            
            with tempfile.TemporaryDirectory() as tmp_dir:
                results = create_diffusion_demo(
                    model=mock_model,
                    tokenizer=mock_tokenizer,
                    prompt="interactive test",
                    output_dir=tmp_dir,
                    interactive=True
                )
                
                # Should still return valid results
                assert "data" in results
                assert results["data"]["prompt"] == "interactive test"
                
                # Interactive mode should call show
                mock_show.assert_called_once()


class TestVisualizationUtilities:
    """Test visualization utility functions."""
    
    def test_mock_tokenizer_encode(self):
        """Test mock tokenizer encoding."""
        tokenizer = MockTokenizer(vocab_size=50)
        
        # Test string encoding
        tokens = tokenizer.encode("hello world")
        assert isinstance(tokens, list)
        assert len(tokens) == 2
        assert all(0 <= t < 50 for t in tokens)
        
        # Test tensor encoding
        tensor_tokens = tokenizer.encode("hello world", return_tensors="pt")
        assert torch.is_tensor(tensor_tokens)
        assert tensor_tokens.shape[0] == 1
        assert tensor_tokens.shape[1] == 2
    
    def test_mock_tokenizer_decode(self):
        """Test mock tokenizer decoding."""
        tokenizer = MockTokenizer(vocab_size=50)
        
        # Test list decoding
        tokens = [1, 2, 3]
        text = tokenizer.decode(tokens)
        assert isinstance(text, str)
        assert "word_" in text
        
        # Test tensor decoding
        tensor_tokens = torch.tensor([1, 2, 3])
        text = tokenizer.decode(tensor_tokens)
        assert isinstance(text, str)
        assert "word_" in text
    
    def test_mock_tokenizer_consistency(self):
        """Test that encoding/decoding is consistent."""
        tokenizer = MockTokenizer(vocab_size=100)
        
        original_text = "test consistency check"
        tokens = tokenizer.encode(original_text)
        decoded_text = tokenizer.decode(tokens)
        
        # Re-encode decoded text should give same tokens
        retokens = tokenizer.encode(decoded_text)
        assert len(tokens) == len(retokens)


class TestVisualizationIntegration:
    """Integration tests for visualization components."""
    
    def test_end_to_end_visualization_pipeline(self, mock_model, mock_tokenizer):
        """Test complete visualization pipeline."""
        
        with patch.object(mock_model, 'forward') as mock_forward:
            # Setup mock model response
            batch_size, seq_len, vocab_size = 1, 16, 100
            mock_logits = torch.randn(batch_size, seq_len, vocab_size)
            mock_forward.return_value = mock_logits
            
            # Create visualizer
            viz = DiffusionVisualizer(mock_model, mock_tokenizer)
            
            # Capture process
            data = viz.capture_denoising_process(
                prompt_text="integration test",
                seq_len=16,
                num_steps=3
            )
            
            # Create visualizations
            static_fig = viz.create_static_summary(data)
            assert static_fig is not None
            
            # Test token evolution
            token_viz = TokenEvolutionVisualizer(mock_model, mock_tokenizer)
            evolution_data = token_viz.track_token_evolution(
                "integration test", [5, 6], num_steps=3
            )
            
            evolution_fig = token_viz.visualize_token_evolution(evolution_data)
            assert evolution_fig is not None
            
            # Cleanup
            plt.close(static_fig)
            plt.close(evolution_fig)
    
    def test_visualization_with_different_parameters(self, mock_model, mock_tokenizer):
        """Test visualization with various parameter combinations."""
        
        with patch.object(mock_model, 'forward') as mock_forward:
            mock_logits = torch.randn(1, 20, 100)
            mock_forward.return_value = mock_logits
            
            viz = DiffusionVisualizer(mock_model, mock_tokenizer)
            
            # Test different parameters
            test_cases = [
                {"seq_len": 10, "num_steps": 2, "temperature": 0.5},
                {"seq_len": 20, "num_steps": 5, "temperature": 1.0},
                {"seq_len": 15, "num_steps": 3, "temperature": 1.5},
            ]
            
            for params in test_cases:
                data = viz.capture_denoising_process(
                    prompt_text="parameter test",
                    **params
                )
                
                assert data["num_steps"] == params["num_steps"]
                assert len(viz.denoising_steps) == params["num_steps"]
                
                # Verify step data integrity
                for i, step in enumerate(viz.denoising_steps):
                    assert step["step"] == i
                    assert step["tokens"].shape[1] == params["seq_len"]
                    assert step["probabilities"].shape[1] == params["seq_len"]