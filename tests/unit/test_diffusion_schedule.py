import pytest
import torch
import numpy as np
from src.models.diffusion import NoiseSchedule


class TestNoiseSchedule:
    """Test cases for diffusion noise schedule - starting with linear schedule only (KISS)."""
    
    def test_init_with_defaults(self):
        """Test that NoiseSchedule initializes with reasonable defaults."""
        schedule = NoiseSchedule()
        assert schedule.timesteps == 1000
        assert schedule.schedule_type == "linear"
    
    def test_init_with_custom_timesteps(self):
        """Test initialization with custom timesteps."""
        schedule = NoiseSchedule(timesteps=100)
        assert schedule.timesteps == 100
    
    def test_beta_schedule_shape(self):
        """Test that beta schedule has correct shape."""
        schedule = NoiseSchedule(timesteps=100)
        betas = schedule.get_betas()
        assert betas.shape == (100,)
        assert isinstance(betas, torch.Tensor)
    
    def test_beta_schedule_range(self):
        """Test that beta values are in valid range [0, 1]."""
        schedule = NoiseSchedule(timesteps=100)
        betas = schedule.get_betas()
        assert torch.all(betas >= 0)
        assert torch.all(betas <= 1)
    
    def test_alpha_schedule_properties(self):
        """Test alpha schedule mathematical properties."""
        schedule = NoiseSchedule(timesteps=100)
        alphas = schedule.get_alphas()
        betas = schedule.get_betas()
        
        # alpha_t = 1 - beta_t
        expected_alphas = 1 - betas
        assert torch.allclose(alphas, expected_alphas)
    
    def test_alpha_bar_schedule_properties(self):
        """Test alpha_bar schedule mathematical properties."""
        schedule = NoiseSchedule(timesteps=100)
        alpha_bar = schedule.get_alpha_bar()
        alphas = schedule.get_alphas()
        
        # alpha_bar_t = prod(alpha_s) for s = 1 to t
        expected_alpha_bar = torch.cumprod(alphas, dim=0)
        assert torch.allclose(alpha_bar, expected_alpha_bar)
    
    def test_forward_diffusion_process(self):
        """Test forward diffusion process q(x_t | x_0)."""
        schedule = NoiseSchedule(timesteps=10)
        
        # Create simple test data
        x0 = torch.tensor([1.0, 2.0, 3.0])
        t = torch.tensor([5])
        
        # Forward process should return noisy version
        xt, noise = schedule.forward_diffusion(x0, t)
        
        assert xt.shape == x0.shape
        assert noise.shape == x0.shape
        assert isinstance(xt, torch.Tensor)
        assert isinstance(noise, torch.Tensor)
    
    def test_forward_diffusion_deterministic_with_seed(self):
        """Test that forward diffusion is deterministic with same seed."""
        schedule = NoiseSchedule(timesteps=10)
        x0 = torch.tensor([1.0, 2.0, 3.0])
        t = torch.tensor([5])
        
        # Set seed for reproducibility
        torch.manual_seed(42)
        xt1, noise1 = schedule.forward_diffusion(x0, t)
        
        torch.manual_seed(42)
        xt2, noise2 = schedule.forward_diffusion(x0, t)
        
        assert torch.allclose(xt1, xt2)
        assert torch.allclose(noise1, noise2)


class TestCosineNoiseSchedule:
    """Test cases for cosine noise schedule."""
    
    def test_init_with_cosine_schedule(self):
        """Test initialization with cosine schedule."""
        schedule = NoiseSchedule(timesteps=100, schedule_type="cosine")
        assert schedule.timesteps == 100
        assert schedule.schedule_type == "cosine"
    
    def test_cosine_beta_schedule_shape(self):
        """Test that cosine beta schedule has correct shape."""
        schedule = NoiseSchedule(timesteps=100, schedule_type="cosine")
        betas = schedule.get_betas()
        assert betas.shape == (100,)
        assert isinstance(betas, torch.Tensor)
    
    def test_cosine_beta_schedule_range(self):
        """Test that cosine beta values are in valid range [0, 1]."""
        schedule = NoiseSchedule(timesteps=100, schedule_type="cosine")
        betas = schedule.get_betas()
        assert torch.all(betas >= 0)
        assert torch.all(betas <= 1)
    
    def test_cosine_vs_linear_differences(self):
        """Test that cosine and linear schedules produce different beta values."""
        linear_schedule = NoiseSchedule(timesteps=100, schedule_type="linear")
        cosine_schedule = NoiseSchedule(timesteps=100, schedule_type="cosine")
        
        linear_betas = linear_schedule.get_betas()
        cosine_betas = cosine_schedule.get_betas()
        
        # They should be different
        assert not torch.allclose(linear_betas, cosine_betas)
    
    def test_cosine_schedule_properties(self):
        """Test mathematical properties of cosine schedule."""
        schedule = NoiseSchedule(timesteps=100, schedule_type="cosine")
        alpha_bar = schedule.get_alpha_bar()
        
        # Alpha_bar should start near 1 and end near 0
        assert alpha_bar[0] > 0.9  # Should start high
        assert alpha_bar[-1] < 0.1  # Should end low
        
        # Should be monotonically decreasing
        for i in range(1, len(alpha_bar)):
            assert alpha_bar[i] <= alpha_bar[i-1]
    
    def test_cosine_forward_diffusion(self):
        """Test forward diffusion with cosine schedule works."""
        schedule = NoiseSchedule(timesteps=10, schedule_type="cosine")
        x0 = torch.tensor([1.0, 2.0, 3.0])
        t = torch.tensor([5])
        
        xt, noise = schedule.forward_diffusion(x0, t)
        
        assert xt.shape == x0.shape
        assert noise.shape == x0.shape
        assert isinstance(xt, torch.Tensor)
        assert isinstance(noise, torch.Tensor)