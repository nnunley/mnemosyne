"""Optimization presets and configurations."""

from .quality import create_quality_config, run_quality_optimization
from .performance import create_performance_config, run_performance_optimization

__all__ = [
    "create_quality_config",
    "run_quality_optimization", 
    "create_performance_config",
    "run_performance_optimization"
]