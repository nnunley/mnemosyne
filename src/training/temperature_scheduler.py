"""
Temperature Scheduler for SEDD Training

Implements adaptive temperature scheduling for Score Entropy Loss based on the SEDD paper.
Temperature range: 0.8-1.0 as specified in the paper for optimal training stability.
"""

import math
from typing import Optional, Union

import torch


class TemperatureScheduler:
    """
    Manages temperature scheduling during SEDD training.

    The SEDD paper recommends temperature scaling in the range 0.8-1.0 for
    training stability and optimal performance.
    """

    def __init__(
        self,
        initial_temperature: float = 1.0,
        final_temperature: float = 0.8,
        schedule_type: str = "cosine",
        warmup_steps: int = 1000,
        total_steps: Optional[int] = None,
    ):
        """
        Initialize temperature scheduler.

        Args:
            initial_temperature: Starting temperature (default: 1.0)
            final_temperature: Final temperature (default: 0.8)
            schedule_type: Type of schedule ("linear", "cosine", "adaptive")
            warmup_steps: Steps to warmup before decay
            total_steps: Total training steps for schedules that need it
        """
        # Validate temperature range per SEDD paper
        assert 0.8 <= final_temperature <= 1.0, "SEDD paper recommends temperature in [0.8, 1.0]"
        assert 0.8 <= initial_temperature <= 1.0, "SEDD paper recommends temperature in [0.8, 1.0]"

        self.initial_temperature = initial_temperature
        self.final_temperature = final_temperature
        self.schedule_type = schedule_type
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps

        # For adaptive scheduling based on loss
        self.loss_history = []
        self.current_temperature = initial_temperature

    def get_temperature(self, step: int, loss: Optional[float] = None) -> float:
        """
        Get temperature for current training step.

        Args:
            step: Current training step
            loss: Current loss value (for adaptive scheduling)

        Returns:
            Temperature value in range [0.8, 1.0]
        """
        if step < self.warmup_steps:
            # Keep initial temperature during warmup
            return self.initial_temperature

        if self.schedule_type == "constant":
            return self.initial_temperature

        elif self.schedule_type == "linear":
            if self.total_steps is None:
                raise ValueError("Linear schedule requires total_steps")

            progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            progress = min(1.0, max(0.0, progress))

            temperature = (
                self.initial_temperature
                - (self.initial_temperature - self.final_temperature) * progress
            )

        elif self.schedule_type == "cosine":
            if self.total_steps is None:
                raise ValueError("Cosine schedule requires total_steps")

            progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            progress = min(1.0, max(0.0, progress))

            # Cosine annealing
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            temperature = (
                self.final_temperature
                + (self.initial_temperature - self.final_temperature) * cosine_decay
            )

        elif self.schedule_type == "adaptive":
            # Adaptive scheduling based on loss improvement
            if loss is not None:
                self.loss_history.append(loss)

            if len(self.loss_history) > 100:
                # Check loss trend over last 100 steps
                recent_losses = self.loss_history[-100:]
                avg_recent = sum(recent_losses[-50:]) / 50
                avg_previous = sum(recent_losses[:50]) / 50

                # If loss is improving, we can be more aggressive (lower temperature)
                if avg_recent < avg_previous * 0.95:  # 5% improvement
                    self.current_temperature = max(
                        self.final_temperature, self.current_temperature - 0.01
                    )
                # If loss is stagnating, increase temperature slightly
                elif avg_recent > avg_previous * 0.99:  # Less than 1% improvement
                    self.current_temperature = min(
                        self.initial_temperature, self.current_temperature + 0.005
                    )

            temperature = self.current_temperature

        else:
            raise ValueError(f"Unknown schedule type: {self.schedule_type}")

        # Ensure temperature stays in valid range
        return max(self.final_temperature, min(self.initial_temperature, temperature))

    def state_dict(self) -> dict:
        """Save scheduler state."""
        return {
            "initial_temperature": self.initial_temperature,
            "final_temperature": self.final_temperature,
            "schedule_type": self.schedule_type,
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "loss_history": self.loss_history,
            "current_temperature": self.current_temperature,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        """Load scheduler state."""
        self.initial_temperature = state_dict["initial_temperature"]
        self.final_temperature = state_dict["final_temperature"]
        self.schedule_type = state_dict["schedule_type"]
        self.warmup_steps = state_dict["warmup_steps"]
        self.total_steps = state_dict["total_steps"]
        self.loss_history = state_dict["loss_history"]
        self.current_temperature = state_dict["current_temperature"]


def create_temperature_scheduler(config: dict) -> TemperatureScheduler:
    """
    Create temperature scheduler from configuration.

    Args:
        config: Configuration dictionary with temperature settings

    Returns:
        Configured TemperatureScheduler
    """
    return TemperatureScheduler(
        initial_temperature=config.get("initial_temperature", 1.0),
        final_temperature=config.get("final_temperature", 0.8),
        schedule_type=config.get("temperature_schedule", "cosine"),
        warmup_steps=config.get("warmup_steps", 1000),
        total_steps=config.get("total_steps", None),
    )
