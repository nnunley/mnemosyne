"""
Perplexity Monitoring with Early Exit
=====================================

Monitors perplexity trends during training and triggers early exit
when perplexity increases beyond threshold.
"""

import logging
import math
from collections import deque
from dataclasses import dataclass
from typing import Dict, Any, Optional
import numpy as np

logger = logging.getLogger(__name__)


@dataclass 
class PerplexityMonitorConfig:
    """Configuration for perplexity monitoring."""
    
    # Monitoring settings
    enabled: bool = True
    window_size: int = 10
    patience: int = 5
    threshold_percent: float = 15.0
    
    # Baseline settings
    baseline_warmup_steps: int = 5
    baseline_update_interval: int = 10
    
    # Early exit settings
    enable_early_exit: bool = True
    min_steps_before_exit: int = 100


class PerplexityMonitor:
    """
    Monitor perplexity trends and detect when to exit training.
    
    Features:
    - Percentage-based threshold detection
    - Adaptive baseline tracking
    - Trend analysis with patience
    - Early exit recommendations
    """
    
    def __init__(self, config: PerplexityMonitorConfig):
        self.config = config
        
        # History tracking
        self.loss_history = deque(maxlen=config.window_size * 3)
        self.perplexity_history = deque(maxlen=config.window_size * 3)
        
        # State tracking
        self.steps = 0
        self.consecutive_increases = 0
        self.best_perplexity = float('inf')
        self.baseline_perplexity = None
        self.baseline_loss = None
        
        # Exit tracking
        self.should_exit = False
        self.exit_reason = ""
        
        if config.enabled:
            logger.info("✅ Perplexity Monitor initialized")
            logger.info(f"   Window size: {config.window_size}")
            logger.info(f"   Patience: {config.patience}")
            logger.info(f"   Threshold: {config.threshold_percent:.1f}%")
    
    def update(self, loss: float) -> Dict[str, Any]:
        """
        Update perplexity tracking with new loss value.
        
        Args:
            loss: Current training loss
            
        Returns:
            Dictionary with monitoring metrics and recommendations
        """
        if not self.config.enabled:
            return {"monitoring_enabled": False}
        
        self.steps += 1
        
        # Calculate perplexity (cap to prevent overflow)
        perplexity = math.exp(min(loss, 10.0))
        
        # Update history
        self.loss_history.append(loss)
        self.perplexity_history.append(perplexity)
        
        # Track best perplexity
        if perplexity < self.best_perplexity:
            self.best_perplexity = perplexity
        
        # Establish baseline
        self._update_baseline()
        
        # Check for threshold violations
        violation_info = self._check_threshold_violation()
        
        # Build metrics
        metrics = {
            "perplexity/current": perplexity,
            "perplexity/best": self.best_perplexity,
            "perplexity/baseline": self.baseline_perplexity,
            "perplexity/consecutive_increases": self.consecutive_increases,
            "perplexity/should_exit": self.should_exit,
            "perplexity/exit_reason": self.exit_reason,
            "perplexity/steps": self.steps,
        }
        
        # Add trend information
        if len(self.perplexity_history) >= 5:
            recent_trend = list(self.perplexity_history)[-5:]
            metrics["perplexity/trend_last_5"] = recent_trend
            metrics["perplexity/trend_mean"] = np.mean(recent_trend)
            metrics["perplexity/trend_std"] = np.std(recent_trend)
        
        # Add violation info
        metrics.update(violation_info)
        
        # Log significant events
        if self.should_exit and not self.exit_reason.startswith("logged"):
            logger.warning(f"🛑 Perplexity monitor recommends early exit: {self.exit_reason}")
            self.exit_reason = f"logged_{self.exit_reason}"  # Prevent repeated logging
        
        return metrics
    
    def _update_baseline(self):
        """Update baseline perplexity tracking."""
        # Initial baseline
        if self.baseline_perplexity is None and len(self.perplexity_history) >= self.config.baseline_warmup_steps:
            # Use average of first N values
            warmup_values = list(self.perplexity_history)[:self.config.baseline_warmup_steps]
            self.baseline_perplexity = np.mean(warmup_values)
            self.baseline_loss = np.mean(list(self.loss_history)[:self.config.baseline_warmup_steps])
            logger.info(f"📊 Established baseline perplexity: {self.baseline_perplexity:.2f}")
        
        # Periodic baseline update (track improvements)
        if self.baseline_perplexity is not None and self.steps % self.config.baseline_update_interval == 0:
            # Update baseline if we've seen consistent improvement
            recent_window = min(self.config.baseline_update_interval, len(self.perplexity_history))
            recent_values = list(self.perplexity_history)[-recent_window:]
            recent_mean = np.mean(recent_values)
            
            # Update if improved by at least 5%
            if recent_mean < self.baseline_perplexity * 0.95:
                old_baseline = self.baseline_perplexity
                self.baseline_perplexity = recent_mean
                self.baseline_loss = np.mean(list(self.loss_history)[-recent_window:])
                logger.info(f"📊 Updated baseline: {old_baseline:.2f} → {self.baseline_perplexity:.2f}")
    
    def _check_threshold_violation(self) -> Dict[str, Any]:
        """Check if perplexity has increased beyond threshold."""
        violation_info = {}
        
        # Need baseline and enough history
        if self.baseline_perplexity is None or len(self.perplexity_history) < 3:
            return violation_info
        
        # Don't exit too early
        if self.config.enable_early_exit and self.steps < self.config.min_steps_before_exit:
            return violation_info
        
        # Calculate recent average
        recent_window = min(3, len(self.perplexity_history))
        recent_avg = np.mean(list(self.perplexity_history)[-recent_window:])
        
        # Calculate percentage increase
        percent_increase = ((recent_avg - self.baseline_perplexity) / self.baseline_perplexity) * 100
        violation_info["perplexity/percent_increase"] = percent_increase
        
        # Check threshold
        if percent_increase > self.config.threshold_percent:
            # Verify this is a trend, not a spike
            trend_window = min(5, len(self.perplexity_history))
            trend_values = list(self.perplexity_history)[-trend_window:]
            
            if len(trend_values) >= 3:
                # Count values above threshold
                threshold_value = self.baseline_perplexity * (1 + self.config.threshold_percent / 100)
                above_threshold = sum(1 for p in trend_values if p > threshold_value)
                
                # Majority above threshold indicates trend
                if above_threshold >= len(trend_values) // 2:
                    self.consecutive_increases += 1
                    violation_info["perplexity/violation_detected"] = True
                else:
                    self.consecutive_increases = max(0, self.consecutive_increases - 1)
            else:
                self.consecutive_increases += 1
        else:
            # Reset counter if below threshold
            self.consecutive_increases = max(0, self.consecutive_increases - 1)
        
        # Check if we should exit
        if self.config.enable_early_exit and self.consecutive_increases >= self.config.patience:
            self.should_exit = True
            self.exit_reason = (
                f"perplexity_increased_{percent_increase:.1f}%_"
                f"vs_baseline_{self.baseline_perplexity:.2f}_"
                f"after_{self.consecutive_increases}_consecutive_violations"
            )
            violation_info["perplexity/exit_triggered"] = True
        
        return violation_info
    
    def reset(self):
        """Reset monitor state (useful for stage transitions)."""
        self.loss_history.clear()
        self.perplexity_history.clear()
        self.steps = 0
        self.consecutive_increases = 0
        self.baseline_perplexity = None
        self.baseline_loss = None
        self.should_exit = False
        self.exit_reason = ""
        # Keep best_perplexity across resets
        
        logger.info("🔄 Perplexity monitor reset")
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics."""
        if not self.perplexity_history:
            return {}
        
        perplexities = list(self.perplexity_history)
        losses = list(self.loss_history)
        
        return {
            "total_steps": self.steps,
            "best_perplexity": self.best_perplexity,
            "final_perplexity": perplexities[-1] if perplexities else None,
            "mean_perplexity": np.mean(perplexities),
            "std_perplexity": np.std(perplexities),
            "final_loss": losses[-1] if losses else None,
            "mean_loss": np.mean(losses),
            "baseline_perplexity": self.baseline_perplexity,
            "exit_triggered": self.should_exit,
            "exit_reason": self.exit_reason,
        }