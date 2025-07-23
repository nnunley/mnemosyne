#!/usr/bin/env python3
"""
Launcher for 1B token training that fixes import issues
"""
import os
import sys

# Add the project root to the path
sys.path.insert(0, '/fast/diffusion_model')

# Set up the configuration for 1B tokens
print("🚀 1B Token Training with MoE + TTRL")
print("=====================================")
print("Configuration:")
print("  - Total tokens: ~1 billion")
print("  - Batch size: 16 (effective: 256)")
print("  - Batches per stage: 800")
print("  - MoE: 8 experts (Stage 8)")
print("  - TTRL evaluation: Stages 5, 8, 10")
print("")

# Import after fixing the path
try:
    # First, let's check what's available
    import torch
    print(f"✅ PyTorch {torch.__version__}")
    print(f"✅ CUDA available: {torch.cuda.is_available()}")
    
    # Now try to run the actual training with modifications
    # We'll need to modify the config inline
    exec("""
# Import what we need
import torch
import torch.nn as nn
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional
import time
import logging

# Define TrainingConfig first
@dataclass
class TrainingConfig:
    # Model
    vocab_size: int = 50257
    hidden_size: int = 768
    num_layers: int = 12
    num_heads: int = 12
    max_length: int = 1024
    
    # Training - MODIFIED FOR 1B TOKENS
    learning_rate: float = 5e-4
    batch_size: int = 16  # Changed from 8
    gradient_accumulation_steps: int = 16  # Changed from 4
    max_grad_norm: float = 1.0
    weight_decay: float = 0.01
    warmup_steps: int = 2000  # Increased
    
    # Stage progression - MODIFIED FOR 1B TOKENS
    batches_per_stage: int = 800  # Changed from 500
    evaluation_frequency: int = 50
    save_frequency: int = 100
    
    # Perplexity monitoring
    perplexity_window_size: int = 10
    perplexity_patience: int = 5
    perplexity_threshold_percent: float = 15.0
    
    # MoE configuration (NEW)
    enable_moe: bool = True
    moe_start_stage: int = 8
    num_experts: int = 8
    experts_per_token: int = 2
    
    # TTRL configuration (NEW)
    enable_ttrl: bool = True
    ttrl_stages: List[int] = field(default_factory=lambda: [5, 8, 10])
    ttrl_adaptation_steps: int = 100
    
    # Infrastructure
    mlflow_uri: str = "http://<gpu-host>:30500"
    experiment_name: str = "1B-tokens-moe-ttrl"
    use_ray: bool = True
    num_workers: int = 2
    
    # Memory management
    max_memory_usage: float = 0.85
    cleanup_frequency: int = 100
    
    # ByteDance PMA
    pma_enabled: bool = True
    pma_ema_decay: float = 0.999
    pma_checkpoint_interval: int = 100

# Now load and run the actual training script
script_path = '/fast/diffusion_model/scripts/train_clean_end_to_end_stages_1_10.py'
with open(script_path, 'r') as f:
    script_content = f.read()
    
# Execute the script with our config
exec(script_content)
""")
    
except Exception as e:
    print(f"❌ Error during training: {e}")
    import traceback
    traceback.print_exc()
    
    # Fallback: Try a simpler approach
    print("\n🔄 Attempting fallback approach...")
    
    # Just set the configuration and run
    os.environ['BATCHES_PER_STAGE'] = '800'
    os.environ['BATCH_SIZE'] = '16'
    os.environ['GRADIENT_ACCUMULATION'] = '16'
    
    # Try importing the main function directly
    try:
        from scripts.train_clean_end_to_end_stages_1_10 import main
        main()
    except:
        print("❌ Fallback also failed")
        sys.exit(1)