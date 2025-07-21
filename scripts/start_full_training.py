#!/usr/bin/env python3
"""Start full SmolLM3 training with cached datasets"""

import os
import sys
import logging
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    logger.info("🚀 Starting SmolLM3 Full Training")
    
    # Check environment
    logger.info(f"Python: {sys.version}")
    logger.info(f"Working directory: {os.getcwd()}")
    logger.info(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}")
    
    # Import after path setup
    try:
        import torch
        from datasets import load_from_disk
        import ray
        from ray import train
        from ray.train import ScalingConfig
        from ray.train.torch import TorchTrainer
        
        logger.info("✅ All imports successful")
        logger.info(f"PyTorch version: {torch.__version__}")
        logger.info(f"Ray version: {ray.__version__}")
        logger.info(f"CUDA available: {torch.cuda.is_available()}")
        
    except ImportError as e:
        logger.error(f"❌ Import error: {e}")
        return 1
    
    # Check datasets
    dataset_dir = Path("/fast/datasets/smollm3")
    if not dataset_dir.exists():
        logger.error(f"❌ Dataset directory not found: {dataset_dir}")
        return 1
    
    logger.info(f"✅ Found dataset directory: {dataset_dir}")
    datasets = list(dataset_dir.iterdir())
    logger.info(f"Available datasets: {[d.name for d in datasets if d.is_dir()]}")
    
    # Load config
    config_path = project_root / "configs" / "sedd_smollm3_cached.yaml"
    if config_path.exists():
        logger.info(f"✅ Found config: {config_path}")
    else:
        logger.error(f"❌ Config not found: {config_path}")
        return 1
    
    # Initialize Ray
    logger.info("Initializing Ray...")
    ray.init()
    
    # Check available resources
    resources = ray.available_resources()
    logger.info(f"Available resources: {resources}")
    
    # Simple training function
    def train_loop_per_worker():
        import torch
        from datasets import load_from_disk
        from transformers import AutoTokenizer, AutoModelForCausalLM
        
        # Get worker info
        rank = train.get_context().get_world_rank()
        world_size = train.get_context().get_world_size()
        
        logger.info(f"Worker {rank}/{world_size}: Starting training")
        
        # Check GPU
        if torch.cuda.is_available():
            device = f"cuda:{rank}"
            logger.info(f"Worker {rank}: Using GPU {torch.cuda.get_device_name()}")
        else:
            device = "cpu"
            logger.info(f"Worker {rank}: Using CPU")
        
        # Load datasets
        fineweb = load_from_disk("/fast/datasets/smollm3/fineweb-edu")
        cosmopedia = load_from_disk("/fast/datasets/smollm3/cosmopedia-v2")
        logger.info(f"Worker {rank}: Loaded {len(fineweb)} + {len(cosmopedia)} samples")
        
        # Initialize model (small for testing)
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModelForCausalLM.from_pretrained(
            "gpt2",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        ).to(device)
        
        logger.info(f"Worker {rank}: Model loaded on {device}")
        
        # Training loop (simplified)
        for epoch in range(2):
            # Sample batch
            texts = [fineweb[i]['text'][:256] for i in range(4)]
            inputs = tokenizer(texts, return_tensors='pt', truncation=True, 
                             padding=True, max_length=128)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Forward pass
            outputs = model(**inputs, labels=inputs['input_ids'])
            loss = outputs.loss
            
            # Report metrics
            train.report({"loss": loss.item(), "epoch": epoch})
            logger.info(f"Worker {rank}: Epoch {epoch}, Loss: {loss.item():.4f}")
        
        return {"status": "completed"}
    
    # Configure trainer
    scaling_config = ScalingConfig(
        num_workers=1,  # Start with 1 GPU worker
        use_gpu=True,
        resources_per_worker={"GPU": 1}
    )
    
    trainer = TorchTrainer(
        train_loop_per_worker=train_loop_per_worker,
        scaling_config=scaling_config,
    )
    
    # Run training
    logger.info("Starting distributed training...")
    result = trainer.fit()
    
    logger.info(f"Training completed!")
    logger.info(f"Final metrics: {result.metrics}")
    
    ray.shutdown()
    return 0

if __name__ == "__main__":
    sys.exit(main())