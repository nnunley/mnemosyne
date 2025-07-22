import logging

import torch
import torch.nn as nn
from transformers import GPT2Config, GPT2LMHeadModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration for smaller models
small_config = GPT2Config(
    vocab_size=50257,
    n_positions=512,  # Smaller context
    n_embd=512,  # Smaller embedding
    n_layer=8,  # Fewer layers
    n_head=8,
    use_cache=False,
)

logger.info("🔍 Exploring Multi-Model Per GPU Strategies")

# Strategy 1: Multiple Models on Same GPU (Memory Permitting)
if torch.cuda.is_available():
    # Check available memory
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
    logger.info(f"\n📊 GPU 0 Total Memory: {gpu_memory:.1f} GB")

    # Create first model
    model1 = GPT2LMHeadModel(small_config).cuda(0)
    model1.gradient_checkpointing_enable()
    mem_after_model1 = torch.cuda.memory_allocated(0) / 1024**3
    logger.info(f"Memory after Model 1: {mem_after_model1:.2f} GB")

    # Try to create second model on same GPU
    try:
        model2 = GPT2LMHeadModel(small_config).cuda(0)
        model2.gradient_checkpointing_enable()
        mem_after_model2 = torch.cuda.memory_allocated(0) / 1024**3
        logger.info(f"Memory after Model 2: {mem_after_model2:.2f} GB")
        logger.info("✅ Successfully loaded 2 models on GPU 0!")

        # Strategy 1: Sequential Training (Time-Sliced)
        logger.info("\n🔄 Strategy 1: Sequential Training")
        logger.info("- Train Model 1 for N steps")
        logger.info("- Train Model 2 for N steps")
        logger.info("- Alternate between models")
        logger.info("- Pro: Simple implementation")
        logger.info("- Con: No parallelism within GPU")

    except RuntimeError as e:
        logger.warning(f"❌ Cannot fit 2 models on GPU 0: {e}")

    # Strategy 2: Model Parallelism (Split Layers)
    logger.info("\n🔀 Strategy 2: Model Parallelism")
    logger.info("- Model A layers 0-11 on GPU 0")
    logger.info("- Model A layers 12-23 on GPU 1")
    logger.info("- Model B layers 0-11 on GPU 0")
    logger.info("- Model B layers 12-23 on GPU 1")
    logger.info("- Pro: Better memory distribution")
    logger.info("- Con: Complex synchronization")

    # Strategy 3: Gradient Accumulation Micro-Batching
    logger.info("\n📦 Strategy 3: Micro-Batching")
    logger.info("- Process Model A batch 1")
    logger.info("- Process Model B batch 1")
    logger.info("- Accumulate gradients")
    logger.info("- Update both models")
    logger.info("- Pro: Efficient GPU utilization")
    logger.info("- Con: Requires careful memory management")

# The Reality Check
logger.info("\n⚠️ IMPORTANT LIMITATIONS:")
logger.info("1. DataParallel requires ALL GPUs work on SAME model")
logger.info("2. Running multiple models per GPU requires manual orchestration")
logger.info("3. Memory fragmentation can prevent loading multiple models")
logger.info("4. GPU utilization drops with context switching")

# ByteDance PMA Best Practice
logger.info("\n✅ ByteDance PMA Best Practice:")
logger.info("- 1 model per GPU (dedicated)")
logger.info("- Models train independently")
logger.info("- No communication during training")
logger.info("- Merge only at checkpoints")
logger.info("- Maximum efficiency and stability")

# Your Hardware Optimal Setup
logger.info("\n🎯 For RTX 4070 Ti (12GB) + RTX 3090 (24GB):")
logger.info("Option 1: One 512M param model per GPU with gradient checkpointing")
logger.info("Option 2: Two 125M param models on 3090, one 250M on 4070 Ti")
logger.info("Option 3: Use 3090 for large model, 4070 Ti for validation/inference")
