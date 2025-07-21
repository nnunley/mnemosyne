#!/usr/bin/env python3
"""Simple training script for SmolLM3 cached datasets"""

import os
import sys
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    logger.info("🚀 SEDD-SmolLM3 Training Script")
    
    # Check environment
    logger.info(f"Python: {sys.version}")
    logger.info(f"Working directory: {os.getcwd()}")
    logger.info(f"CUDA available: {os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}")
    
    # Check datasets
    dataset_dir = Path("/fast/datasets/smollm3")
    if dataset_dir.exists():
        logger.info(f"✅ Dataset directory exists: {dataset_dir}")
        for item in dataset_dir.iterdir():
            if item.is_dir():
                logger.info(f"  - {item.name}")
    else:
        logger.error(f"❌ Dataset directory not found: {dataset_dir}")
        return 1
    
    # Import required libraries
    try:
        import torch
        from datasets import load_from_disk
        from transformers import AutoTokenizer, AutoModelForCausalLM
        logger.info("✅ All imports successful")
    except Exception as e:
        logger.error(f"❌ Import error: {e}")
        return 1
    
    # Load datasets
    try:
        logger.info("Loading cached datasets...")
        fineweb = load_from_disk(str(dataset_dir / "fineweb-edu"))
        cosmopedia = load_from_disk(str(dataset_dir / "cosmopedia-v2"))
        logger.info(f"✅ Loaded fineweb-edu: {len(fineweb)} samples")
        logger.info(f"✅ Loaded cosmopedia-v2: {len(cosmopedia)} samples")
        
        # Show sample
        logger.info(f"Sample text: {fineweb[0]['text'][:100]}...")
    except Exception as e:
        logger.error(f"❌ Dataset loading error: {e}")
        return 1
    
    # Initialize model and tokenizer
    try:
        logger.info("Initializing tokenizer and model...")
        tokenizer = AutoTokenizer.from_pretrained('gpt2')
        tokenizer.pad_token = tokenizer.eos_token
        
        # Use small model for testing
        model = AutoModelForCausalLM.from_pretrained(
            'gpt2',
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = model.to(device)
        logger.info(f"✅ Model loaded on {device}")
        logger.info(f"Model size: {sum(p.numel() for p in model.parameters())/1e6:.1f}M parameters")
    except Exception as e:
        logger.error(f"❌ Model initialization error: {e}")
        return 1
    
    # Quick training test
    logger.info("Running quick training test...")
    try:
        # Prepare a batch
        texts = [fineweb[i]['text'][:512] for i in range(4)]
        inputs = tokenizer(texts, truncation=True, padding=True, max_length=256, return_tensors='pt')
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Forward pass
        model.train()
        outputs = model(**inputs, labels=inputs['input_ids'])
        loss = outputs.loss
        
        logger.info(f"✅ Forward pass successful! Loss: {loss.item():.4f}")
        
        # Backward pass
        loss.backward()
        logger.info("✅ Backward pass successful!")
        
    except Exception as e:
        logger.error(f"❌ Training test error: {e}")
        return 1
    
    logger.info("✅ All tests passed! Ready for full training.")
    logger.info("To run full training, use the complete training script with proper configuration.")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())