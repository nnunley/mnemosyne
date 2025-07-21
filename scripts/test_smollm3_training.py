#!/usr/bin/env python3
"""Test script for SmolLM3 training with cached datasets"""

import os
import sys
import logging
import pathlib
import traceback

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger()

def main():
    logger.info('🚀 SEDD-SmolLM3 Training Test')
    logger.info(f'Python: {sys.version}')
    logger.info(f'Working dir: {os.getcwd()}')
    logger.info(f'CUDA: {os.environ.get("CUDA_VISIBLE_DEVICES", "not set")}')
    
    # Check dataset directory
    dataset_dir = pathlib.Path('/fast/datasets/smollm3')
    if dataset_dir.exists():
        logger.info(f'✅ Found dataset directory: {dataset_dir}')
        for item in dataset_dir.iterdir():
            if item.is_dir():
                logger.info(f'  - {item.name}')
    else:
        logger.error('❌ Dataset directory not found!')
        return 1
    
    # Test imports
    try:
        import torch
        from datasets import load_from_disk
        from transformers import AutoTokenizer, AutoModelForCausalLM
        logger.info('✅ All imports successful')
        logger.info(f'PyTorch version: {torch.__version__}')
        logger.info(f'CUDA available: {torch.cuda.is_available()}')
        if torch.cuda.is_available():
            logger.info(f'GPU: {torch.cuda.get_device_name(0)}')
            logger.info(f'GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
    except Exception as e:
        logger.error(f'❌ Import error: {e}')
        traceback.print_exc()
        return 1
    
    # Load cached datasets
    try:
        logger.info('Loading cached datasets...')
        fineweb = load_from_disk(str(dataset_dir / 'fineweb-edu'))
        logger.info(f'✅ Loaded fineweb-edu: {len(fineweb)} samples')
        
        cosmopedia = load_from_disk(str(dataset_dir / 'cosmopedia-v2'))
        logger.info(f'✅ Loaded cosmopedia-v2: {len(cosmopedia)} samples')
        
        # Show sample
        logger.info(f'Sample: {fineweb[0]["text"][:100]}...')
        
    except Exception as e:
        logger.error(f'❌ Dataset loading error: {e}')
        traceback.print_exc()
        return 1
    
    # Quick model test
    try:
        logger.info('Loading GPT-2 for testing...')
        tokenizer = AutoTokenizer.from_pretrained('gpt2')
        tokenizer.pad_token = tokenizer.eos_token
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = AutoModelForCausalLM.from_pretrained(
            'gpt2',
            torch_dtype=torch.float16 if device == 'cuda' else torch.float32
        )
        model = model.to(device)
        logger.info(f'✅ Model loaded on {device}')
        logger.info(f'Model size: {sum(p.numel() for p in model.parameters())/1e6:.1f}M params')
        
        # Test forward pass
        text = fineweb[0]['text'][:256]
        inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=128)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        model.train()
        outputs = model(**inputs, labels=inputs['input_ids'])
        loss = outputs.loss
        logger.info(f'✅ Forward pass successful! Loss: {loss.item():.4f}')
        
        # Test backward
        loss.backward()
        logger.info('✅ Backward pass successful!')
        
        logger.info('✅ All tests passed! Ready for full training.')
        logger.info('Next step: Run full training with proper configuration')
        
    except Exception as e:
        logger.error(f'❌ Model test error: {e}')
        traceback.print_exc()
        return 1
    
    logger.info('✨ Test completed successfully!')
    return 0

if __name__ == '__main__':
    sys.exit(main())