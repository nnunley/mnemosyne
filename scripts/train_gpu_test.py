#!/usr/bin/env python3
"""GPU training test for SmolLM3 with cached datasets"""

import ray
import torch
import os
import sys
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger()

# Initialize Ray
ray.init()

@ray.remote(num_gpus=1)
def train_on_gpu():
    import torch
    from datasets import load_from_disk
    from transformers import AutoTokenizer, AutoModelForCausalLM
    
    logger.info('🚀 SmolLM3 GPU Training')
    logger.info(f'Running on GPU: {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        logger.info(f'GPU: {torch.cuda.get_device_name(0)}')
        logger.info(f'Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
    
    # Load datasets
    dataset_dir = Path('/fast/datasets/smollm3')
    fineweb = load_from_disk(str(dataset_dir / 'fineweb-edu'))
    cosmopedia = load_from_disk(str(dataset_dir / 'cosmopedia-v2'))
    logger.info(f'✅ Loaded {len(fineweb)} + {len(cosmopedia)} samples')
    
    # Initialize model
    tokenizer = AutoTokenizer.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = AutoModelForCausalLM.from_pretrained(
        'gpt2',
        torch_dtype=torch.float16 if device == 'cuda' else torch.float32
    ).to(device)
    logger.info(f'✅ Model on {device}')
    
    # Quick training test
    texts = [fineweb[i]['text'][:256] for i in range(4)]
    inputs = tokenizer(texts, return_tensors='pt', truncation=True, 
                      padding=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    model.train()
    outputs = model(**inputs, labels=inputs['input_ids'])
    loss = outputs.loss
    logger.info(f'✅ Loss: {loss.item():.4f}')
    
    loss.backward()
    logger.info('✅ Backward pass successful!')
    logger.info('✨ GPU training test completed!')
    
    return {
        'status': 'success',
        'device': device,
        'loss': loss.item(),
        'gpu_available': torch.cuda.is_available()
    }

if __name__ == '__main__':
    logger.info('Submitting task to GPU worker...')
    result = ray.get(train_on_gpu.remote())
    logger.info(f'Result: {result}')
    logger.info('✅ Job completed successfully!')
    ray.shutdown()