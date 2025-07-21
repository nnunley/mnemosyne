#!/usr/bin/env python3
"""Ray GPU training test for SmolLM3"""

import ray
import torch
import logging
import os
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger()

# Initialize Ray connection
ray.init()

logger.info('Ray initialized successfully')
logger.info(f'Available resources: {ray.available_resources()}')

@ray.remote(num_gpus=1)
def train_on_gpu():
    import torch
    from datasets import load_from_disk
    from transformers import AutoTokenizer, AutoModelForCausalLM
    
    # Check GPU availability
    device_info = {
        'cuda_available': torch.cuda.is_available(),
        'device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'device_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU',
        'hostname': os.uname().nodename
    }
    
    logger.info(f'🚀 GPU Worker Info: {device_info}')
    
    if not torch.cuda.is_available():
        return {'error': 'No GPU available on worker', 'device_info': device_info}
    
    # Load datasets
    dataset_dir = Path('/fast/datasets/smollm3')
    fineweb = load_from_disk(str(dataset_dir / 'fineweb-edu'))
    cosmopedia = load_from_disk(str(dataset_dir / 'cosmopedia-v2'))
    logger.info(f'✅ Loaded {len(fineweb)} + {len(cosmopedia)} samples')
    
    # Initialize model
    tokenizer = AutoTokenizer.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    
    device = 'cuda'
    model = AutoModelForCausalLM.from_pretrained(
        'gpt2',
        torch_dtype=torch.float16
    ).to(device)
    
    logger.info(f'✅ Model loaded on GPU: {torch.cuda.get_device_name(0)}')
    logger.info(f'GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
    
    # Training test
    model.train()
    total_loss = 0.0
    num_steps = 10
    
    for step in range(num_steps):
        # Get batch
        batch_idx = step * 4
        texts = [fineweb[(batch_idx + i) % len(fineweb)]['text'][:512] for i in range(4)]
        
        inputs = tokenizer(texts, return_tensors='pt', truncation=True, 
                          padding=True, max_length=256)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Forward pass
        outputs = model(**inputs, labels=inputs['input_ids'])
        loss = outputs.loss
        
        # Backward pass
        loss.backward()
        
        total_loss += loss.item()
        
        if step % 5 == 0:
            logger.info(f'Step {step}: Loss = {loss.item():.4f}')
    
    avg_loss = total_loss / num_steps
    logger.info(f'✅ Training test completed! Average loss: {avg_loss:.4f}')
    
    return {
        'status': 'success',
        'device': device,
        'gpu_name': torch.cuda.get_device_name(0),
        'avg_loss': avg_loss,
        'num_steps': num_steps
    }

if __name__ == '__main__':
    # Submit task to GPU worker
    logger.info('Submitting training task to GPU worker...')
    try:
        future = train_on_gpu.remote()
        result = ray.get(future)
        logger.info(f'✅ Result: {result}')
    except Exception as e:
        logger.error(f'❌ Error: {e}')
        import traceback
        traceback.print_exc()
    
    ray.shutdown()