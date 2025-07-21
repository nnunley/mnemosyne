#!/usr/bin/env python3
import os

print('🔍 Testing alternative SmolLM3 dataset sources')
print('=============================================')

from datasets import load_dataset

# Test alternative web datasets from SmolLM3 config
datasets_to_test = [
    ('bigcode/the-stack-v2', 'train', True),  # Code dataset
    ('HuggingFaceTB/finemath', 'train', True),  # Math dataset
    ('mlfoundations/dclm-baseline-1.0', 'train', True),  # Web content
]

for dataset_name, split, streaming in datasets_to_test:
    print(f'\n📊 Testing {dataset_name}...')
    try:
        dataset = load_dataset(dataset_name, split=split, streaming=streaming)
        print(f'✅ Success! {dataset_name} loaded')
        
        # Get first sample
        sample = next(iter(dataset))
        print(f'   Keys: {list(sample.keys())}')
        
        # Print a preview of the text field
        text_key = 'text' if 'text' in sample else list(sample.keys())[0]
        text_content = str(sample[text_key])[:100]
        print(f'   Preview: {text_content}...')
        
    except Exception as e:
        print(f'❌ Failed: {type(e).__name__}: {e}')

# Test if we can use the Exercism dataset as fallback
print('\n📊 Testing Exercism dataset (local)...')
try:
    import sys
    sys.path.insert(0, '/home/ray')
    from src.data.exercism_dataset import ExercismDataset
    
    dataset = ExercismDataset(
        data_path='/home/ray/data/cache/exercism_training_data.json',
        split='train'
    )
    print(f'✅ Exercism dataset loaded with {len(dataset)} samples')
except Exception as e:
    print(f'❌ Failed: {type(e).__name__}: {e}')

print('\n✅ Testing complete!')