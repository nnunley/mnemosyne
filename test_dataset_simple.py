#!/usr/bin/env python3
import os
import sys
sys.path.insert(0, '/home/ray')

print('🔍 Testing SmolLM3 Dataset Access')
print('=================================')

# Test imports
try:
    from datasets import load_dataset
    print('✅ datasets library imported')
except Exception as e:
    print(f'❌ Failed to import datasets: {e}')
    exit(1)

# Test dataset access
try:
    print('\n📊 Testing fineweb-edu dataset...')
    dataset = load_dataset('HuggingFaceFW/fineweb-edu', split='train', streaming=True)
    print('✅ Dataset loaded successfully')
    
    first_sample = next(iter(dataset))
    print(f'📝 First sample has keys: {list(first_sample.keys())}')
    print('✅ SmolLM3 datasets are accessible!')
except Exception as e:
    print(f'❌ Dataset test failed: {e}')

# Check disk space
print('\n💾 Disk space:')
os.system('df -h /fast')