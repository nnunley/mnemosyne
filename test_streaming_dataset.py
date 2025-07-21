#!/usr/bin/env python3
import os
import sys
sys.path.insert(0, '/home/ray')

print('🔍 Testing HuggingFace Dataset Streaming')
print('========================================')

# Test with a simpler dataset first
try:
    from datasets import load_dataset
    print('✅ datasets library imported')
    
    # Try with a smaller, simpler dataset
    print('\n📊 Testing with smaller dataset (imdb)...')
    dataset = load_dataset('imdb', split='train', streaming=True)
    print('✅ IMDB dataset loaded')
    
    sample = next(iter(dataset))
    print(f'📝 Sample keys: {list(sample.keys())}')
    print(f'📏 Text length: {len(sample["text"])} chars')
    
except Exception as e:
    print(f'❌ IMDB test failed: {e}')
    import traceback
    traceback.print_exc()

# Now test with fineweb-edu using different approach
try:
    print('\n📊 Testing fineweb-edu with explicit config...')
    from datasets import load_dataset, DownloadConfig
    
    # Create download config
    dl_config = DownloadConfig(cache_dir="/fast/hf_cache")
    
    # Try loading with explicit config name
    dataset = load_dataset(
        'HuggingFaceFW/fineweb-edu',
        name='default',  # Explicit config name
        split='train',
        streaming=True,
        download_config=dl_config
    )
    print('✅ Fineweb-edu dataset loaded!')
    
    sample = next(iter(dataset))
    print(f'📝 Sample keys: {list(sample.keys())}')
    
except Exception as e:
    print(f'❌ Fineweb-edu test failed: {e}')
    import traceback
    traceback.print_exc()

# Check available space
print('\n💾 Available space:')
os.system('df -h /fast | grep -v Filesystem')