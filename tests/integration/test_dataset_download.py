#!/usr/bin/env python3
"""
Simple script to test dataset download with progress monitoring.
This helps us understand the download time and size.
"""

import time
from datasets import load_dataset

def test_dataset_download():
    """Test downloading CodeSearchNet dataset with progress."""
    print("Starting CodeSearchNet dataset download...")
    print("This is a one-time cost - the dataset will be cached locally.")
    
    start_time = time.time()
    
    try:
        # Load a small subset first to test
        print("\n📁 Loading Python subset of CodeSearchNet...")
        dataset = load_dataset(
            "code-search-net/code_search_net", 
            "python", 
            split="train[:100]",  # Just first 100 samples
            trust_remote_code=True
        )
        
        print(f"✅ Successfully loaded {len(dataset)} samples")
        print(f"⏱️  Download time: {time.time() - start_time:.2f} seconds")
        
        # Show a sample
        print("\n📝 Sample data:")
        sample = dataset[0]
        print(f"Function name: {sample['func_name']}")
        print(f"Language: {sample['language']}")
        print(f"Code snippet (first 200 chars):")
        print(sample['whole_func_string'][:200] + "...")
        
        return True
        
    except Exception as e:
        print(f"❌ Error downloading dataset: {e}")
        return False

if __name__ == "__main__":
    success = test_dataset_download()
    if success:
        print("\n✅ Dataset download test completed successfully!")
        print("You can now run the full tests.")
    else:
        print("\n❌ Dataset download test failed.")
        print("Check your internet connection and try again.")