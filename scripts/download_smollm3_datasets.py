#!/usr/bin/env python3
"""
Download and cache SmolLM3 datasets for reliable training.
This script downloads the datasets used in SmolLM3 training to local storage.
"""

import os
import sys
from pathlib import Path
from typing import List, Dict
import logging

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# HuggingFace token from environment or parameter
HF_TOKEN = os.environ.get('HF_TOKEN', '<HF_TOKEN>')

# Base directory for datasets
DATASET_BASE_DIR = Path("/fast/datasets/smollm3")

# SmolLM3 Stage 1 datasets (from your config)
STAGE1_DATASETS = [
    {
        "name": "fineweb-edu",
        "path": "HuggingFaceFW/fineweb-edu",
        "weight": 0.40,
        "type": "web",
        "sample_size": 10000  # Number of samples to download for testing
    },
    {
        "name": "the-stack-v2",
        "path": "bigcode/the-stack-v2",
        "weight": 0.08,
        "type": "code",
        "sample_size": 5000,
        "config": "default"  # Some datasets need explicit config
    },
    {
        "name": "finemath",
        "path": "HuggingFaceTB/finemath",
        "weight": 0.02,
        "type": "math",
        "sample_size": 2000
    }
]

def download_dataset(dataset_info: Dict, cache_dir: Path):
    """Download a single dataset with proper error handling."""
    from datasets import load_dataset, DownloadConfig
    
    name = dataset_info["name"]
    path = dataset_info["path"]
    sample_size = dataset_info.get("sample_size", 10000)
    
    logger.info(f"📥 Downloading {name} from {path}...")
    logger.info(f"   Type: {dataset_info['type']}")
    logger.info(f"   Weight: {dataset_info['weight']*100:.1f}%")
    logger.info(f"   Samples: {sample_size}")
    
    try:
        # Create dataset-specific cache directory
        dataset_cache = cache_dir / name
        dataset_cache.mkdir(parents=True, exist_ok=True)
        
        # Download configuration
        download_config = DownloadConfig(
            cache_dir=str(dataset_cache),
            force_download=False,  # Use cache if available
            resume_download=True,
            use_auth_token=HF_TOKEN
        )
        
        # Load dataset
        if "config" in dataset_info:
            dataset = load_dataset(
                path,
                dataset_info["config"],
                split=f"train[:{sample_size}]",
                download_config=download_config,
                token=HF_TOKEN
            )
        else:
            dataset = load_dataset(
                path,
                split=f"train[:{sample_size}]",
                download_config=download_config,
                token=HF_TOKEN
            )
        
        # Save to disk for fast loading
        save_path = dataset_cache / "processed"
        logger.info(f"💾 Saving to {save_path}...")
        dataset.save_to_disk(str(save_path))
        
        # Log success
        logger.info(f"✅ {name} downloaded successfully!")
        logger.info(f"   Samples: {len(dataset)}")
        logger.info(f"   Features: {list(dataset.features.keys())}")
        
        # Show sample
        if len(dataset) > 0:
            sample = dataset[0]
            text_key = 'text' if 'text' in sample else list(sample.keys())[0]
            preview = str(sample[text_key])[:200]
            logger.info(f"   Preview: {preview}...")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Failed to download {name}: {e}")
        return False

def main():
    """Download all SmolLM3 datasets."""
    logger.info("🚀 SmolLM3 Dataset Downloader")
    logger.info("=" * 50)
    
    # Check HF token
    if not HF_TOKEN:
        logger.error("❌ No HuggingFace token found!")
        logger.error("Set HF_TOKEN environment variable or update the script")
        return 1
    
    logger.info(f"🔑 Using HuggingFace token: {HF_TOKEN[:10]}...")
    
    # Create base directory
    DATASET_BASE_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"📁 Base directory: {DATASET_BASE_DIR}")
    
    # Check available space
    import shutil
    total, used, free = shutil.disk_usage("/fast")
    logger.info(f"💾 Disk space: {free // (2**30)} GB free")
    
    # Download datasets
    logger.info("\n📥 Starting dataset downloads...")
    success_count = 0
    
    for dataset_info in STAGE1_DATASETS:
        logger.info(f"\n{'='*50}")
        if download_dataset(dataset_info, DATASET_BASE_DIR):
            success_count += 1
        else:
            logger.warning(f"⚠️  Skipping {dataset_info['name']} due to error")
    
    # Summary
    logger.info(f"\n{'='*50}")
    logger.info(f"📊 Download Summary:")
    logger.info(f"   Total datasets: {len(STAGE1_DATASETS)}")
    logger.info(f"   Successful: {success_count}")
    logger.info(f"   Failed: {len(STAGE1_DATASETS) - success_count}")
    
    if success_count > 0:
        logger.info(f"\n✅ Datasets ready at: {DATASET_BASE_DIR}")
        logger.info("🎯 You can now run training with cached datasets!")
    else:
        logger.error("\n❌ No datasets downloaded successfully")
        return 1
    
    return 0

if __name__ == "__main__":
    # Set up environment
    os.environ['HF_TOKEN'] = HF_TOKEN
    os.environ['HF_HOME'] = '/fast/huggingface'
    os.environ['HF_DATASETS_CACHE'] = '/fast/hf_cache'
    
    # Run download
    sys.exit(main())