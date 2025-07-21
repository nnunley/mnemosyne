#!/usr/bin/env python3
"""
Download and cache SmolLM3 datasets for production training.
This script downloads the datasets in the exact configuration used for SmolLM3 training.
"""

import os
import sys
from pathlib import Path
from typing import List, Dict
import logging
import json
from datetime import datetime

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# HuggingFace token from environment
HF_TOKEN = os.environ.get('HF_TOKEN', '')
if not HF_TOKEN:
    logger.error("❌ HF_TOKEN environment variable not set!")
    sys.exit(1)

# Base directory for datasets
DATASET_BASE_DIR = Path("/fast/datasets/smollm3")

# SmolLM3 Stage 1 datasets from stage1_smollm_schedule.yaml.j2
STAGE1_DATASETS = [
    # Web content (85% total)
    {
        "name": "fineweb-edu",
        "path": "HuggingFaceFW/fineweb-edu",
        "subset": "sample-10BT",  # Use sample for testing
        "weight": 0.40,
        "type": "web",
        "sample_size": 50000,  # Larger samples for production
        "description": "High-quality educational web content"
    },
    {
        "name": "cosmopedia-v2",
        "path": "HuggingFaceTB/cosmopedia-v2",
        "subset": None,
        "weight": 0.20,
        "type": "web",
        "sample_size": 25000,
        "description": "Synthetic textbook content"
    },
    {
        "name": "the-stack-v2-smol",
        "path": "bigcode/the-stack-v2-train-smol",
        "subset": None,
        "weight": 0.08,
        "type": "code",
        "sample_size": 20000,
        "description": "High-quality code samples"
    },
    {
        "name": "openmath",
        "path": "open-source-math/OpenMathInstruct-2",
        "subset": None,
        "weight": 0.02,
        "type": "math",
        "sample_size": 10000,
        "description": "Mathematical reasoning data"
    }
]

def setup_environment():
    """Set up HuggingFace authentication and environment."""
    logger.info("🔧 Setting up environment...")
    
    # Set environment variables
    os.environ['HF_TOKEN'] = HF_TOKEN
    os.environ['HF_HOME'] = '/fast/huggingface'
    os.environ['HF_DATASETS_CACHE'] = '/fast/hf_cache'
    os.environ['TRANSFORMERS_CACHE'] = '/fast/transformers_cache'
    
    # Login to HuggingFace
    try:
        from huggingface_hub import login, HfApi
        login(token=HF_TOKEN)
        api = HfApi()
        user = api.whoami()
        logger.info(f"✅ Logged in as: {user['name']}")
        return True
    except Exception as e:
        logger.error(f"❌ Failed to login to HuggingFace: {e}")
        return False

def download_dataset(dataset_info: Dict, cache_dir: Path):
    """Download a single dataset with proper error handling."""
    from datasets import load_dataset, DownloadConfig
    
    name = dataset_info["name"]
    path = dataset_info["path"]
    subset = dataset_info.get("subset")
    sample_size = dataset_info.get("sample_size", 10000)
    
    logger.info(f"\n{'='*60}")
    logger.info(f"📥 Downloading {name}")
    logger.info(f"   Path: {path}")
    logger.info(f"   Subset: {subset or 'default'}")
    logger.info(f"   Type: {dataset_info['type']}")
    logger.info(f"   Weight: {dataset_info['weight']*100:.1f}%")
    logger.info(f"   Samples: {sample_size:,}")
    logger.info(f"   Description: {dataset_info.get('description', 'N/A')}")
    
    try:
        # Create dataset-specific cache directory
        dataset_cache = cache_dir / name
        dataset_cache.mkdir(parents=True, exist_ok=True)
        
        # Download configuration
        download_config = DownloadConfig(
            cache_dir=str(dataset_cache / "downloads"),
            force_download=False,
            resume_download=True,
            max_retries=3
        )
        
        # Load dataset with streaming first to test
        logger.info(f"📡 Testing dataset access...")
        if subset:
            test_dataset = load_dataset(
                path,
                subset,
                split="train",
                streaming=True,
                token=HF_TOKEN
            )
        else:
            test_dataset = load_dataset(
                path,
                split="train",
                streaming=True,
                token=HF_TOKEN
            )
        
        # Test that we can access the data
        test_sample = next(iter(test_dataset))
        logger.info(f"✅ Dataset accessible. Keys: {list(test_sample.keys())}")
        
        # Now download a sample for caching
        logger.info(f"💾 Downloading {sample_size:,} samples...")
        if subset:
            dataset = load_dataset(
                path,
                subset,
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
        save_path = dataset_cache / "data"
        logger.info(f"💾 Saving to {save_path}...")
        dataset.save_to_disk(str(save_path))
        
        # Save metadata
        metadata = {
            "name": name,
            "path": path,
            "subset": subset,
            "type": dataset_info["type"],
            "weight": dataset_info["weight"],
            "sample_size": len(dataset),
            "features": list(dataset.features.keys()),
            "download_date": datetime.now().isoformat(),
            "description": dataset_info.get("description", "")
        }
        
        metadata_path = dataset_cache / "metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        
        # Log success
        logger.info(f"✅ {name} downloaded successfully!")
        logger.info(f"   Samples saved: {len(dataset):,}")
        logger.info(f"   Disk usage: {get_dir_size(dataset_cache)}")
        
        # Show sample
        if len(dataset) > 0:
            sample = dataset[0]
            text_key = 'text' if 'text' in sample else list(sample.keys())[0]
            preview = str(sample[text_key])[:200]
            logger.info(f"   Preview: {preview}...")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Failed to download {name}: {e}")
        import traceback
        logger.debug(traceback.format_exc())
        return False

def get_dir_size(path: Path) -> str:
    """Get human-readable directory size."""
    total = sum(f.stat().st_size for f in path.rglob('*') if f.is_file())
    for unit in ['B', 'KB', 'MB', 'GB']:
        if total < 1024.0:
            return f"{total:.1f} {unit}"
        total /= 1024.0
    return f"{total:.1f} TB"

def create_dataset_index(base_dir: Path):
    """Create an index file for all downloaded datasets."""
    logger.info("\n📋 Creating dataset index...")
    
    index = {
        "created": datetime.now().isoformat(),
        "base_dir": str(base_dir),
        "datasets": []
    }
    
    for dataset_dir in base_dir.iterdir():
        if dataset_dir.is_dir() and (dataset_dir / "metadata.json").exists():
            with open(dataset_dir / "metadata.json") as f:
                metadata = json.load(f)
            
            metadata["path_on_disk"] = str(dataset_dir / "data")
            metadata["size"] = get_dir_size(dataset_dir)
            index["datasets"].append(metadata)
    
    index_path = base_dir / "dataset_index.json"
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)
    
    logger.info(f"✅ Index created: {index_path}")
    logger.info(f"   Total datasets: {len(index['datasets'])}")

def main():
    """Download all SmolLM3 datasets."""
    logger.info("🚀 SmolLM3 Production Dataset Downloader")
    logger.info("=" * 60)
    
    # Setup environment and authentication
    if not setup_environment():
        return 1
    
    # Create base directory
    DATASET_BASE_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"📁 Base directory: {DATASET_BASE_DIR}")
    
    # Check available space
    import shutil
    total, used, free = shutil.disk_usage("/fast")
    logger.info(f"💾 Disk space: {free // (2**30)} GB free")
    
    if free < 50 * (2**30):  # Less than 50GB free
        logger.warning("⚠️  Low disk space! Recommend at least 50GB free")
    
    # Download datasets
    logger.info(f"\n📥 Starting dataset downloads...")
    logger.info(f"   Datasets to download: {len(STAGE1_DATASETS)}")
    
    success_count = 0
    failed_datasets = []
    
    for dataset_info in STAGE1_DATASETS:
        if download_dataset(dataset_info, DATASET_BASE_DIR):
            success_count += 1
        else:
            failed_datasets.append(dataset_info['name'])
            logger.warning(f"⚠️  Will retry {dataset_info['name']} later")
    
    # Retry failed datasets once
    if failed_datasets:
        logger.info(f"\n🔄 Retrying {len(failed_datasets)} failed datasets...")
        retry_list = [d for d in STAGE1_DATASETS if d['name'] in failed_datasets]
        for dataset_info in retry_list:
            if download_dataset(dataset_info, DATASET_BASE_DIR):
                success_count += 1
                failed_datasets.remove(dataset_info['name'])
    
    # Create dataset index
    create_dataset_index(DATASET_BASE_DIR)
    
    # Summary
    logger.info(f"\n{'='*60}")
    logger.info(f"📊 Download Summary:")
    logger.info(f"   Total datasets: {len(STAGE1_DATASETS)}")
    logger.info(f"   Successful: {success_count}")
    logger.info(f"   Failed: {len(failed_datasets)}")
    if failed_datasets:
        logger.info(f"   Failed datasets: {', '.join(failed_datasets)}")
    
    logger.info(f"\n💾 Total disk usage: {get_dir_size(DATASET_BASE_DIR)}")
    
    if success_count > 0:
        logger.info(f"\n✅ Datasets ready at: {DATASET_BASE_DIR}")
        logger.info("🎯 You can now run training with cached datasets!")
        logger.info("📝 Dataset index: /fast/datasets/smollm3/dataset_index.json")
    else:
        logger.error("\n❌ No datasets downloaded successfully")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())