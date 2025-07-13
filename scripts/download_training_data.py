#!/usr/bin/env python3
"""
Download and prepare training data for Mnemosyne.

Downloads popular datasets suitable for language modeling:
- WikiText-103
- OpenWebText (sample)
- BookCorpus (sample)
- Custom text files
"""

import argparse
import json
import os
import sys
import tarfile
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

# HuggingFace datasets (optional)
try:
    from datasets import load_dataset

    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
    print("⚠️ HuggingFace datasets not available. Install with: pip install datasets")


def download_file(url: str, destination: Path, chunk_size: int = 8192):
    """Download a file with progress bar."""
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get("content-length", 0))

    with open(destination, "wb") as f:
        with tqdm(total=total_size, unit="iB", unit_scale=True) as pbar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                pbar.update(len(chunk))
                f.write(chunk)


def download_wikitext103(data_dir: Path):
    """Download WikiText-103 dataset."""
    print("📥 Downloading WikiText-103...")

    url = "https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-103-v1.zip"
    zip_path = data_dir / "wikitext-103-v1.zip"

    # Download
    download_file(url, zip_path)

    # Extract
    print("📦 Extracting...")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(data_dir)

    # Clean up
    zip_path.unlink()

    # Move files to standard names
    wikitext_dir = data_dir / "wikitext-103"
    wikitext_dir.mkdir(exist_ok=True)

    for split in ["train", "valid", "test"]:
        src = data_dir / f"wikitext-103/wiki.{split}.tokens"
        dst = wikitext_dir / f"{split}.txt"
        if src.exists():
            src.rename(dst)

    print("✅ WikiText-103 ready!")
    return wikitext_dir


def download_tiny_shakespeare(data_dir: Path):
    """Download Tiny Shakespeare dataset (small, good for testing)."""
    print("📥 Downloading Tiny Shakespeare...")

    url = (
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    )
    output_dir = data_dir / "tiny_shakespeare"
    output_dir.mkdir(exist_ok=True)

    # Download
    response = requests.get(url)
    text = response.text

    # Split into train/val
    split_point = int(len(text) * 0.9)
    train_text = text[:split_point]
    val_text = text[split_point:]

    # Save
    with open(output_dir / "train.txt", "w") as f:
        f.write(train_text)

    with open(output_dir / "valid.txt", "w") as f:
        f.write(val_text)

    print("✅ Tiny Shakespeare ready!")
    return output_dir


def download_c4_sample(data_dir: Path, num_examples: int = 10000):
    """Download a sample of C4 dataset using HuggingFace."""
    if not HF_AVAILABLE:
        print("❌ HuggingFace datasets required for C4. Skipping...")
        return None

    print(f"📥 Downloading C4 sample ({num_examples} examples)...")

    output_dir = data_dir / "c4_sample"
    output_dir.mkdir(exist_ok=True)

    # Load dataset
    dataset = load_dataset("c4", "en", split=f"train[:{num_examples}]", streaming=False)

    # Save as text files
    train_size = int(num_examples * 0.9)

    with open(output_dir / "train.txt", "w") as f:
        for i, example in enumerate(dataset):
            if i >= train_size:
                break
            f.write(example["text"].strip() + "\n\n")

    with open(output_dir / "valid.txt", "w") as f:
        for i, example in enumerate(dataset):
            if i < train_size:
                continue
            f.write(example["text"].strip() + "\n\n")

    print("✅ C4 sample ready!")
    return output_dir


def create_synthetic_data(data_dir: Path, num_docs: int = 1000):
    """Create synthetic data for testing."""
    print(f"🔨 Creating synthetic dataset ({num_docs} documents)...")

    output_dir = data_dir / "synthetic"
    output_dir.mkdir(exist_ok=True)

    # Templates for generating text
    templates = [
        "The {adjective} {noun} {verb} {adverb} in the {location}.",
        "Research in {field} has shown that {finding} leads to {conclusion}.",
        "In {year}, scientists discovered that {discovery} could {impact}.",
        "{person} argued that {concept} is essential for understanding {topic}.",
        "The relationship between {factor1} and {factor2} reveals {insight}.",
    ]

    adjectives = ["quick", "elegant", "complex", "innovative", "fundamental"]
    nouns = ["algorithm", "model", "system", "approach", "framework"]
    verbs = ["operates", "functions", "processes", "transforms", "analyzes"]
    adverbs = ["efficiently", "accurately", "robustly", "dynamically", "systematically"]
    locations = ["laboratory", "dataset", "neural network", "embedding space", "latent dimension"]
    fields = [
        "machine learning",
        "natural language processing",
        "computer vision",
        "reinforcement learning",
    ]
    years = ["2020", "2021", "2022", "2023", "2024"]

    import random

    train_docs = []
    val_docs = []

    for i in range(num_docs):
        # Generate a paragraph with multiple sentences
        paragraph = []
        for _ in range(random.randint(3, 8)):
            template = random.choice(templates)

            # Simple template filling
            text = template
            text = text.replace("{adjective}", random.choice(adjectives))
            text = text.replace("{noun}", random.choice(nouns))
            text = text.replace("{verb}", random.choice(verbs))
            text = text.replace("{adverb}", random.choice(adverbs))
            text = text.replace("{location}", random.choice(locations))
            text = text.replace("{field}", random.choice(fields))
            text = text.replace("{year}", random.choice(years))

            # Fill remaining placeholders with random words
            for placeholder in [
                "{finding}",
                "{conclusion}",
                "{discovery}",
                "{impact}",
                "{person}",
                "{concept}",
                "{topic}",
                "{factor1}",
                "{factor2}",
                "{insight}",
            ]:
                if placeholder in text:
                    text = text.replace(placeholder, random.choice(nouns))

            paragraph.append(text)

        doc = " ".join(paragraph)

        if i < int(num_docs * 0.9):
            train_docs.append(doc)
        else:
            val_docs.append(doc)

    # Save
    with open(output_dir / "train.txt", "w") as f:
        for doc in train_docs:
            f.write(doc + "\n\n")

    with open(output_dir / "valid.txt", "w") as f:
        for doc in val_docs:
            f.write(doc + "\n\n")

    print("✅ Synthetic data ready!")
    return output_dir


def main():
    parser = argparse.ArgumentParser(description="Download training data for Mnemosyne")
    parser.add_argument(
        "--dataset",
        default="all",
        choices=["all", "wikitext", "shakespeare", "c4", "synthetic"],
        help="Which dataset to download",
    )
    parser.add_argument("--data-dir", default="data", type=str, help="Directory to save datasets")
    parser.add_argument(
        "--synthetic-docs", default=1000, type=int, help="Number of synthetic documents to generate"
    )
    parser.add_argument(
        "--c4-samples", default=10000, type=int, help="Number of C4 examples to download"
    )

    args = parser.parse_args()

    # Create data directory
    data_dir = Path(args.data_dir)
    data_dir.mkdir(exist_ok=True)

    print("🚀 Mnemosyne Data Download")
    print("=" * 50)

    downloaded = []

    # Download requested datasets
    if args.dataset in ["all", "shakespeare"]:
        path = download_tiny_shakespeare(data_dir)
        if path:
            downloaded.append(("Tiny Shakespeare", path))

    if args.dataset in ["all", "wikitext"]:
        try:
            path = download_wikitext103(data_dir)
            downloaded.append(("WikiText-103", path))
        except Exception as e:
            print(f"⚠️ Failed to download WikiText-103: {e}")

    if args.dataset in ["all", "c4"]:
        path = download_c4_sample(data_dir, args.c4_samples)
        if path:
            downloaded.append(("C4 Sample", path))

    if args.dataset in ["all", "synthetic"]:
        path = create_synthetic_data(data_dir, args.synthetic_docs)
        downloaded.append(("Synthetic", path))

    # Summary
    print("\n📊 Download Summary")
    print("=" * 50)

    if downloaded:
        print("Successfully downloaded:")
        for name, path in downloaded:
            train_file = path / "train.txt"
            if train_file.exists():
                size_mb = train_file.stat().st_size / 1024 / 1024
                print(f"  ✅ {name}: {path} ({size_mb:.1f} MB)")
            else:
                print(f"  ✅ {name}: {path}")
    else:
        print("❌ No datasets downloaded")

    # Usage instructions
    if downloaded:
        print("\n📝 Usage Example:")
        print("```python")
        print("from src.data.dataset import create_dataloaders")
        print()
        print("# Load dataset")
        _, first_path = downloaded[0]
        print(f"train_loader = create_dataloaders(")
        print(f'    train_path="{first_path / "train.txt"}",')
        print(f'    val_path="{first_path / "valid.txt"}",')
        print(f"    batch_size=32,")
        print(f"    max_length=512")
        print(f")")
        print("```")


if __name__ == "__main__":
    main()
