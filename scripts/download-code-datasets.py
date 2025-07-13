#!/usr/bin/env python3
"""
Download code datasets for Mnemosyne training.

This script downloads various programming language datasets that work
with our tree-sitter based code masking.
"""

import json
import os
from pathlib import Path

import boto3
from datasets import load_dataset
from tqdm import tqdm


def get_s3_client():
    """Get S3 client for SeaweedFS."""
    return boto3.client(
        "s3",
        endpoint_url=os.environ.get(
            "S3_ENDPOINT_URL", "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333"
        ),
        aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID", "admin"),
        aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY", "admin_secret"),
    )


def download_codeparrot_clean():
    """Download CodeParrot Clean dataset - deduplicated Python code."""
    print("\n🦜 Downloading CodeParrot Clean (Python)...")

    s3 = get_s3_client()

    try:
        # Load a sample of the dataset
        dataset = load_dataset(
            "codeparrot/codeparrot-clean",
            split="train[:50000]",  # First 50k examples
            streaming=False,
        )

        # Combine code samples
        codes = []
        for example in tqdm(dataset, desc="Processing Python files"):
            if len(example["content"]) > 100:  # Skip tiny files
                codes.append(example["content"])

        # Upload to S3
        content = "\n\n# ===== NEW FILE =====\n\n".join(codes)
        s3.put_object(
            Bucket="mnemosyne-data",
            Key="code/python_codeparrot_clean.py",
            Body=content.encode("utf-8"),
        )

        size_mb = len(content.encode("utf-8")) / 1024 / 1024
        print(f"✅ CodeParrot Clean uploaded ({size_mb:.1f} MB)")
        return True

    except Exception as e:
        print(f"❌ CodeParrot Clean failed: {e}")
        return False


def download_github_code_languages():
    """Download multi-language code from GitHub Code dataset."""
    print("\n🐙 Downloading GitHub Code (multiple languages)...")

    s3 = get_s3_client()

    # Languages we support with tree-sitter
    languages = ["Python", "JavaScript", "TypeScript", "Java", "Go", "Rust", "C++"]

    for lang in languages:
        try:
            print(f"\n  📄 Downloading {lang}...")

            # Try the newer dataset format
            dataset = load_dataset("codeparrot/github-code-clean", streaming=True, split="train")

            # Filter for the specific language and collect samples
            codes = []
            count = 0

            for example in dataset:
                if count >= 5000:  # 5k examples per language
                    break

                # Check if this is the language we want
                if example.get("language", "").lower() == lang.lower():
                    if len(example.get("code", "")) > 100:
                        codes.append(example["code"])
                        count += 1

                        if count % 100 == 0:
                            print(f"    Collected {count} {lang} files...")

            if codes:
                # Upload to S3
                content = f"\n\n// ===== NEW {lang.upper()} FILE =====\n\n".join(codes)

                # Use appropriate file extension
                extensions = {
                    "Python": "py",
                    "JavaScript": "js",
                    "TypeScript": "ts",
                    "Java": "java",
                    "Go": "go",
                    "Rust": "rs",
                    "C++": "cpp",
                }

                s3.put_object(
                    Bucket="mnemosyne-data",
                    Key=f'code/{lang.lower()}_samples.{extensions.get(lang, "txt")}',
                    Body=content.encode("utf-8"),
                )

                size_mb = len(content.encode("utf-8")) / 1024 / 1024
                print(f"  ✅ {lang} uploaded ({size_mb:.1f} MB, {len(codes)} files)")
            else:
                print(f"  ⚠️ No {lang} files found")

        except Exception as e:
            print(f"  ❌ {lang} failed: {e}")


def download_leetcode_solutions():
    """Download LeetCode solutions dataset for algorithmic code."""
    print("\n🏆 Downloading LeetCode Solutions...")

    s3 = get_s3_client()

    try:
        # This dataset has solutions in multiple languages
        dataset = load_dataset("greengerong/leetcode", split="train[:10000]")  # First 10k problems

        # Group by language
        by_language = {}

        for example in tqdm(dataset, desc="Processing LeetCode solutions"):
            # Extract code solutions (may have multiple languages per problem)
            problem_title = example.get("title", "Unknown")

            # Look for Python solutions
            if "python" in example:
                if "Python" not in by_language:
                    by_language["Python"] = []
                by_language["Python"].append(f"# Problem: {problem_title}\n{example['python']}")

            # Look for Java solutions
            if "java" in example:
                if "Java" not in by_language:
                    by_language["Java"] = []
                by_language["Java"].append(f"// Problem: {problem_title}\n{example['java']}")

            # Look for C++ solutions
            if "cpp" in example:
                if "C++" not in by_language:
                    by_language["C++"] = []
                by_language["C++"].append(f"// Problem: {problem_title}\n{example['cpp']}")

        # Upload each language
        for lang, solutions in by_language.items():
            if solutions:
                content = "\n\n// ===== NEW SOLUTION =====\n\n".join(solutions)

                extensions = {"Python": "py", "Java": "java", "C++": "cpp"}
                s3.put_object(
                    Bucket="mnemosyne-data",
                    Key=f'code/leetcode_{lang.lower()}.{extensions.get(lang, "txt")}',
                    Body=content.encode("utf-8"),
                )

                size_mb = len(content.encode("utf-8")) / 1024 / 1024
                print(f"✅ LeetCode {lang} uploaded ({size_mb:.1f} MB, {len(solutions)} solutions)")

    except Exception as e:
        print(f"❌ LeetCode dataset failed: {e}")


def download_jupyter_notebooks():
    """Download Jupyter notebook code cells."""
    print("\n📓 Downloading Jupyter Notebooks...")

    s3 = get_s3_client()

    try:
        # Try to load Jupyter notebook dataset
        dataset = load_dataset(
            "codeparrot/github-jupyter", split="train[:5000]", streaming=False  # First 5k notebooks
        )

        # Extract code cells
        all_code_cells = []

        for example in tqdm(dataset, desc="Processing notebooks"):
            if "cells" in example:
                # Extract code cells from notebook
                for cell in example["cells"]:
                    if cell.get("cell_type") == "code":
                        source = cell.get("source", "")
                        if isinstance(source, list):
                            source = "".join(source)
                        if len(source) > 50:  # Skip tiny cells
                            all_code_cells.append(source)

        if all_code_cells:
            # Upload as Python file (most notebooks are Python)
            content = "\n\n# ===== NEW CELL =====\n\n".join(all_code_cells)
            s3.put_object(
                Bucket="mnemosyne-data", Key="code/jupyter_cells.py", Body=content.encode("utf-8")
            )

            size_mb = len(content.encode("utf-8")) / 1024 / 1024
            print(f"✅ Jupyter notebooks uploaded ({size_mb:.1f} MB, {len(all_code_cells)} cells)")

    except Exception as e:
        print(f"❌ Jupyter dataset failed: {e}")


def download_simple_code_datasets():
    """Try simpler code datasets that should work."""
    print("\n💻 Trying alternative code datasets...")

    s3 = get_s3_client()

    # List of alternative datasets to try
    datasets_to_try = [
        ("lvwerra/github-code-python", "Python", "py", "content"),
        ("codeparrot/apps", "Python", "py", "solution"),
        ("bigcode/the-stack-smol", "Python", "py", "content"),
    ]

    for dataset_name, language, ext, content_field in datasets_to_try:
        try:
            print(f"\n  Trying {dataset_name}...")

            dataset = load_dataset(
                dataset_name, split="train[:10000]", streaming=False  # First 10k examples
            )

            codes = []
            for example in dataset:
                content = example.get(content_field, "")
                if len(content) > 100:
                    codes.append(content)

                if len(codes) >= 5000:  # Stop at 5k examples
                    break

            if codes:
                content = "\n\n# ===== NEW FILE =====\n\n".join(codes)
                filename = f'code/{dataset_name.split("/")[-1]}_{language.lower()}.{ext}'

                s3.put_object(Bucket="mnemosyne-data", Key=filename, Body=content.encode("utf-8"))

                size_mb = len(content.encode("utf-8")) / 1024 / 1024
                print(f"  ✅ Success! Uploaded {size_mb:.1f} MB ({len(codes)} files)")

        except Exception as e:
            print(f"  ⚠️ {dataset_name} failed: {e}")


def list_uploaded_code():
    """List all uploaded code datasets."""
    print("\n📋 Listing uploaded code datasets...")

    s3 = get_s3_client()

    try:
        response = s3.list_objects_v2(Bucket="mnemosyne-data", Prefix="code/")

        if "Contents" in response:
            total_size = 0
            print("\n📦 Available code datasets:")

            for obj in response["Contents"]:
                size_mb = obj["Size"] / 1024 / 1024
                total_size += size_mb
                print(f"  - {obj['Key']} ({size_mb:.1f} MB)")

            print(f"\n  Total: {total_size:.1f} MB of code data")
        else:
            print("  No code datasets found yet")

    except Exception as e:
        print(f"❌ Failed to list datasets: {e}")


def main():
    """Run all code dataset downloads."""
    print("🚀 Mnemosyne Code Dataset Downloader")
    print("=" * 50)

    # Create bucket if needed
    s3 = get_s3_client()
    try:
        s3.create_bucket(Bucket="mnemosyne-data")
    except Exception:
        pass

    # Try various download methods
    success_count = 0

    # Try each dataset
    if download_codeparrot_clean():
        success_count += 1

    download_simple_code_datasets()  # Try multiple simple datasets
    download_github_code_languages()  # Try multi-language
    download_leetcode_solutions()  # Algorithm problems
    download_jupyter_notebooks()  # Notebook code

    # List what we got
    list_uploaded_code()

    print("\n✅ Code dataset download completed!")

    if success_count == 0:
        print("\n⚠️ Warning: Some datasets may have failed to download.")
        print("This could be due to dataset access restrictions or format changes.")
        print("The training can still proceed with any successfully downloaded data.")


if __name__ == "__main__":
    main()
