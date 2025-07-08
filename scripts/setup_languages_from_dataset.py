#!/usr/bin/env python3
"""
Dynamic language detection and tree-sitter grammar installation from Hugging Face datasets.

This script analyzes a Hugging Face dataset to identify programming languages and
automatically installs the corresponding tree-sitter grammars.

Usage:
    python scripts/setup_languages_from_dataset.py --dataset code-search-net/code_search_net
    python scripts/setup_languages_from_dataset.py --dataset bigcode/the-stack --subset python
    python scripts/setup_languages_from_dataset.py --config-file dataset_config.yaml
"""

import argparse
import json
import logging
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set

import yaml
from datasets import load_dataset

# Map of programming languages to their tree-sitter package names
TREE_SITTER_PACKAGES = {
    # Core supported languages
    "python": "tree-sitter-python",
    "javascript": "tree-sitter-javascript",
    "java": "tree-sitter-java",
    # Extended language support
    "typescript": "tree-sitter-typescript",
    "c": "tree-sitter-c",
    "cpp": "tree-sitter-cpp",
    "c++": "tree-sitter-cpp",
    "csharp": "tree-sitter-c-sharp",
    "c#": "tree-sitter-c-sharp",
    "go": "tree-sitter-go",
    "rust": "tree-sitter-rust",
    "ruby": "tree-sitter-ruby",
    "php": "tree-sitter-php",
    "swift": "tree-sitter-swift",
    "kotlin": "tree-sitter-kotlin",
    "scala": "tree-sitter-scala",
    "shell": "tree-sitter-bash",
    "bash": "tree-sitter-bash",
    "sh": "tree-sitter-bash",
    "sql": "tree-sitter-sql",
    "html": "tree-sitter-html",
    "css": "tree-sitter-css",
    "json": "tree-sitter-json",
    "yaml": "tree-sitter-yaml",
    "toml": "tree-sitter-toml",
    "markdown": "tree-sitter-markdown",
    "dockerfile": "tree-sitter-dockerfile",
    "r": "tree-sitter-r",
    "julia": "tree-sitter-julia",
    "lua": "tree-sitter-lua",
    "perl": "tree-sitter-perl",
    "haskell": "tree-sitter-haskell",
    "ocaml": "tree-sitter-ocaml",
    "erlang": "tree-sitter-erlang",
    "elixir": "tree-sitter-elixir",
    "clojure": "tree-sitter-clojure",
    "scheme": "tree-sitter-scheme",
    "vim": "tree-sitter-vim",
    "latex": "tree-sitter-latex",
    "verilog": "tree-sitter-verilog",
    "vhdl": "tree-sitter-vhdl",
}

# Languages that are aliases or variations
LANGUAGE_ALIASES = {
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "rb": "ruby",
    "cs": "csharp",
    "fs": "fsharp",
    "ps1": "powershell",
    "sh": "bash",
    "zsh": "bash",
    "fish": "bash",
    "c++": "cpp",
    "cxx": "cpp",
    "cc": "cpp",
    "h": "c",
    "hpp": "cpp",
    "hxx": "cpp",
}


def setup_logging(verbose: bool = False):
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level, format="%(asctime)s - %(levelname)s - %(message)s", datefmt="%H:%M:%S"
    )


def normalize_language(lang: str) -> str:
    """Normalize language name to canonical form."""
    lang = lang.lower().strip()
    return LANGUAGE_ALIASES.get(lang, lang)


def detect_languages_from_dataset(
    dataset_name: str,
    subset: Optional[str] = None,
    split: str = "train",
    max_samples: int = 1000,
    language_field: str = "language",
) -> Counter:
    """
    Detect programming languages from a Hugging Face dataset.

    Args:
        dataset_name: Name of the dataset (e.g., "code-search-net/code_search_net")
        subset: Optional subset/configuration name
        split: Dataset split to analyze ("train", "validation", "test")
        max_samples: Maximum number of samples to analyze
        language_field: Field name containing language information

    Returns:
        Counter of detected languages with their frequencies
    """
    logging.info(f"Loading dataset: {dataset_name}")
    if subset:
        logging.info(f"Using subset: {subset}")

    try:
        # Load dataset
        if subset:
            dataset = load_dataset(dataset_name, subset, split=split, streaming=True)
        else:
            dataset = load_dataset(dataset_name, split=split, streaming=True)

        languages = Counter()
        samples_processed = 0

        logging.info(f"Analyzing up to {max_samples} samples from {split} split...")

        for sample in dataset:
            if samples_processed >= max_samples:
                break

            # Try different ways to extract language information
            lang = None

            # Direct language field
            if language_field in sample:
                lang = sample[language_field]

            # Alternative field names
            elif "lang" in sample:
                lang = sample["lang"]
            elif "programming_language" in sample:
                lang = sample["programming_language"]
            elif "file_extension" in sample:
                # Extract language from file extension
                ext = sample["file_extension"].lstrip(".")
                lang = normalize_language(ext)
            elif "path" in sample:
                # Extract from file path
                path = Path(sample["path"])
                ext = path.suffix.lstrip(".")
                if ext:
                    lang = normalize_language(ext)

            if lang:
                lang = normalize_language(str(lang))
                languages[lang] += 1

            samples_processed += 1
            if samples_processed % 100 == 0:
                logging.debug(f"Processed {samples_processed} samples...")

        logging.info(f"Processed {samples_processed} samples total")
        return languages

    except Exception as e:
        logging.error(f"Error loading dataset: {e}")
        raise


def get_available_packages(languages: Set[str]) -> Dict[str, str]:
    """
    Get available tree-sitter packages for detected languages.

    Args:
        languages: Set of detected language names

    Returns:
        Dict mapping language to package name for available packages
    """
    available = {}
    unavailable = []

    for lang in languages:
        if lang in TREE_SITTER_PACKAGES:
            available[lang] = TREE_SITTER_PACKAGES[lang]
        else:
            unavailable.append(lang)

    if unavailable:
        logging.warning(f"No tree-sitter packages available for: {', '.join(unavailable)}")

    return available


def check_installed_packages(packages: Dict[str, str]) -> Dict[str, bool]:
    """
    Check which tree-sitter packages are already installed.

    Args:
        packages: Dict mapping language to package name

    Returns:
        Dict mapping package name to installation status
    """
    status = {}

    for lang, package in packages.items():
        try:
            # Try importing the package
            module_name = package.replace("-", "_")
            __import__(module_name)
            status[package] = True
            logging.debug(f"✓ {package} already installed")
        except ImportError:
            status[package] = False
            logging.debug(f"✗ {package} not installed")

    return status


def install_packages(packages: List[str], dry_run: bool = False) -> bool:
    """
    Install tree-sitter packages using pip.

    Args:
        packages: List of package names to install
        dry_run: If True, only show what would be installed

    Returns:
        True if successful, False otherwise
    """
    if not packages:
        logging.info("No packages to install")
        return True

    cmd = ["pip", "install"] + packages

    if dry_run:
        logging.info(f"Would run: {' '.join(cmd)}")
        return True

    logging.info(f"Installing packages: {', '.join(packages)}")
    logging.info(f"Running: {' '.join(cmd)}")

    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        logging.info("Installation completed successfully")
        logging.debug(f"pip output: {result.stdout}")
        return True
    except subprocess.CalledProcessError as e:
        logging.error(f"Installation failed: {e}")
        logging.error(f"pip error: {e.stderr}")
        return False


def generate_config(languages: Counter, output_file: str):
    """
    Generate a configuration file for the detected languages.

    Args:
        languages: Counter of detected languages
        output_file: Path to output configuration file
    """
    config = {
        "syntax_masking": {
            "detected_languages": dict(languages.most_common()),
            "supported_languages": [
                lang for lang in languages.keys() if lang in TREE_SITTER_PACKAGES
            ],
            "recommended_packages": [
                TREE_SITTER_PACKAGES[lang]
                for lang in languages.keys()
                if lang in TREE_SITTER_PACKAGES
            ],
        }
    }

    with open(output_file, "w") as f:
        if output_file.endswith(".yaml") or output_file.endswith(".yml"):
            yaml.dump(config, f, default_flow_style=False, indent=2)
        else:
            json.dump(config, f, indent=2)

    logging.info(f"Configuration saved to: {output_file}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Detect languages in dataset and install tree-sitter grammars",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --dataset code-search-net/code_search_net
  %(prog)s --dataset bigcode/the-stack --subset python --max-samples 5000
  %(prog)s --dataset microsoft/CodeXGLUE --language-field lang --dry-run
  %(prog)s --config config.yaml --install-only
        """,
    )

    # Dataset options
    parser.add_argument(
        "--dataset", help="Hugging Face dataset name (e.g., 'code-search-net/code_search_net')"
    )
    parser.add_argument("--subset", help="Dataset subset/configuration name")
    parser.add_argument(
        "--split", default="train", help="Dataset split to analyze (default: train)"
    )
    parser.add_argument(
        "--max-samples", type=int, default=1000, help="Maximum samples to analyze (default: 1000)"
    )
    parser.add_argument(
        "--language-field",
        default="language",
        help="Field name containing language info (default: language)",
    )

    # Installation options
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be installed without actually installing",
    )
    parser.add_argument(
        "--install-only",
        action="store_true",
        help="Skip dataset analysis, only install from config file",
    )
    parser.add_argument(
        "--min-frequency",
        type=int,
        default=1,
        help="Minimum language frequency to install (default: 1)",
    )

    # Output options
    parser.add_argument("--config", help="Output configuration file (JSON/YAML based on extension)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    setup_logging(args.verbose)

    if args.install_only:
        if not args.config:
            logging.error("--config required when using --install-only")
            sys.exit(1)

        # Load configuration and install packages
        with open(args.config) as f:
            if args.config.endswith((".yaml", ".yml")):
                config = yaml.safe_load(f)
            else:
                config = json.load(f)

        packages = config["syntax_masking"]["recommended_packages"]
        install_packages(packages, args.dry_run)
        return

    if not args.dataset:
        logging.error("--dataset required (unless using --install-only)")
        sys.exit(1)

    # Detect languages from dataset
    try:
        languages = detect_languages_from_dataset(
            args.dataset, args.subset, args.split, args.max_samples, args.language_field
        )
    except Exception as e:
        logging.error(f"Failed to analyze dataset: {e}")
        sys.exit(1)

    if not languages:
        logging.warning("No languages detected in dataset")
        return

    # Filter by minimum frequency
    filtered_languages = Counter(
        {lang: count for lang, count in languages.items() if count >= args.min_frequency}
    )

    logging.info(f"Detected languages (≥{args.min_frequency} samples):")
    for lang, count in filtered_languages.most_common():
        logging.info(f"  {lang}: {count} samples")

    # Get available packages
    available_packages = get_available_packages(set(filtered_languages.keys()))

    if not available_packages:
        logging.warning("No tree-sitter packages available for detected languages")
        return

    logging.info("Available tree-sitter packages:")
    for lang, package in available_packages.items():
        logging.info(f"  {lang}: {package}")

    # Check installation status
    installation_status = check_installed_packages(available_packages)

    # Determine what needs to be installed
    to_install = [package for package, installed in installation_status.items() if not installed]

    already_installed = [package for package, installed in installation_status.items() if installed]

    if already_installed:
        logging.info(f"Already installed: {', '.join(already_installed)}")

    if to_install:
        logging.info(f"Need to install: {', '.join(to_install)}")
        success = install_packages(to_install, args.dry_run)
        if not success and not args.dry_run:
            sys.exit(1)
    else:
        logging.info("All required packages already installed")

    # Generate configuration file if requested
    if args.config:
        generate_config(filtered_languages, args.config)

    logging.info("Language detection and installation complete!")


if __name__ == "__main__":
    main()
