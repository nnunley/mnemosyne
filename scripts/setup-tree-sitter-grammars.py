#!/usr/bin/env python3
"""
Setup tree-sitter grammars for all programming languages in our training data.
This is required for proper code masking and parsing in Mnemosyne.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

# Language configurations with their tree-sitter grammar repositories
LANGUAGE_GRAMMARS = {
    "python": {
        "repo": "https://github.com/tree-sitter/tree-sitter-python",
        "languages": ["python"],
        "extensions": [".py", ".pyi", ".pyx", ".pxd"],
        "datasets": ["the-stack-v2-python", "starcoder-python"],
    },
    "javascript": {
        "repo": "https://github.com/tree-sitter/tree-sitter-javascript",
        "languages": ["javascript"],
        "extensions": [".js", ".jsx", ".mjs"],
        "datasets": ["the-stack-v2-javascript"],
    },
    "typescript": {
        "repo": "https://github.com/tree-sitter/tree-sitter-typescript",
        "languages": ["typescript", "tsx"],
        "extensions": [".ts", ".tsx"],
        "datasets": ["the-stack-v2-typescript"],
    },
    "java": {
        "repo": "https://github.com/tree-sitter/tree-sitter-java",
        "languages": ["java"],
        "extensions": [".java"],
        "datasets": ["the-stack-v2-java"],
    },
    "c": {
        "repo": "https://github.com/tree-sitter/tree-sitter-c",
        "languages": ["c"],
        "extensions": [".c", ".h"],
        "datasets": ["the-stack-v2-c"],
    },
    "cpp": {
        "repo": "https://github.com/tree-sitter/tree-sitter-cpp",
        "languages": ["cpp"],
        "extensions": [".cpp", ".cc", ".cxx", ".hpp", ".hh", ".hxx"],
        "datasets": ["the-stack-v2-cpp"],
    },
    "go": {
        "repo": "https://github.com/tree-sitter/tree-sitter-go",
        "languages": ["go"],
        "extensions": [".go"],
        "datasets": ["the-stack-v2-go"],
    },
    "rust": {
        "repo": "https://github.com/tree-sitter/tree-sitter-rust",
        "languages": ["rust"],
        "extensions": [".rs"],
        "datasets": ["the-stack-v2-rust"],
    },
    "ruby": {
        "repo": "https://github.com/tree-sitter/tree-sitter-ruby",
        "languages": ["ruby"],
        "extensions": [".rb"],
        "datasets": ["the-stack-v2-ruby"],
    },
    "php": {
        "repo": "https://github.com/tree-sitter/tree-sitter-php",
        "languages": ["php"],
        "extensions": [".php"],
        "datasets": ["the-stack-v2-php"],
    },
    "bash": {
        "repo": "https://github.com/tree-sitter/tree-sitter-bash",
        "languages": ["bash"],
        "extensions": [".sh", ".bash"],
        "datasets": ["shell-scripts"],
    },
    "json": {
        "repo": "https://github.com/tree-sitter/tree-sitter-json",
        "languages": ["json"],
        "extensions": [".json"],
        "datasets": ["config-files"],
    },
    "yaml": {
        "repo": "https://github.com/ikatyang/tree-sitter-yaml",
        "languages": ["yaml"],
        "extensions": [".yaml", ".yml"],
        "datasets": ["config-files"],
    },
    "markdown": {
        "repo": "https://github.com/MDeiml/tree-sitter-markdown",
        "languages": ["markdown"],
        "extensions": [".md", ".markdown"],
        "datasets": ["documentation"],
    },
    "html": {
        "repo": "https://github.com/tree-sitter/tree-sitter-html",
        "languages": ["html"],
        "extensions": [".html", ".htm"],
        "datasets": ["web-content"],
    },
    "css": {
        "repo": "https://github.com/tree-sitter/tree-sitter-css",
        "languages": ["css"],
        "extensions": [".css", ".scss", ".sass"],
        "datasets": ["web-content"],
    },
    "sql": {
        "repo": "https://github.com/DerekStride/tree-sitter-sql",
        "languages": ["sql"],
        "extensions": [".sql"],
        "datasets": ["database-queries"],
    },
    "latex": {
        "repo": "https://github.com/latex-lsp/tree-sitter-latex",
        "languages": ["latex"],
        "extensions": [".tex", ".latex"],
        "datasets": ["arxiv", "scientific-papers"],
    },
}


def check_dependencies():
    """Check if required dependencies are installed."""
    print("🔍 Checking dependencies...")

    # Check for git
    try:
        subprocess.run(["git", "--version"], check=True, capture_output=True)
        print("✅ Git is installed")
    except:
        print("❌ Git is required. Please install git.")
        return False

    # Check for tree-sitter CLI
    try:
        subprocess.run(["tree-sitter", "--version"], check=True, capture_output=True)
        print("✅ Tree-sitter CLI is installed")
    except:
        print("⚠️ Tree-sitter CLI not found. Installing...")
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "tree-sitter-cli"], check=True)
            print("✅ Tree-sitter CLI installed")
        except:
            print("❌ Failed to install tree-sitter CLI")
            return False

    # Check for Python tree-sitter bindings
    try:
        import tree_sitter

        print("✅ Python tree-sitter bindings installed")
    except ImportError:
        print("⚠️ Python tree-sitter bindings not found. Installing...")
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "tree-sitter"], check=True)
            print("✅ Python tree-sitter bindings installed")
        except:
            print("❌ Failed to install tree-sitter bindings")
            return False

    return True


def setup_grammar(name: str, config: Dict, grammar_dir: Path) -> bool:
    """Setup a single tree-sitter grammar."""
    print(f"\n📦 Setting up {name} grammar...")

    # Clone repository
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        repo_path = temp_path / name

        try:
            # Clone the grammar repository
            subprocess.run(
                ["git", "clone", "--depth", "1", config["repo"], str(repo_path)],
                check=True,
                capture_output=True,
            )

            # Build the grammar
            for language in config["languages"]:
                print(f"  Building {language}...")

                # Find the grammar.js file
                grammar_files = list(repo_path.rglob("grammar.js"))
                if not grammar_files:
                    print(f"  ⚠️ No grammar.js found for {language}")
                    continue

                # Use the first grammar.js found
                grammar_path = grammar_files[0].parent

                # Generate parser
                subprocess.run(
                    ["tree-sitter", "generate"],
                    cwd=str(grammar_path),
                    check=True,
                    capture_output=True,
                )

                # Build parser
                subprocess.run(
                    ["tree-sitter", "build"], cwd=str(grammar_path), check=True, capture_output=True
                )

                # Copy built files to grammar directory
                src_dir = grammar_path / "src"
                if src_dir.exists():
                    dest_dir = grammar_dir / language
                    dest_dir.mkdir(parents=True, exist_ok=True)

                    # Copy necessary files
                    for file in ["parser.c", "scanner.c", "scanner.cc"]:
                        src_file = src_dir / file
                        if src_file.exists():
                            shutil.copy2(src_file, dest_dir / file)

                    # Copy tree_sitter directory if it exists
                    ts_dir = grammar_path / "tree_sitter"
                    if ts_dir.exists():
                        shutil.copytree(ts_dir, dest_dir / "tree_sitter", dirs_exist_ok=True)

                    print(f"  ✅ {language} grammar built successfully")
                else:
                    print(f"  ⚠️ No src directory found for {language}")

            return True

        except subprocess.CalledProcessError as e:
            print(f"  ❌ Failed to setup {name}: {e}")
            return False
        except Exception as e:
            print(f"  ❌ Unexpected error setting up {name}: {e}")
            return False


def create_language_config(grammar_dir: Path):
    """Create configuration file for language detection and parsing."""
    config = {"languages": {}, "extension_map": {}, "dataset_map": {}}

    for name, lang_config in LANGUAGE_GRAMMARS.items():
        for language in lang_config["languages"]:
            config["languages"][language] = {
                "name": name,
                "extensions": lang_config["extensions"],
                "grammar_path": str(grammar_dir / language),
            }

        # Map extensions to languages
        for ext in lang_config["extensions"]:
            config["extension_map"][ext] = lang_config["languages"][0]

        # Map datasets to languages
        for dataset in lang_config["datasets"]:
            if dataset not in config["dataset_map"]:
                config["dataset_map"][dataset] = []
            config["dataset_map"][dataset].extend(lang_config["languages"])

    # Save configuration
    config_path = grammar_dir / "language_config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    print(f"\n📝 Language configuration saved to: {config_path}")
    return config_path


def create_code_masking_module(grammar_dir: Path):
    """Create Python module for code-aware masking."""

    module_content = '''"""
Code-aware masking for Mnemosyne using tree-sitter.
Auto-generated by setup-tree-sitter-grammars.py
"""

import tree_sitter
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import random

# Load language configuration
GRAMMAR_DIR = Path(__file__).parent / "grammars"
with open(GRAMMAR_DIR / "language_config.json") as f:
    LANGUAGE_CONFIG = json.load(f)

# Initialize parsers
PARSERS = {}

def init_parser(language: str) -> tree_sitter.Parser:
    """Initialize parser for a language."""
    if language in PARSERS:
        return PARSERS[language]

    config = LANGUAGE_CONFIG["languages"].get(language)
    if not config:
        raise ValueError(f"Unknown language: {language}")

    # Load language library
    grammar_path = Path(config["grammar_path"])
    if not grammar_path.exists():
        raise ValueError(f"Grammar not found: {grammar_path}")

    # Create parser
    parser = tree_sitter.Parser()
    language_obj = tree_sitter.Language.build_library(
        str(grammar_path / f"{language}.so"),
        [str(grammar_path)]
    )
    parser.set_language(language_obj)

    PARSERS[language] = parser
    return parser


def detect_language(code: str, filename: Optional[str] = None) -> Optional[str]:
    """Detect programming language from code or filename."""
    if filename:
        ext = Path(filename).suffix.lower()
        if ext in LANGUAGE_CONFIG["extension_map"]:
            return LANGUAGE_CONFIG["extension_map"][ext]

    # Simple heuristics for common languages
    if "def " in code and "import " in code:
        return "python"
    elif "function " in code and ("const " in code or "let " in code):
        return "javascript"
    elif "public class " in code or "private " in code:
        return "java"
    elif "#include " in code:
        return "c" if ".h>" in code else "cpp"
    elif "fn main()" in code or "impl " in code:
        return "rust"
    elif "package main" in code:
        return "go"

    return None


def get_maskable_nodes(tree: tree_sitter.Tree, language: str) -> List[tree_sitter.Node]:
    """Get nodes suitable for masking based on language."""
    maskable_types = {
        "python": ["identifier", "string", "integer", "float", "call"],
        "javascript": ["identifier", "string_fragment", "number", "call_expression"],
        "java": ["identifier", "string_literal", "decimal_integer_literal", "method_invocation"],
        "c": ["identifier", "string_literal", "number_literal", "call_expression"],
        "cpp": ["identifier", "string_literal", "number_literal", "call_expression"],
        "go": ["identifier", "interpreted_string_literal", "int_literal", "call_expression"],
        "rust": ["identifier", "string_literal", "integer_literal", "call_expression"],
    }

    node_types = maskable_types.get(language, ["identifier", "string", "number"])

    def collect_nodes(node: tree_sitter.Node, nodes: List[tree_sitter.Node]):
        if node.type in node_types:
            nodes.append(node)
        for child in node.children:
            collect_nodes(child, nodes)

    nodes = []
    collect_nodes(tree.root_node, nodes)
    return nodes


def mask_code(
    code: str,
    language: Optional[str] = None,
    mask_ratio: float = 0.15,
    mask_token: str = "[MASK]"
) -> Tuple[str, List[Tuple[int, int, str]]]:
    """
    Mask code intelligently using tree-sitter parsing.

    Returns:
        Tuple of (masked_code, mask_positions)
        where mask_positions is a list of (start, end, original_text) tuples
    """
    # Detect language if not provided
    if not language:
        language = detect_language(code)
        if not language:
            # Fallback to random masking
            return _random_mask(code, mask_ratio, mask_token)

    try:
        # Parse code
        parser = init_parser(language)
        tree = parser.parse(bytes(code, "utf-8"))

        # Get maskable nodes
        nodes = get_maskable_nodes(tree, language)
        if not nodes:
            return _random_mask(code, mask_ratio, mask_token)

        # Select nodes to mask
        num_mask = max(1, int(len(nodes) * mask_ratio))
        masked_nodes = random.sample(nodes, min(num_mask, len(nodes)))

        # Sort by position (reverse order for replacement)
        masked_nodes.sort(key=lambda n: n.start_byte, reverse=True)

        # Apply masks
        masked_code = code
        mask_positions = []

        for node in masked_nodes:
            start = node.start_byte
            end = node.end_byte
            original = code[start:end]

            # Replace with mask token
            masked_code = masked_code[:start] + mask_token + masked_code[end:]
            mask_positions.append((start, end, original))

        return masked_code, mask_positions

    except Exception as e:
        print(f"Warning: Failed to parse {language} code: {e}")
        return _random_mask(code, mask_ratio, mask_token)


def _random_mask(code: str, mask_ratio: float, mask_token: str) -> Tuple[str, List[Tuple[int, int, str]]]:
    """Fallback random masking when parsing fails."""
    words = code.split()
    num_mask = max(1, int(len(words) * mask_ratio))
    mask_indices = random.sample(range(len(words)), min(num_mask, len(words)))

    masked_words = []
    mask_positions = []
    current_pos = 0

    for i, word in enumerate(words):
        word_start = code.find(word, current_pos)
        word_end = word_start + len(word)

        if i in mask_indices:
            masked_words.append(mask_token)
            mask_positions.append((word_start, word_end, word))
        else:
            masked_words.append(word)

        current_pos = word_end

    return " ".join(masked_words), mask_positions


# Example usage
if __name__ == "__main__":
    # Test Python code masking
    python_code = """
def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)
"""

    masked_code, positions = mask_code(python_code, language="python")
    print("Original:", python_code)
    print("Masked:", masked_code)
    print("Positions:", positions)
'''

    # Save module
    module_path = Path("src/data/code_masking.py")
    module_path.parent.mkdir(parents=True, exist_ok=True)

    with open(module_path, "w") as f:
        f.write(module_content)

    print(f"\n📝 Code masking module created at: {module_path}")


def main():
    print("🚀 Setting up Tree-Sitter grammars for Mnemosyne")
    print("=" * 50)

    # Check dependencies
    if not check_dependencies():
        print("\n❌ Missing dependencies. Please install required packages.")
        return

    # Create grammar directory
    grammar_dir = Path("src/data/grammars")
    grammar_dir.mkdir(parents=True, exist_ok=True)

    # Setup each grammar
    successful = []
    failed = []

    for name, config in LANGUAGE_GRAMMARS.items():
        if setup_grammar(name, config, grammar_dir):
            successful.append(name)
        else:
            failed.append(name)

    # Create configuration
    config_path = create_language_config(grammar_dir)

    # Create code masking module
    create_code_masking_module(grammar_dir)

    # Summary
    print("\n📊 Setup Summary")
    print("=" * 50)
    print(f"✅ Successfully installed: {len(successful)} grammars")
    if successful:
        print(f"   Languages: {', '.join(successful)}")

    if failed:
        print(f"\n⚠️ Failed to install: {len(failed)} grammars")
        print(f"   Languages: {', '.join(failed)}")

    print(f"\n📁 Grammar files saved to: {grammar_dir}")
    print(f"📝 Configuration saved to: {config_path}")
    print(f"🐍 Code masking module: src/data/code_masking.py")

    print("\n✅ Tree-sitter setup complete!")
    print("\n📋 Next steps:")
    print("1. The code masking module is ready to use")
    print("2. Import it in your dataset: from src.data.code_masking import mask_code")
    print("3. Use it for intelligent code masking during training")


if __name__ == "__main__":
    main()
