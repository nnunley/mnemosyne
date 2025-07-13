#!/usr/bin/env python3
"""
Rename all Titans references to Mnemosyne for consistency.

This script performs a comprehensive renaming across the codebase:
- MnemosyneConfig -> MnemosyneConfig
- mnemosyne_config -> mnemosyne_config
- NeuralMemoryModule -> MnemosyneMemoryModule
- etc.
"""

import os
import re
from pathlib import Path
from typing import List, Tuple


# Define renaming patterns
RENAME_PATTERNS = [
    # Class names
    (r'\bTitansConfig\b', 'MnemosyneConfig'),
    (r'\bSimplifiedTitansConfig\b', 'SimplifiedMnemosyneConfig'),
    (r'\bTitans([A-Z]\w*)\b', r'Mnemosyne\1'),  # Generic pattern for other Titans classes
    
    # File/module names (lowercase)
    (r'\btitans_config\b', 'mnemosyne_config'),
    (r'\btitans_memory\b', 'mnemosyne_memory'),
    (r'\btitans_', 'mnemosyne_'),
    
    # Import statements
    (r'from \.\.config\.mnemosyne_config import', 'from ..config.mnemosyne_config import'),
    (r'from src\.config\.mnemosyne_config import', 'from src.config.mnemosyne_config import'),
    (r'import mnemosyne_', 'import mnemosyne_'),
    
    # Comments and docstrings
    (r'Mnemosyne-style', 'Mnemosyne-style'),
    (r'Mnemosyne memory', 'Mnemosyne memory'),
    (r'Titans paper', 'Titans paper'),  # Keep paper references
    (r'Mnemosyne', 'Mnemosyne'),
    
    # Variable names (be careful not to break things)
    (r'\btitans_config\b', 'mnemosyne_config'),
    (r'\bconfig: MnemosyneConfig\b', 'config: MnemosyneConfig'),
]

# Files to rename
FILE_RENAMES = [
    ('src/config/mnemosyne_config.py', 'src/config/mnemosyne_config.py'),
    ('src/config/mnemosyne_config_v2.py', 'src/config/mnemosyne_config_v2.py'),
    ('src/config/mnemosyne_config_networked.py', 'src/config/mnemosyne_config_networked.py'),
    ('src/models/mnemosyne_memory.py', 'src/models/mnemosyne_memory.py'),
    ('src/models/mnemosyne_memory_integrated.py', 'src/models/mnemosyne_memory_integrated.py'),
    ('src/models/mnemosyne_memory_preconditioning.py', 'src/models/mnemosyne_memory_preconditioning.py'),
    ('src/models/mnemosyne_rl_memory.py', 'src/models/mnemosyne_rl_memory.py'),
    ('tests/unit/test_titans_memory.py', 'tests/unit/test_mnemosyne_memory.py'),
    ('scripts/test-titans-light.py', 'scripts/test-mnemosyne-light.py'),
    ('docs/mnemosyne_quick_start.md', 'docs/mnemosyne_quick_start.md'),
    ('docs/mnemosyne_augmented_diffusion_design.md', 'docs/mnemosyne_diffusion_design.md'),
]


def process_file(file_path: Path, patterns: List[Tuple[str, str]], dry_run: bool = False):
    """Process a single file with the renaming patterns."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
    except Exception as e:
        print(f"⚠️  Error reading {file_path}: {e}")
        return False
    
    original_content = content
    changes = []
    
    # Apply all patterns
    for pattern, replacement in patterns:
        new_content = re.sub(pattern, replacement, content)
        if new_content != content:
            # Find what changed
            matches = re.findall(pattern, content)
            if matches:
                changes.extend([(m, pattern, replacement) for m in matches if isinstance(m, str)])
            content = new_content
    
    if content != original_content:
        if dry_run:
            print(f"\n📄 Would modify: {file_path}")
            for match, pattern, replacement in changes[:5]:  # Show first 5 changes
                print(f"  '{match}' → '{re.sub(pattern, replacement, match)}'")
            if len(changes) > 5:
                print(f"  ... and {len(changes) - 5} more changes")
        else:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"✅ Modified: {file_path} ({len(changes)} changes)")
        return True
    return False


def rename_files(file_renames: List[Tuple[str, str]], dry_run: bool = False):
    """Rename files according to the mapping."""
    for old_path, new_path in file_renames:
        old_path_obj = Path(old_path)
        new_path_obj = Path(new_path)
        
        if old_path_obj.exists():
            if dry_run:
                print(f"📁 Would rename: {old_path} → {new_path}")
            else:
                # Create directory if needed
                new_path_obj.parent.mkdir(parents=True, exist_ok=True)
                old_path_obj.rename(new_path_obj)
                print(f"✅ Renamed: {old_path} → {new_path}")
        elif new_path_obj.exists():
            print(f"ℹ️  Already renamed: {new_path}")
        else:
            print(f"⚠️  File not found: {old_path}")


def find_python_files(root_dir: Path) -> List[Path]:
    """Find all Python files in the project."""
    python_files = []
    for pattern in ['**/*.py', '**/*.md', '**/*.yaml', '**/*.yml']:
        python_files.extend(root_dir.glob(pattern))
    
    # Filter out unwanted paths
    python_files = [
        f for f in python_files 
        if not any(part in str(f) for part in ['.git', '__pycache__', '.pytest_cache', 'venv', '.venv'])
    ]
    
    return sorted(python_files)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Rename Titans to Mnemosyne throughout the codebase")
    parser.add_argument('--dry-run', action='store_true', help="Show what would be changed without modifying files")
    parser.add_argument('--skip-file-rename', action='store_true', help="Skip renaming files")
    parser.add_argument('--pattern', help="Test a specific pattern on a file")
    parser.add_argument('--file', help="Process only a specific file")
    
    args = parser.parse_args()
    
    # Get project root
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    
    print("🔄 Titans → Mnemosyne Renaming Tool")
    print("=" * 50)
    
    if args.pattern and args.file:
        # Test mode
        print(f"\n🧪 Testing pattern '{args.pattern}' on {args.file}")
        process_file(Path(args.file), [(args.pattern, 'REPLACEMENT')], dry_run=True)
        return
    
    # First, rename files
    if not args.skip_file_rename:
        print("\n📁 Renaming files...")
        rename_files(FILE_RENAMES, dry_run=args.dry_run)
    
    # Then, update content
    print(f"\n📝 Processing file contents...")
    
    files = find_python_files(project_root)
    if args.file:
        files = [Path(args.file)]
    
    modified_count = 0
    for file_path in files:
        if process_file(file_path, RENAME_PATTERNS, dry_run=args.dry_run):
            modified_count += 1
    
    print(f"\n✨ Summary: {'Would modify' if args.dry_run else 'Modified'} {modified_count} files")
    
    if args.dry_run:
        print("\n💡 Run without --dry-run to apply changes")
    else:
        print("\n⚠️  Remember to:")
        print("1. Update any external references or documentation")
        print("2. Run tests to ensure nothing broke")
        print("3. Commit these changes separately")


if __name__ == "__main__":
    main()