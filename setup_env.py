#!/usr/bin/env python3
"""
Setup script for Mercury diffusion model development environment using uv.
"""

import subprocess
import sys
import os
from pathlib import Path


def run_command(cmd, description):
    """Run a command and handle errors."""
    print(f"📦 {description}...")
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        if result.stdout.strip():
            print(f"✅ {result.stdout.strip()}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error: {e}")
        if e.stderr:
            print(f"   {e.stderr}")
        return False


def check_uv_installed():
    """Check if uv is installed."""
    try:
        result = subprocess.run(["uv", "--version"], capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ uv is installed: {result.stdout.strip()}")
            return True
    except FileNotFoundError:
        pass
    
    print("❌ uv is not installed")
    print("💡 Install uv with: curl -LsSf https://astral.sh/uv/install.sh | sh")
    return False


def setup_virtual_environment():
    """Set up virtual environment using uv."""
    print("🚀 Setting up Mercury development environment with uv")
    print("=" * 60)
    
    # Check if uv is installed
    if not check_uv_installed():
        return False
    
    # Create virtual environment
    if not run_command("uv venv", "Creating virtual environment"):
        return False
    
    # Install dependencies
    if not run_command("uv pip install -r requirements.txt", "Installing dependencies"):
        return False
    
    # Install development dependencies
    dev_deps = [
        "jupyter",
        "ipykernel", 
        "notebook"
    ]
    
    for dep in dev_deps:
        if not run_command(f"uv pip install {dep}", f"Installing {dep}"):
            print(f"⚠️  Warning: Failed to install {dep}")
    
    print("\n🎉 Environment setup completed!")
    print("\n📋 Next steps:")
    print("   1. Activate the environment:")
    print("      source .venv/bin/activate  # On Unix/macOS")
    print("      .venv\\Scripts\\activate     # On Windows")
    print("   2. Or run commands with uv:")
    print("      uv run python train.py")
    print("      uv run python visualization_demo.py --demo basic")
    print("   3. Run tests:")
    print("      uv run pytest tests/ -v")
    
    return True


def create_activation_scripts():
    """Create convenience scripts for environment activation."""
    
    # Unix/macOS activation script
    unix_script = """#!/bin/bash
# Mercury development environment activation script

echo "🔥 Activating Mercury development environment..."

# Check if uv is available
if ! command -v uv &> /dev/null; then
    echo "❌ uv is not installed. Install with:"
    echo "   curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

# Activate virtual environment
if [ -d ".venv" ]; then
    source .venv/bin/activate
    echo "✅ Virtual environment activated"
    echo "💡 Run 'deactivate' to exit the environment"
    echo ""
    echo "🚀 Available commands:"
    echo "   python train.py              # Train the model"
    echo "   python visualization_demo.py # Run visualization demo"
    echo "   python conversational_demo.py # Run conversational demo"
    echo "   pytest tests/ -v             # Run tests"
else
    echo "❌ Virtual environment not found. Run setup_env.py first."
    exit 1
fi
"""
    
    # Windows activation script
    windows_script = """@echo off
REM Mercury development environment activation script

echo 🔥 Activating Mercury development environment...

REM Check if uv is available
where uv >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo ❌ uv is not installed. Install from: https://astral.sh/uv/
    exit /b 1
)

REM Activate virtual environment
if exist ".venv" (
    call .venv\\Scripts\\activate.bat
    echo ✅ Virtual environment activated
    echo 💡 Run 'deactivate' to exit the environment
    echo.
    echo 🚀 Available commands:
    echo    python train.py              # Train the model
    echo    python visualization_demo.py # Run visualization demo
    echo    python conversational_demo.py # Run conversational demo
    echo    pytest tests/ -v             # Run tests
) else (
    echo ❌ Virtual environment not found. Run setup_env.py first.
    exit /b 1
)
"""
    
    # Write scripts
    Path("activate_env.sh").write_text(unix_script)
    Path("activate_env.bat").write_text(windows_script)
    
    # Make Unix script executable
    try:
        os.chmod("activate_env.sh", 0o755)
    except:
        pass
    
    print("✅ Created activation scripts:")
    print("   - activate_env.sh (Unix/macOS)")
    print("   - activate_env.bat (Windows)")


def main():
    """Main setup function."""
    if len(sys.argv) > 1 and sys.argv[1] == "--check":
        # Just check if environment is set up
        if Path(".venv").exists():
            print("✅ Virtual environment exists")
            try:
                result = subprocess.run([".venv/bin/python", "-c", "import torch; print('✅ PyTorch available')"], 
                                      capture_output=True, text=True)
                if result.returncode == 0:
                    print(result.stdout.strip())
                else:
                    print("❌ Dependencies not installed properly")
            except:
                print("❌ Environment not working properly")
        else:
            print("❌ Virtual environment not found")
        return
    
    # Set up environment
    success = setup_virtual_environment()
    
    if success:
        create_activation_scripts()
        
        print("\n🎯 Quick test - running a simple import check...")
        test_cmd = "uv run python -c \"import torch; import matplotlib; print('✅ Core dependencies working!')\""
        if run_command(test_cmd, "Testing core dependencies"):
            print("\n🌟 Environment is ready! You can now:")
            print("   • Train models: uv run python train.py")
            print("   • Visualize diffusion: uv run python visualization_demo.py --demo basic")
            print("   • Chat with model: uv run python conversational_demo.py")
            print("   • Run tests: uv run pytest tests/ -v")
        else:
            print("\n⚠️  Environment created but dependencies may have issues")
    else:
        print("\n❌ Environment setup failed")
        sys.exit(1)


if __name__ == "__main__":
    main()