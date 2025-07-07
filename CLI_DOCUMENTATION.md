# Hermes CLI Documentation

Hermes is a unified command-line interface for training, optimization, and utilities for diffusion-based language generation models.

## Installation

```bash
# Make sure all dependencies are installed
python -m pip install click numpy torch matplotlib optuna

# Make the CLI executable
chmod +x hermes.py
```

## Usage

```bash
python hermes.py [COMMAND] [OPTIONS]
```

## Commands Overview

- `train` - Train diffusion models with various configurations
- `optimize` - Hyperparameter optimization for quality or performance
- `demo` - Run demonstrations and visualizations  
- `utils` - Utility commands for setup and maintenance

## Training Commands

### Basic Training

Train with individual parameter options:

```bash
python hermes.py train basic [OPTIONS]
```

**Key Options:**
- `-e, --epochs INTEGER` - Number of training epochs (default: 10)
- `-b, --batch-size INTEGER` - Batch size for training (default: 4)
- `-lr, --learning-rate FLOAT` - Learning rate (default: 1e-4)
- `-d, --device TEXT` - Device: auto, cpu, cuda, mps (default: auto)
- `--max-seq-len INTEGER` - Maximum sequence length (default: 512)
- `--d-model INTEGER` - Model dimension (default: 512)
- `--num-layers INTEGER` - Number of transformer layers (default: 6)
- `--num-heads INTEGER` - Number of attention heads (default: 8)
- `--timesteps INTEGER` - Number of diffusion timesteps (default: 100)

**Examples:**
```bash
# Basic training with default settings
python hermes.py train basic

# Train for 20 epochs with larger batch size and longer sequences
python hermes.py train basic --epochs 20 --batch-size 8 --max-seq-len 1024

# Train on specific device with custom model architecture
python hermes.py train basic --device mps --d-model 768 --num-layers 8 --num-heads 12

# Resume training from checkpoint
python hermes.py train basic --resume models/checkpoint_epoch_10.pt
```

### Configuration-Based Training

Train using a JSON configuration file:

```bash
python hermes.py train from-config CONFIG_FILE [OPTIONS]
```

**Options:**
- `--override key=value` - Override config values (can be used multiple times)

**Examples:**
```bash
# Train with optimized configuration from optimization results
python hermes.py train from-config quality_results/optimization_results.json

# Train with config file but override some parameters
python hermes.py train from-config my_config.json --override epochs=25 --override batch_size=8

# Use optimization results directly
python hermes.py train from-config performance_results/performance_results.json
```

## Optimization Commands

### Quality Optimization

Optimize hyperparameters to minimize loss and improve model quality:

```bash
python hermes.py optimize quality [OPTIONS]
```

**Options:**
- `-s, --strategy [bayesian|pso|differential_evolution|grid|random]` - Optimization strategy (default: bayesian)
- `-t, --trials INTEGER` - Number of optimization trials (default: 20)
- `-o, --output PATH` - Output directory for results (default: quality_results)
- `--target-loss FLOAT` - Target loss value (default: 2.0)
- `--current-loss FLOAT` - Current baseline loss (default: 4.45)

**Optimization Strategies:**
- **Bayesian** - Uses Optuna's TPE algorithm for intelligent search
- **PSO** - Particle Swarm Optimization for global search
- **Differential Evolution** - Evolutionary algorithm for robust optimization
- **Grid** - Systematic grid search over reduced parameter space
- **Random** - Random sampling for baseline comparison

**Examples:**
```bash
# Run Bayesian optimization to improve quality
python hermes.py optimize quality --strategy bayesian --trials 30

# Quick random search for baseline
python hermes.py optimize quality --strategy random --trials 10

# Thorough optimization with differential evolution
python hermes.py optimize quality --strategy differential_evolution --trials 50 --target-loss 1.5

# Grid search with custom output directory
python hermes.py optimize quality --strategy grid --trials 20 --output my_optimization_results
```

### Performance Optimization

Optimize for higher throughput and efficiency:

```bash
python hermes.py optimize performance [OPTIONS]
```

**Options:**
- `-s, --strategy [bayesian|pso|differential_evolution]` - Optimization strategy (default: differential_evolution)
- `-t, --trials INTEGER` - Number of optimization trials (default: 25)
- `-o, --output PATH` - Output directory for results (default: performance_results)
- `--target-throughput FLOAT` - Target throughput in tokens/sec (default: 100.0)

**Examples:**
```bash
# Optimize for high throughput
python hermes.py optimize performance --strategy differential_evolution --trials 30

# Target specific throughput
python hermes.py optimize performance --target-throughput 150 --trials 40

# Quick performance check
python hermes.py optimize performance --strategy pso --trials 15
```

## Demo Commands

### Text Generation

Generate text using trained models:

```bash
python hermes.py demo generate [OPTIONS]
```

**Options:**
- `-p, --prompt TEXT` - Text prompt for generation (default: "Hello world")
- `-l, --length INTEGER` - Maximum generation length (default: 50)
- `-temp, --temperature FLOAT` - Sampling temperature (default: 1.0)
- `--model-path PATH` - Path to trained model checkpoint

**Examples:**
```bash
# Generate with default settings
python hermes.py demo generate

# Generate longer text with custom prompt
python hermes.py demo generate --prompt "def fibonacci(n):" --length 100

# Use specific model and temperature
python hermes.py demo generate --model-path models/best_model.pt --temperature 0.8
```

### Visualization

Visualize the diffusion denoising process:

```bash
python hermes.py demo visualize [OPTIONS]
```

**Options:**
- `-p, --prompt TEXT` - Text prompt for visualization (default: "Hello world")
- `--steps INTEGER` - Number of denoising steps to show (default: 20)
- `--save-path PATH` - Path to save visualization (default: visualization_demo.png)

**Examples:**
```bash
# Create visualization with default settings
python hermes.py demo visualize

# Detailed visualization with more steps
python hermes.py demo visualize --prompt "print('Hello')" --steps 50

# Save to custom location
python hermes.py demo visualize --save-path my_visualization.png
```

## Utility Commands

### Environment Setup

Set up the development environment:

```bash
python hermes.py utils setup-env [OPTIONS]
```

**Options:**
- `--force` - Force recreation of virtual environment

**Examples:**
```bash
# Set up environment
python hermes.py utils setup-env

# Force recreate environment
python hermes.py utils setup-env --force
```

### Testing

Run tests for various components:

```bash
python hermes.py utils test [OPTIONS]
```

**Options:**
- `--component [all|model|training|optimization|visualization]` - Test component (default: all)
- `-v, --verbose` - Verbose test output

**Examples:**
```bash
# Run all tests
python hermes.py utils test

# Test specific component
python hermes.py utils test --component optimization

# Verbose testing
python hermes.py utils test --component model --verbose
```

### System Information

Display system and project information:

```bash
python hermes.py utils info
```

## Advanced Usage

### Workflow Examples

**Complete Quality Optimization Workflow:**
```bash
# 1. Set up environment
python hermes.py utils setup-env

# 2. Run system check
python hermes.py utils info

# 3. Optimize for quality
python hermes.py optimize quality --strategy bayesian --trials 30

# 4. Train with optimized config
python hermes.py train from-config quality_results/optimization_results.json

# 5. Generate text to test quality
python hermes.py demo generate --model-path models/final_model.pt
```

**Performance-Focused Workflow:**
```bash
# 1. Optimize for performance
python hermes.py optimize performance --strategy differential_evolution --trials 25 --target-throughput 150

# 2. Train with performance config
python hermes.py train from-config performance_results/performance_results.json

# 3. Test and validate
python hermes.py utils test --component training
```

**Research and Development Workflow:**
```bash
# 1. Quick quality baseline
python hermes.py optimize quality --strategy random --trials 10

# 2. Systematic grid search
python hermes.py optimize quality --strategy grid --trials 20

# 3. Advanced optimization
python hermes.py optimize quality --strategy bayesian --trials 50

# 4. Compare results and select best
python hermes.py train from-config quality_results/optimization_results.json

# 5. Visualize results
python hermes.py demo visualize --prompt "def main():" --steps 30
```

### Configuration Files

Optimization results are saved as JSON files that can be used directly for training:

```json
{
  "strategy": "bayesian",
  "trials": 30,
  "best_score": -2.34,
  "expected_loss": 2.34,
  "best_config": {
    "d_model": 512,
    "num_layers": 6,
    "num_heads": 8,
    "max_seq_len": 1024,
    "learning_rate": 0.0001,
    "batch_size": 4,
    "num_epochs": 20,
    "device": "auto",
    "timesteps": 100
  },
  "target_achieved": false
}
```

### Global Options

All commands support:
- `--verbose, -v` - Enable verbose logging
- `--help` - Show help information
- `--version` - Show version information

### Tips and Best Practices

1. **Start with random search** to get a baseline before using advanced optimizers
2. **Use longer sequences** (`--max-seq-len 1024` or higher) for quality optimization
3. **Monitor GPU memory** when increasing batch sizes or model dimensions
4. **Save optimization results** before running training to avoid losing good configurations
5. **Use performance optimization** when targeting specific throughput requirements
6. **Test configurations** with small number of epochs before full training runs

### Troubleshooting

**Common Issues:**

1. **Import errors**: Make sure all dependencies are installed
2. **CUDA out of memory**: Reduce batch size or model dimensions
3. **Slow optimization**: Start with fewer trials and simpler strategies
4. **Poor results**: Increase the number of optimization trials or try different strategies

**Getting Help:**
```bash
# General help
python hermes.py --help

# Command-specific help
python hermes.py [command] --help
python hermes.py [command] [subcommand] --help

# Examples:
python hermes.py train --help
python hermes.py optimize quality --help
python hermes.py utils test --help
```