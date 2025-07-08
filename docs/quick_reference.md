# Mercury-SEDD Quick Reference Guide

## Essential Commands

### Environment Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Start Ray cluster
ray start --head  # On Mac
ray start --address='mac.local:6379' --num-gpus=2  # On Linux workstation
```

### Training Commands
```bash
# Local training (small experiments)
python train.py --config configs/small_model.yaml --loss score_entropy

# Distributed training
ray submit cluster.yaml train.py --num-gpus=2 --batch-size=64

# Hyperparameter optimization
python optimize.py --preset quality --num-samples=20
```

### Testing Commands
```bash
# Run all tests
pytest tests/ -v

# Run specific test categories
pytest tests/unit -v          # Unit tests
pytest tests/integration -v   # Integration tests
pytest tests/performance -v   # Performance tests

# Memory profiling
python -m pytest tests/performance/test_memory_usage.py -v --memprof
```

### Generation Commands
```bash
# Standard generation
python generate.py --model checkpoints/best.pt --prompt "def fibonacci"

# Infilling
python generate.py --model checkpoints/best.pt --mode infill --mask "The [MASK] of France is [MASK]"

# Parallel generation
python generate.py --model checkpoints/best.pt --mode parallel --length 512
```

## Key Configuration Parameters

### Model Configuration
```python
config = {
    "hidden_size": 512,
    "num_layers": 8,
    "num_heads": 8,
    "vocab_size": 32000,
    "max_seq_len": 512,
    "dropout": 0.1
}
```

### Training Configuration
```python
train_config = {
    "batch_size": 8,  # M2: 8, GPU: 32-64
    "learning_rate": 1e-4,
    "num_epochs": 100,
    "gradient_accumulation_steps": 4,  # Effective batch = 32
    "loss_type": "score_entropy",  # or "cross_entropy"
    "schedule_type": "absorb",  # or "uniform"
}
```

### Optimization Presets
```python
# Quality preset (best perplexity)
quality_preset = {
    "lr": tune.loguniform(1e-5, 1e-3),
    "batch_size": tune.choice([16, 32, 64]),
    "schedule_type": tune.choice(["uniform", "absorb"]),
    "num_heads": tune.choice([8, 12, 16])
}

# Speed preset (fastest generation)
speed_preset = {
    "sampling_steps": tune.choice([25, 50, 75]),
    "tau": tune.uniform(0.3, 0.7),
    "parallel_decode": True
}
```

## Key Code Locations

### Models
- `src/models/mercury.py` - Main model class
- `src/models/diffusion.py` - Transition matrices
- `src/models/losses.py` - Score entropy loss

### Training
- `src/training/trainer.py` - Distributed training
- `src/training/dataset.py` - Data loading
- `src/optimization/` - Hyperparameter tuning

### Inference
- `src/inference/sampler.py` - Tweedie sampling
- `src/inference/infilling.py` - Conditional generation
- `src/inference/serve.py` - Model serving

### Configuration
- `configs/` - Model and training configs
- `ray_config/cluster.yaml` - Ray cluster setup

## Performance Targets

| Metric | M2 Mac | GPU Workstation | Target |
|--------|---------|-----------------|---------|
| Training Speed | 50 tok/s | 200 tok/s | ✓ |
| Generation Speed | 100 tok/s | 500 tok/s | ✓ |
| Memory Usage | < 8GB | < 32GB | ✓ |
| Batch Size | 8 | 64 | ✓ |
| Perplexity Reduction | 25% | 50% | → |

## Common Issues & Solutions

### Out of Memory
```python
# Reduce batch size
config["batch_size"] = 4

# Enable gradient accumulation
config["gradient_accumulation_steps"] = 8

# Use mixed precision
config["mixed_precision"] = True
```

### Training Instability
```python
# Reduce learning rate
config["learning_rate"] = 5e-5

# Enable gradient clipping
config["gradient_clip_val"] = 1.0

# Warm up score entropy weight
config["score_entropy_warmup"] = 1000
```

### Slow Generation
```python
# Reduce sampling steps
sampler.num_steps = 50  # Instead of 500

# Enable parallel decoding
config["parallel_decode"] = True

# Use τ-leaping
config["tau"] = 0.5
```

## Mathematical Formulas

### Transition Matrices
```
Q_uniform[i,j] = 1/(N-1) if i≠j else -1
Q_absorb[i,j] = -1 if i=j<N else 1 if j=N else 0
```

### Score Entropy Loss
```
L_DSE = E[∑_y w_xy * K(s_θ(x)_y / (p(y|x_0)/p(x|x_0)))]
where K(a) = a(log(a) - 1)
```

### Tweedie Sampling
```
P(x_{t-Δt} = y | x_t) ∝ exp(σ_Δt Q)_{x_t,y} * s_θ(x_t)_y
```

## Monitoring Dashboard

Access Ray dashboard: `http://mac.local:8265`

Key metrics to monitor:
- GPU utilization (target: >80%)
- Memory usage (stay under limits)
- Loss convergence (should decrease smoothly)
- Tokens per second (meet targets above)
- Gradient norms (should stay < 10)

## Development Workflow

1. **Make changes** following TDD:
   ```bash
   # Write test first
   pytest tests/unit/test_new_feature.py::test_specific -v

   # Implement feature
   # Run test again until green
   ```

2. **Run quality checks**:
   ```bash
   # Linting
   black src/ tests/
   ruff check src/

   # Type checking
   mypy src/
   ```

3. **Performance validation**:
   ```bash
   python scripts/check_performance_regression.py
   ```

4. **Commit changes**:
   ```bash
   git add -A
   git commit -m "feat: implement score entropy loss"
   ```

## Emergency Procedures

### Rollback Changes
```bash
# Feature flags in code
if config.get("use_score_entropy", False):
    loss = ScoreEntropyLoss()
else:
    loss = CrossEntropyLoss()

# Git rollback
git checkout <last-stable-tag>
```

### Debug Training Issues
```python
# Enable debug logging
import logging
logging.basicConfig(level=logging.DEBUG)

# Add checkpoints
trainer.enable_checkpointing = True
trainer.checkpoint_frequency = 1

# Profile specific step
with torch.profiler.profile() as prof:
    loss = model.train_step(batch)
print(prof.key_averages())
```

### Recovery from Failures
```bash
# Resume from checkpoint
python train.py --resume checkpoints/latest.pt

# Ray cluster recovery
ray stop
ray start --head
```

---

Keep this guide handy during development. Update it as you discover new patterns or solutions.
