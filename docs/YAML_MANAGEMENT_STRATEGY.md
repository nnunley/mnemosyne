# YAML Configuration Management Strategy

## Overview

The k8s/ directory contains 378 YAML files representing various experimental configurations, production deployments, and failed attempts. This document provides a clear strategy for managing these configurations.

## Configuration Categories

### 1. **WORKING & VERIFIED** ✅

These configurations have been tested and proven to work with specific results:

#### GPU Training (Critical Configurations)
- **`hybrid-titans-pma-simple.yaml`** - The HERO configuration that fixed GPU detection
  - Result: 65x speedup (84h → 1.3h)
  - Key: Added `runtimeClassName: nvidia`
  - Uses: RTX 3090 (24GB), synthetic data
  - Loss: 6.7-8.4 (high due to synthetic data)

- **`hybrid-titans-pma-rayjob.yaml`** - RayJob variant with autoscaling
  - Status: Working with GPU support
  - Purpose: Distributed training with Ray

- **`titans-memory-chunked-training.yaml`** - Production Titans config
  - Uses: /fast directory for caching
  - Features: Chunking for 2M+ token context

#### Stage-Based Training Pipeline
- **`stage1-synthetic-preconditioning.yaml`** - Initial synthetic training
- **`stage3-distributed-training-mlflow.yaml`** - Distributed with MLflow
- **`stage5-ttrl-production-mlflow.yaml`** - TTRL integration
- **`stage6-titans-memory-mlflow.yaml`** - Titans memory with MLflow
- **`stage7-perplexity-fix-final.yaml`** - Perplexity improvements

#### Infrastructure & Tools
- **`ray-cluster-simple.yaml`** - Basic Ray cluster setup
- **`mlflow-postgres-config.yaml`** - MLflow backend configuration
- **`scatter-gather-configmap.yaml`** - Scatter-gather architecture

### 2. **EXPERIMENTAL/FAILED** ❌

These represent failed attempts or experiments that didn't yield results:

#### Common Failure Patterns
- **`rayjob-*-fixed.yaml`** variants - Multiple attempts to fix issues
- **`bytedance-*-production.yaml`** series - Overengineered attempts
- **`*-optimized.yaml`** files - Premature optimization attempts
- Files with "test", "simple", "v2" suffixes - Iterative debugging

#### Why They Failed
1. Missing `runtimeClassName: nvidia` (most common)
2. Wrong image selection (nvcr.io requires auth)
3. Resource overallocation (CPU requests too high)
4. Complexity without validation

### 3. **TEMPLATES & BUILDING BLOCKS** 🏗️

Reusable configurations for common patterns:

- **`rayjob-minimal.yaml`** - Minimal RayJob template
- **`scatter-gather-configmap.yaml`** - Scatter-gather pattern
- **`build-shell.yaml`** - Container build template

## File Naming Convention

### Current (Chaotic) State
```
{feature}-{variant}-{status}.yaml
```
Examples:
- `bytedance-pma-production-fixed.yaml`
- `rayjob-titans-gpu-optimized.yaml`
- `stage7-perplexity-fix-mlflow.yaml`

### Proposed Convention
```
{status}/{feature}-{variant}.yaml
```
Where status is:
- `production/` - Verified working configs
- `experimental/` - Active experiments
- `archived/` - Failed/obsolete configs
- `templates/` - Reusable templates

## Decision Framework

### When to CREATE a New YAML

✅ **Create New When:**
1. Testing a fundamentally different approach (new architecture)
2. Creating a reusable template
3. Starting a new experimental feature
4. Documenting a working configuration

❌ **Don't Create When:**
1. Making minor parameter changes
2. Fixing bugs in existing configs
3. Adjusting resource allocations
4. Adding environment variables

### When to MODIFY Existing YAML

✅ **Modify When:**
1. Fixing bugs in a working configuration
2. Updating resource requirements based on testing
3. Adding proven improvements (like GPU fix)
4. Updating to newer versions

❌ **Don't Modify When:**
1. The config is in "production/" (copy first)
2. Making experimental changes to working configs
3. Testing unproven theories

### When to ARCHIVE

🗄️ **Archive When:**
1. Configuration repeatedly fails
2. Approach is superseded by better method
3. Dependencies are no longer available
4. No successful results after 3+ attempts

## Cleanup Plan

### Phase 1: Identify & Categorize (Immediate)
```bash
# Create directory structure
mkdir -p k8s/{production,experimental,archived,templates}

# Move verified working configs
mv hybrid-titans-pma-simple.yaml production/
mv titans-memory-chunked-training.yaml production/
# ... etc
```

### Phase 2: Archive Failed Experiments
```bash
# Move clearly failed attempts
mv *-fixed-fixed-final.yaml archived/
mv *-test-*.yaml archived/
mv *-old*.yaml archived/
```

### Phase 3: Document Success Metrics
For each production config, create a companion `.results` file:
```yaml
# hybrid-titans-pma-simple.results
training_time: 1.3h
gpu_speedup: 65x
loss_range: 6.7-8.4
gpu_utilization: 95%
memory_usage: 12GB
date_verified: 2024-07-23
```

## Research Tie-ins

### Successful Experiments to Paper Sections

1. **Titans Memory Implementation** → "Surprise-based Memory Storage"
   - File: `titans-memory-chunked-training.yaml`
   - Result: 100% memory utilization achieved
   - Paper: Section 3.2 Memory Architecture

2. **ByteDance PMA Integration** → "Temporal Checkpoint Averaging"
   - File: `hybrid-titans-pma-simple.yaml`
   - Result: Successful integration, needs real data validation
   - Paper: Section 4.1 Pre-trained Model Average

3. **TTRL Implementation** → "Trust Region Learning"
   - Files: `stage5-ttrl-production-mlflow.yaml`
   - Result: Pending full evaluation
   - Paper: Section 4.3 Optimization Techniques

## Quick Reference Card

### 🚀 Start Here (Working Configs)
```bash
# GPU Training with Titans + PMA
kubectl apply -f k8s/hybrid-titans-pma-simple.yaml

# Distributed Training with Ray
kubectl apply -f k8s/hybrid-titans-pma-rayjob.yaml

# Production Titans with Real Data (TODO)
kubectl apply -f k8s/production/titans-real-data.yaml
```

### 🔧 Common Fixes
```yaml
# GPU Not Detected? Add this:
spec:
  template:
    spec:
      runtimeClassName: nvidia  # CRITICAL!

# Resource Issues? Use these limits:
resources:
  requests:
    cpu: "1"      # Keep low!
    memory: "12Gi"
    nvidia.com/gpu: 1
```

### 📊 Verification Commands
```bash
# Check GPU allocation
kubectl exec -it <pod> -- python -c "import torch; print(torch.cuda.is_available())"

# Monitor training
kubectl logs -f <pod> | grep -E "(Loss:|ETA:|GPU)"

# Check MLflow
curl http://<gpu-host>:30500/api/2.0/mlflow/experiments/list
```

## Maintenance Guidelines

1. **Weekly Review**: Archive configs older than 30 days with no success
2. **Success Documentation**: Any config that completes training gets a .results file
3. **Template Updates**: Update templates when patterns emerge
4. **Version Control**: Tag working configs with git tags

## Migration Timeline

- **Week 1**: Move all verified configs to production/
- **Week 2**: Archive obvious failures
- **Week 3**: Categorize remaining experimental configs
- **Week 4**: Implement naming convention for new configs
