# Kubernetes Configurations Directory

## ✅ ORGANIZED! Directory has been cleaned up

This directory previously contained 360+ experimental YAML files in a flat structure. It has now been organized into logical subdirectories.

## ✅ VERIFIED WORKING CONFIGURATIONS

### Directory Structure
```
k8s/
├── production/      # ✅ Verified working configs
├── stages/          # 📈 Core 10-stage training pipeline
├── experimental/    # 🧪 Experimental configs (352 files)
├── templates/       # 📝 Reusable templates
└── archived/        # 🗄️ Failed/obsolete configs
```

### GPU Training (CRITICAL)
```bash
# The configuration that fixed GPU detection and achieved 65x speedup
kubectl apply -f production/hybrid-titans-pma-simple.yaml

# Why it works:
# 1. Has runtimeClassName: nvidia (CRITICAL for GPU)
# 2. Uses correct image: rayproject/ray:2.47.1-py311-gpu
# 3. Reasonable resource requests (1 CPU, 12Gi memory)
# 4. Includes PyTorch installation in startup
```

### Production Configurations (in production/)
- `titans-memory-chunked-training.yaml` - Production Titans with chunking
- `mlflow-postgres-config.yaml` - MLflow tracking setup
- `scatter-gather-configmap.yaml` - Distributed training pattern
- `ray-cluster-simple.yaml` - Basic Ray cluster

### Stage Pipeline (in stages/)
Complete 10-stage training pipeline:
- `stage1-synthetic-preconditioning.yaml` - Initial training ✅
- `stage2-real-data-training.yaml` - Original (uses fake data) ⚠️
- `stage2-real-data-fixed.yaml` - FIXED with WikiText-103! ✅
- `stage2-real-data-test.yaml` - Quick validation test ✅
- `stage3-distributed-training-mlflow.yaml` - Distributed phase ✅
- `stage4-mercury-generation.yaml` - Fast generation ⏳
- `stage5-ttrl-production-mlflow.yaml` - TTRL integration ✅
- `stage6-titans-memory-mlflow.yaml` - Memory model ✅
- `stage7-perplexity-fix-final.yaml` - Quality improvements ✅
- `stage8-titans-moe-integration.yaml` - MoE integration ⏳
- `stage9-llada-titans-bidirectional.yaml` - Bidirectional ⏳
- `stage10-ttrl-safe-overfitting-prevention.yaml` - Robustness ⏳

## ❌ COMMON FAILURES TO AVOID

1. **Missing GPU Runtime**
   ```yaml
   # BAD - GPU won't be detected
   spec:
     template:
       spec:
         containers: ...

   # GOOD - GPU will work
   spec:
     template:
       spec:
         runtimeClassName: nvidia  # THIS IS CRITICAL!
         containers: ...
   ```

2. **Wrong Images**
   ```yaml
   # BAD - Requires authentication
   image: nvcr.io/nvidia/pytorch:23.10-py3

   # GOOD - Works out of the box
   image: rayproject/ray:2.47.1-py311-gpu
   ```

3. **Resource Overallocation**
   ```yaml
   # BAD - Cluster only has 16 CPUs
   cpu: "8"

   # GOOD - Conservative allocation
   cpu: "1"
   ```

## 📁 FILE ORGANIZATION CHAOS

Current naming is inconsistent. Files ending in these patterns are usually failed attempts:
- `*-fixed-fixed-final.yaml`
- `*-optimized-v2.yaml`
- `*-test-simple.yaml`
- `*-working-actually.yaml`

## 🎯 QUICK START

For new experiments, start with these templates:

### GPU Job Template
```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: my-gpu-job
  namespace: ray-cluster
spec:
  template:
    spec:
      runtimeClassName: nvidia  # DON'T FORGET THIS!
      restartPolicy: Never
      containers:
      - name: trainer
        image: rayproject/ray:2.47.1-py311-gpu
        command: ["python", "/path/to/script.py"]
        resources:
          requests:
            nvidia.com/gpu: 1
            cpu: "1"
            memory: "12Gi"
```

### RayJob Template
```yaml
apiVersion: ray.io/v1
kind: RayJob
metadata:
  name: my-rayjob
  namespace: ray-cluster
spec:
  entrypoint: python train.py
  rayClusterSpec:
    rayVersion: '2.47.1'
    # ... see rayjob-minimal.yaml for full template
```

## 📊 Success Metrics

| Configuration | Result | GPU Speedup | Notes |
|--------------|--------|-------------|-------|
| hybrid-titans-pma-simple.yaml | ✅ Working | 65x | Fixed GPU detection issue |
| titans-memory-chunked-training.yaml | ✅ Working | N/A | Uses /fast directory |
| stage7-perplexity-fix-final.yaml | ✅ Working | N/A | Improved perplexity |
| bytedance-pma-production-*.yaml | ❌ Failed | N/A | Overengineered |
| rayjob-*-optimized.yaml | ❌ Failed | N/A | Premature optimization |

## 🔍 Finding What Works

```bash
# Find configs that mention the critical GPU runtime
grep -l "runtimeClassName: nvidia" *.yaml

# Find configs with reasonable CPU requests
grep -A2 -B2 "cpu: \"[1-2]\"" *.yaml

# Find recent successful deployments
kubectl get pods -n ray-cluster --sort-by=.metadata.creationTimestamp
```

## 📝 See Also

- [YAML Management Strategy](../docs/YAML_MANAGEMENT_STRATEGY.md) - Detailed cleanup plan
- [Training Findings](../docs/TRAINING_FINDINGS.md) - What we learned
- [CLAUDE.md](../CLAUDE.md) - Main project reference
