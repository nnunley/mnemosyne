# GPU Resource Management & KubeRay Autoscaler

## Issue: GPU Resource Exhaustion

**Problem**: Multiple pods stuck in `Pending` state with error:
```
0/1 nodes are available: 1 Insufficient nvidia.com/gpu
```

**Root Cause**: Ray cluster was consuming both available GPUs but only using 1 worker replica.

## Node Configuration
- **Hardware**: 2x NVIDIA GPUs (RTX 4070 Ti + RTX 3090)
- **K8s Resources**: `nvidia.com/gpu: 2` (total available)
- **Node**: `ndn-master` (single-node k3s cluster)

## Investigation Process

### 1. Check Node Resource Allocation
```bash
kubectl describe node ndn-master | grep -A20 "Allocated resources"
# Showed: nvidia.com/gpu: 2 (fully allocated)
```

### 2. Find GPU-Consuming Pods
```bash
kubectl get pods -A -o wide | grep -E "nvidia\.com/gpu"
# Found: sedd-ray-cluster-deps-worker-gpu-workers-vd84t (using 1 GPU)
```

### 3. Examine Ray Cluster Configuration
```bash
kubectl get raycluster -n ray-cluster
# Showed: DESIRED WORKERS: 1, GPUS: 1 (but node has 2 GPUs!)
```

## Ray Cluster GPU Configuration Issues

### Problem 1: Under-utilized GPU Resources
- Ray cluster configured for `maxReplicas: 2` but `replicas: 1`
- Only 1 GPU worker running despite 2 GPUs available
- Each worker requests `nvidia.com/gpu: 1`

### Problem 2: KubeRay Autoscaler Behavior
- Autoscaler wasn't scaling up to use second GPU
- `idleTimeoutSeconds: 300` may have been too aggressive
- Manual scaling attempts failed due to template validation errors

## Resolution Strategy

### Immediate Fix: Delete Ray Cluster
```bash
kubectl delete raycluster sedd-ray-cluster-deps -n ray-cluster
```

**Result**: Freed both GPUs immediately, allowing pending pods to schedule

### Verification
```bash
kubectl describe node ndn-master | grep "nvidia.com/gpu"
# After deletion: nvidia.com/gpu: 2 (available)
```

## GPU Resource Management Best Practices

### 1. Monitor GPU Allocation
```bash
# Check total GPU allocation
kubectl describe node ndn-master | grep -A20 "Allocated resources"

# Find GPU-consuming pods
kubectl get pods -A -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.spec.containers[*].resources.requests.nvidia\.com/gpu}{"\n"}{end}' | grep -v '^[[:space:]]*$'
```

### 2. Ray Cluster GPU Configuration
```yaml
# Optimal configuration for 2-GPU node
workerGroupSpecs:
- groupName: gpu-workers
  replicas: 2          # Use both GPUs
  maxReplicas: 2
  minReplicas: 1       # Scale down to 1 when idle
  template:
    spec:
      containers:
      - resources:
          requests:
            nvidia.com/gpu: 1  # 1 GPU per worker
          limits:
            nvidia.com/gpu: 1
      runtimeClassName: nvidia
```

### 3. Autoscaler Configuration
```yaml
autoscalerOptions:
  idleTimeoutSeconds: 600    # Longer timeout for expensive GPU resources
  upscalingSpeed: 1.0        # Quick scale-up for GPU demand
  downscalingSpeed: 0.1      # Slow scale-down to avoid thrashing
```

## Resource Allocation Strategy

### GPU-Intensive Workloads
- **vLLM Server**: 1 GPU (RTX 3090 - 24GB VRAM)
- **Memory Consolidation**: 1 GPU (RTX 4070 Ti - 12GB VRAM)
- **Ray Workers**: Auto-scale 1-2 GPUs based on demand

### Resource Requests Guidelines
```yaml
# For 12GB models (RTX 4070 Ti)
resources:
  requests:
    nvidia.com/gpu: 1
    memory: "8Gi"      # Conservative, GPU has 12GB VRAM
    cpu: "2"

# For 24GB models (RTX 3090)
resources:
  requests:
    nvidia.com/gpu: 1
    memory: "16Gi"     # More generous, GPU has 24GB VRAM
    cpu: "4"
```

## Troubleshooting Checklist

### GPU Not Available
1. Check node GPU capacity: `kubectl describe node ndn-master`
2. Find consuming pods: `kubectl get pods -A --field-selector=status.phase=Running`
3. Check resource requests: `kubectl describe pod <pod-name>`

### Pods Stuck Pending
1. Check events: `kubectl describe pod <pod-name>`
2. Look for "Insufficient nvidia.com/gpu" message
3. Identify and scale down/delete unnecessary GPU workloads

### Ray Cluster Issues
1. Check cluster status: `kubectl get raycluster -A`
2. Verify worker count: `kubectl describe raycluster <name>`
3. Monitor autoscaler logs: `kubectl logs -n kuberay-system <operator-pod>`

## Lessons Learned

1. **Resource Monitoring**: Always check GPU allocation before deploying new workloads
2. **Ray Autoscaling**: Default autoscaler settings may not match GPU resource patterns
3. **Manual Scaling**: Ray cluster manual scaling can fail due to template validation
4. **Deletion Strategy**: Sometimes deleting and recreating is faster than patching
5. **GPU Persistence**: GPU allocations persist even when pods are unhealthy

## Future Improvements

1. **Resource Quotas**: Implement namespace-level GPU quotas
2. **Priority Classes**: Use priority classes for critical vs. experimental workloads
3. **Monitoring**: Add Prometheus alerts for GPU resource exhaustion
4. **Automation**: Script for graceful Ray cluster scaling operations
