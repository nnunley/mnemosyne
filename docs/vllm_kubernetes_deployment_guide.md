# vLLM Kubernetes Deployment Guide

## Overview

This guide documents various options for deploying vLLM (Versatile Large Language Model) on Kubernetes, including operators, Helm charts, and community solutions.

## Deployment Options

### 1. vLLM Production Stack (Official)

The official vLLM Production Stack provides a reference implementation for K8s-native cluster-wide deployment with community-driven performance optimization.

**Repository**: https://github.com/vllm-project/production-stack

**Features**:
- Scale from single vLLM instance to distributed deployment
- Request router for optimal KV cache reuse
- Built-in observability with Prometheus + Grafana
- No application code changes needed for scaling

**Installation**:
```bash
# Clone repository
git clone https://github.com/vllm-project/production-stack.git
cd production-stack/

# Add Helm repository
helm repo add vllm https://vllm-project.github.io/production-stack

# Install with minimal configuration
helm install vllm vllm/vllm-stack -f tutorials/assets/values-01-minimal-example.yaml
```

### 2. KubeAI Operator (Recommended)

KubeAI is an AI Inference Operator for Kubernetes that supports vLLM among other ML frameworks. It's described as "The easiest way to serve ML models in production."

**Repository**: https://github.com/substratusai/kubeai

**Features**:
- Supports vLLM, Ollama, and other inference servers
- Intelligent scaling (scale from zero)
- Optimized routing
- Model caching
- Dynamic adapters for LoRA
- Built for LLMs, embeddings, and speech-to-text

**Key Benefits**:
- Simple deployment and management
- Automatic GPU scheduling
- Model lifecycle management
- Production-ready scaling

### 3. Direct Kubernetes Deployment

For simpler deployments, vLLM can be deployed directly using standard Kubernetes resources.

**Prerequisites**:
```bash
# Install NVIDIA GPU Operator
helm repo add nvidia https://helm.ngc.nvidia.com/nvidia
helm repo update
helm install --wait --generate-name \
  -n gpu-operator --create-namespace \
  nvidia/gpu-operator
```

**Basic Deployment Example**:
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-deployment
spec:
  replicas: 1
  selector:
    matchLabels:
      app: vllm
  template:
    metadata:
      labels:
        app: vllm
    spec:
      containers:
      - name: vllm
        image: vllm/vllm-openai:latest
        command: ["python", "-m", "vllm.entrypoints.openai.api_server"]
        args: ["--model", "meta-llama/Llama-2-7b-hf"]
        resources:
          limits:
            nvidia.com/gpu: 1
        ports:
        - containerPort: 8000
```

### 4. Ray Serve Integration

vLLM can be deployed with Ray Serve for distributed inference.

**Documentation**: https://docs.ray.io/en/latest/cluster/kubernetes/examples/vllm-rayservice.html

**Benefits**:
- Distributed model serving
- Automatic load balancing
- Integration with Ray ecosystem

## Prerequisites for All Deployments

1. **Kubernetes Cluster with GPU Support**
   - Kubernetes 1.26+ recommended
   - NVIDIA GPU nodes

2. **NVIDIA Kubernetes Device Plugin**
   - Repository: https://github.com/NVIDIA/k8s-device-plugin
   - Required for GPU scheduling

3. **Storage**
   - PersistentVolume for model storage
   - S3-compatible storage for larger deployments

## Architecture Components

### Core Components
- **Serving Engine**: vLLM engines running different LLMs
- **Request Router**: Directs requests based on routing keys/session IDs
- **Observability Stack**: Prometheus + Grafana for monitoring

### Optional Components
- **Model Registry**: For managing multiple models
- **Load Balancer**: For distributing requests
- **Cache Layer**: For optimizing inference

## Best Practices

1. **Resource Management**
   - Set appropriate GPU limits
   - Configure memory based on model size
   - Use node selectors for GPU nodes

2. **Scaling**
   - Start with single instance
   - Scale horizontally for throughput
   - Use HPA for automatic scaling

3. **Monitoring**
   - Enable Prometheus metrics
   - Monitor GPU utilization
   - Track request latency

4. **Security**
   - Use network policies
   - Enable RBAC
   - Secure model endpoints

## Community Projects

### vLLM MLOps
Repository: https://github.com/hadii-tech/vllm-mlops
- Performant LLM inferencing on Kubernetes
- MLOps best practices for vLLM

## Recent Updates (2025)

- **January 22, 2025**: vLLM Production Stack released
- **10x Performance**: Improved performance over basic deployments
- **Easy Management**: Simplified cluster management tools

## Integration with Existing Infrastructure

For our k3s cluster on workstation (<gpu-host>):

1. **GPU Support**: Already configured with 2x NVIDIA GPUs
2. **Namespaces**: Consider creating `vllm` namespace
3. **Storage**: Use existing SeaweedFS for model storage
4. **Monitoring**: Integrate with existing Prometheus/Grafana

## Recommended Approach

For our use case with the k3s cluster:

1. **Start with KubeAI**: Provides the easiest deployment path
2. **Alternative**: Use vLLM Production Stack for more control
3. **Integration**: Can work alongside existing Ray cluster for hybrid deployments

## References

- [vLLM Official Documentation](https://docs.vllm.ai/)
- [vLLM Production Stack](https://github.com/vllm-project/production-stack)
- [KubeAI Repository](https://github.com/substratusai/kubeai)
- [NVIDIA GPU Operator](https://github.com/NVIDIA/gpu-operator)
