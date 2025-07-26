# Diffusion Model Project Index - January 2025

## 📋 Project Overview

**Mercury-SEDD Diffusion Model**: A state-of-the-art implementation combining Mercury's ultra-fast parallel generation with SEDD's score entropy loss for high-quality language modeling.

### Current Status
- **Phase**: SmolLM-SEDD Brain Transplant Demo (2-week sprint)
- **Progress**: Day 3-4 - Advanced diffusion loop with ByteDance PMA
- **Infrastructure**: k3s cluster with 2x NVIDIA GPUs (RTX 4070 Ti + RTX 3090)

## 🏗️ Project Structure

### Core Components

```
diffusion_model/
├── src/                    # Core implementation
│   ├── models/            # Model architectures
│   ├── training/          # Training infrastructure
│   ├── generation/        # Generation interfaces
│   ├── config/           # Configuration management
│   └── optimization/      # Optimization strategies
├── scripts/               # Training & utility scripts
├── k8s/                   # Kubernetes deployments
├── docs/                  # Documentation
└── models/                # Model implementations
```

## 🚀 Key Implementations

### 1. Core Models (✅ Implemented)

#### SEDD Family
- **SEDDModel** - Main model with HuggingFace integration
- **RefactoredSEDDModel** - Improved modular version
- **SmolLMSEDD** - Brain transplant from SmolLM ⭐ NEW
- **AdvancedSmolLMSEDD** - With ByteDance PMA & adaptive scheduling ⭐ NEW

#### Mercury Family
- **MercuryModel** - Base parallel generation
- **MercuryParallelDecoder** - Parallel decoding architecture
- **OptimizedMercuryGenerator** - Production-optimized version

#### Memory Systems
- **TitansMemoryBank** - Surprise-based memory with chunking
- **MnemosyneModel** - Advanced memory-augmented architecture
- **HierarchicalTitansMemory** - Multi-level memory hierarchy

### 2. Training Infrastructure (✅ Implemented)

#### Schedulers
- **AdaptiveTrainingScheduler** - Dynamic LR based on perplexity
- **AdaptiveStepSizeScheduler** - Diffusion step size adaptation
- **MnemosyneTrainingSchedule** - Memory-aware training

#### Advanced Features
- **ByteDance PMA** - Pre-trained Model Averaging
- **Early Exit** - Perplexity-based training termination
- **Progressive Weight Averaging** - Model checkpoint merging

### 3. Future Components (🚧 From TIM Design)

#### Not Yet Implemented
- **Hierarchical Diffusion** - Multi-level abstraction generation
- **Selective Denoising** - Intelligent noise reduction
- **Infinite Generation** - Unlimited sequence length
- **Parallel Branches** - Independent generation paths

## 📁 Key Files & Locations

### Current Sprint Files
```
models/
├── smollm_sedd.py              # Basic brain transplant
└── smollm_sedd_advanced.py     # Advanced with PMA & scheduling

k8s/inference/
├── smollm-sedd-basic.yaml      # Basic deployment
└── smollm-sedd-advanced-demo.yaml  # Advanced features demo
```

### Documentation
```
docs/
├── FOCUSED_ROADMAP.md          # 2-week sprint plan
├── SMOLLM_SEDD_INTEGRATION_PLAN.md
├── TOKENIZER_ADAPTATION_STRATEGY.md
├── PROGRESSIVE_KNOWLEDGE_DISTILLATION.md
└── design/
    ├── TIM_DIFFUSION_INNOVATIONS.md
    └── TIM_DISTILLATION_SYNTHESIS.md
```

### Training Scripts
```
scripts/
├── train_adaptive.py           # Adaptive scheduling implementation
├── advanced_pwa_coordinator.py # PWA coordination
└── bytedance_pma_*.py         # ByteDance PMA variants
```

## 🎯 Current Focus (2-Week Sprint)

### Week 1 Progress
- ✅ **Day 1-2**: SmolLM wrapper created and tested
- 🔄 **Day 3-4**: Advanced diffusion loop with:
  - Adaptive noise scheduling
  - ByteDance PMA checkpoint merging
  - Early exit monitoring
  - Enhanced architecture

### Week 2 Plan
- **Day 5-7**: Training loop with MLflow tracking
- **Day 8-10**: Text generation interface
- **Day 11-12**: Web UI demo
- **Day 13-14**: Polish and presentation

## 🛠️ Quick Commands

### Deployment
```bash
# Set environment
export KUBECONFIG=/home/user/.kube/k3s-workstation-config

# Deploy advanced demo
kubectl apply -f k8s/inference/smollm-sedd-advanced-demo.yaml

# Check status
kubectl get pods -n ray-cluster
kubectl logs -f <pod-name> -n ray-cluster
```

### Local Development
```bash
# Test basic model
python models/smollm_sedd.py

# Test advanced model
python models/smollm_sedd_advanced.py
```

## 📊 Resource Management

### GPU Allocation
- **RTX 4070 Ti** (GPU 0): 12GB VRAM
- **RTX 3090** (GPU 1): 24GB VRAM
- **Critical**: Always use `runtimeClassName: nvidia`

### Storage
- **/fast**: High-speed local storage (1.3TB available)
- **Cache**: HuggingFace models at `/fast/huggingface`

## 🔗 Related Projects

### Infrastructure
- **Ray Cluster**: Distributed training
- **MLflow**: Experiment tracking
- **Grafana**: System monitoring
- **ArgoCD**: GitOps deployment

### Research Papers
- Mercury: Ultra-fast parallel generation
- SEDD: Score entropy discrete diffusion
- SmolLM: Efficient language models
- ByteDance PMA: Model averaging techniques
- TIM: Thread Inference Model (future work)

## 📈 Performance Targets

### Current Achievement
- **Model Size**: 136M parameters (134M frozen, 1.6M trainable)
- **Training**: Loss ~1.35 on initial tests
- **Features**: Adaptive scheduling, PMA merging, early exit

### Goals
- **Perplexity**: <15 (SmolLM-level quality)
- **Generation**: 100+ tokens/sec
- **Training**: Stable convergence with PMA

## 🚨 Important Notes

### Scope Management
- **IN SCOPE**: SmolLM brain transplant, basic diffusion, web demo
- **OUT OF SCOPE**: Hierarchical diffusion, custom tokenizers, TIM integration
- **REMINDER**: Avoid feature creep - focus on working demo!

### Known Issues
- vLLM server health check failures (deprioritized)
- SeaweedFS not mounting properly (use /fast instead)
- CPU resource limits (clean up completed jobs)

---

*Last Updated: January 2025*
*Focus: SmolLM-SEDD Brain Transplant Demo*
