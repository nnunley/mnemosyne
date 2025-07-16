# Diffusion Model Project

## Important Environment Settings

```bash
# Always use this for kubectl commands
export KUBECONFIG=~/.kube/k3s-workstation-config

# Or set directly in commands:
kubectl --kubeconfig=~/.kube/k3s-workstation-config get nodes
```

## Kubernetes Cluster Access

- **Cluster**: k3s on Linux workstation (<gpu-host>)
- **Config File**: `~/.kube/k3s-workstation-config`
- **Node Name**: `ndn-master` (Ready, control-plane/master)
- **GPUs**: 2x NVIDIA GPUs (RTX 4070 Ti + RTX 3090)
- **Available Namespaces**:
  - `ray-cluster` - For Ray distributed training
  - `mlflow` - MLflow tracking server
  - `aim-tracking` - Aim experiment tracking
  - `seaweedfs` - S3-compatible storage
  - `monitoring` - Prometheus/Grafana
  - `builds` - Kaniko build system
  - `kuberay-system` - KubeRay operator

## Project Overview

This project implements a state-of-the-art diffusion-based language model combining:
- **Mercury**: Ultra-fast parallel token generation (1000+ tokens/sec)
- **SEDD**: Score entropy loss for GPT-2 level quality
- **Ray**: Distributed training across Mac M2 + Linux GPU workstation

Expected outcome: 25-75% perplexity reduction with 100-500+ tokens/sec generation speed.

## Research Papers

### 1. Mercury: Ultra-Fast Language Models Based on Diffusion
- **File**: `docs/Mercury_Ultra-Fast_Language_Models_Based_on_Diffusion.pdf`
- **Markdown**: `docs/Mercury_Ultra-Fast_Language_Models_Based_on_Diffusion.md`
- **Authors**: Samar Khanna, Siddhant Kharbanda, Shufan Li, Harshit Varma, Eric Wang, Sawyer Birnbaum, Ziyang Luo, Yanis Miraoui, Akash Palrecha, Stefano Ermon, Aditya Grover, Volodymyr Kuleshov
- **Organization**: Inception Labs
- **ArXiv**: arXiv:2506.17298v1
- **Key Contributions**:
  - Parallel token generation architecture
  - 1000+ tokens/sec on H100 GPUs
  - Coarse-to-fine generation approach

### 2. Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution
- **File**: `docs/Discrete_Diffusion_Modeling_by_Estimating_the_Ratios_of_the_Data_Distribution.pdf`
- **Markdown**: `docs/Discrete_Diffusion_Modeling_by_Estimating_the_Ratios_of_the_Data_Distribution.md`
- **Authors**: Aaron Lou, Chenlin Meng, Stefano Ermon
- **Organization**: Stanford University, Pika Labs
- **ArXiv**: arXiv:2310.16834v3
- **URL**: https://arxiv.org/abs/2310.16834
- **Code**: https://github.com/louaaron/Score-Entropy-Discrete-Diffusion
- **Key Contributions**:
  - Score entropy loss for discrete diffusion
  - Discrete Tweedie's theorem for optimal sampling
  - Beats GPT-2 on perplexity benchmarks
  - Arbitrary position infilling without special training

### 3. LLaDA: Large Language Diffusion Models
- **Markdown**: `docs/LLaDA_Large_Language_Diffusion_Models.md`
- **Authors**: Fengqi Zhu, Zebin You, Xiaolu Zhang, Jingyang Ou, Jun Hu, Jun Zhou, Yankai Lin, Ji-Rong Wen, Chongxuan Li
- **ArXiv**: arXiv:2502.09992
- **URL**: https://arxiv.org/abs/2502.09992
- **Project Page**: https://ml-gsai.github.io/LLaDA-demo/
- **Key Contributions**:
  - 8B parameter masked diffusion language model trained from scratch
  - Breaks the "reversal curse" that plagues autoregressive models
  - Competitive with LLaMA3 8B on in-context learning tasks
  - Parallel token generation with bidirectional dependencies

### 4. Titans: Learning to Memorize at Test Time
- **Markdown**: `docs/Titans_Learning_to_Memorize_at_Test_Time.md`
- **Authors**: Ali Behrouz, Michele Santacatterina, Ramin Zabih
- **ArXiv**: arXiv:2501.00663
- **URL**: https://arxiv.org/abs/2501.00663
- **Key Contributions**:
  - Neural long-term memory that learns during test time
  - Handles 2M+ token context windows efficiently
  - Surprise-based memory storage mechanism
  - Outperforms Transformers and modern RNNs on long-context tasks

### 5. Improving Rule-based Reasoning in LLMs using Neurosymbolic Representations
- **Markdown**: `docs/Improving_Rule-based_Reasoning_in_LLMs_using_Neurosymbolic_Representations.md`
- **Authors**: Varun Dhanraj, Chris Eliasmith
- **Organization**: University of Waterloo
- **ArXiv**: arXiv:2502.01657
- **URL**: https://arxiv.org/abs/2502.01657
- **Key Contributions**:
  - Neurosymbolic method for improving LLM reasoning
  - 88.6% lower cross-entropy loss, 15.4× more problems solved
  - Hidden state encoding to specialized vector space
  - Enhanced efficiency, reliability, and interpretability

### 6. DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model
- **Markdown**: `docs/DeepSeek-V2_A_Strong_Economical_and_Efficient_Mixture-of-Experts_Language_Model.md`
- **Authors**: DeepSeek-AI
- **Organization**: DeepSeek
- **ArXiv**: arXiv:2405.04434
- **URL**: https://arxiv.org/abs/2405.04434
- **Key Contributions**:
  - 236B parameters with only 21B activated per token
  - Multi-head Latent Attention (MLA) for 93.3% smaller KV cache
  - 42.5% reduced training costs, 5.76× higher throughput
  - 128K context length with efficient memory usage

### 7. Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach
- **Markdown**: `docs/Scaling_up_Test-Time_Compute_with_Latent_Reasoning.md`
- **Authors**: Jonas Geiping, Sean McLeish, Neel Jain, John Kirchenbauer, and 5 others
- **ArXiv**: arXiv:2502.05171
- **URL**: https://arxiv.org/abs/2502.05171
- **Key Contributions**:
  - Scales test-time computation via latent space reasoning
  - Recurrent blocks that unroll to arbitrary depth at test-time
  - No token expansion or specialized training data required
  - 3.5B model achieves 50B model performance through depth scaling

### 8. SmolLM3: Multi-Stage Training and Architectural Innovations
- **Blog Post**: https://huggingface.co/blog/smollm3
- **Markdown**: `docs/SMOLLM3_TRAINING_INSIGHTS.md`
- **Key Contributions**:
  - 3-stage training pipeline with progressive data refinement
  - Grouped Query Attention (GQA) for memory efficiency
  - Synthetic data generation for specialized capabilities
  - Context length extension mid-training
  - Model merging to combine checkpoint strengths
- **Relevance**: Direct application to Mercury-SEDD training pipeline

## Development Plan

### Integration Strategy
- **Plan**: `docs/mercury_sedd_integration_plan.md`
- **Technical Notes**: `docs/mercury_sedd_technical_notes.md`
- **Design Document**: `docs/design_document.md`
- **Ray Setup**: `docs/ray_distributed_setup.md`

### Implementation Phases
1. **Phase 0**: Ray cluster setup (0.5 weeks)
2. **Phase 1**: Discrete transition matrices (1 week)
3. **Phase 2**: Score entropy loss (1 week)
4. **Phase 3**: Tweedie sampling (1 week)
5. **Phase 4**: Infilling & scaling (1 week)

## Available Documentation

### Core Libraries (in aidocs/)

#### Ray Documentation (Downloaded)
- `aidocs/ray_core_basics.md` - Tasks, actors, and parallel execution
- `aidocs/ray_train_overview.md` - Distributed training concepts
- `aidocs/ray_train_pytorch.md` - PyTorch integration guide
- `aidocs/ray_train_fashion_mnist_example.md` - Complete training example
- `aidocs/ray_train_checkpoints.md` - Checkpointing and fault tolerance
- `aidocs/ray_tune_overview.md` - Hyperparameter optimization
- `aidocs/ray_tune_pytorch_example.md` - CIFAR-10 tuning example
- `aidocs/ray_serve_overview.md` - Model deployment and serving

#### To Download
- **PyTorch**: Deep learning framework
- **Transformers**: Model architectures
- **NumPy/SciPy**: Numerical computing

### Project Documentation
- `docs/design_document.md` - Overall architecture and plan
- `docs/mercury_sedd_integration_plan.md` - Detailed integration roadmap
- `docs/mercury_sedd_technical_notes.md` - Implementation formulas and tips
- `docs/ray_distributed_setup.md` - Multi-node training setup
- `docs/DRY_IMPROVEMENTS.md` - Code quality guidelines

## Hardware Configuration

### Development (Mac M2)
- 8 CPU cores, 16GB RAM
- Head node for Ray cluster
- Light training and testing

### Training (Linux Workstation)
- 16 CPU cores, 2 GPUs, 64GB RAM
- Heavy distributed training
- Multi-GPU experiments

## Quick Commands

```bash
# Deploy Ray cluster with KubeRay best practices (WORKING ✅)
kubectl apply -f k8s/raycluster-official.yaml

# Test Ray cluster connectivity
ray job submit --address http://<gpu-host>:31265 -- echo "Hello Ray"

# Access Ray dashboard
open http://<gpu-host>:31265

# Deploy full Phase 1 architecture fixes
./scripts/apply-phase1-fixes.sh

# Setup networking (auto-detects Ray services)
python scripts/setup_networking.py

# Train with Titans + networking
python scripts/train_titans.py --config configs/mnemosyne_balanced.yaml

# Generate with Tweedie sampling
python generate.py --sampling=tweedie --steps=100

# Cleanup Ray cluster
kubectl delete raycluster sedd-ray-cluster -n ray-cluster
```

## Performance Targets

- **Perplexity**: 25-75% reduction vs baseline
- **Speed**: 100+ tokens/sec (M2), 500+ tokens/sec (2xGPU)
- **MAUVE Score**: > 0.95 for conditional generation
- **Memory**: < 10% overhead vs standard diffusion

## Current Architecture Decisions

### Container Platform
- **Kubernetes**: k3s on Linux workstation (<gpu-host>)
- **Build System**: Kaniko for in-cluster builds (no Docker daemon required)
- **Registry**: Docker Hub or custom registry (configured per deployment)
- **Alternative Tools**: Buildah/Podman on Linux workstation as fallback

### Distributed Computing
- **Ray Cluster**: KubeRay operator with official best practices ✅
  - Ray Version: 2.47.1 (matches local development)
  - Head node: 4 CPUs, 8GB RAM, auto-scaling enabled
  - GPU workers: Auto-scaling 0-1 workers with NVIDIA GPU support
  - External access via NodePort (31001 for client, 31265 for dashboard)
  - **STATUS**: WORKING - Package upload timeouts resolved
- **Python Version**: 3.11 (Ray cluster) / 3.13 (local development)
- **Configuration**: `k8s/raycluster-official.yaml` following KubeRay docs

### Storage Architecture
- **Primary Storage**: SeaweedFS (S3-compatible)
  - Already deployed in cluster at seaweedfs-s3.seaweedfs.svc.cluster.local:8333
  - Used for model checkpoints, artifacts, and metrics
- **Cache/Coordination**: Redis at sedd-redis-service:6379
- **Fallback**: MinIO on NAS (<nas-host>:9000)

### Monitoring Stack
1. **Aim** (http://<gpu-host>:30480)
   - Beautiful real-time experiment tracking
   - Tracking API: aim://aim-server.aim-tracking.svc.cluster.local:53800
   - Fixed with proper initialization

2. **MLflow** (http://<gpu-host>:30500)
   - Complete ML lifecycle management
   - Model registry with SeaweedFS backend
   - SQLite for metadata (simplified deployment)

3. **Prometheus** (http://<gpu-host>:30090)
   - Ray cluster metrics collection
   - Service discovery for Ray workers
   - Time-series metric storage

4. **Grafana** (http://<gpu-host>:30301)
   - Ray cluster dashboards
   - Real-time performance monitoring
   - Integration with Prometheus

5. **Weights & Biases** (Optional)
   - Cloud-based tracking when API key is available
   - Integrated in training scripts

### Infrastructure as Code
- **Kustomize**: Primary K8s manifest management
  - Base configurations in `infrastructure/kustomize/base/`
  - Environment overlays for dev/prod/autoscaling
  - Modular component structure

- **Terraform**: Alternative IaC in `infrastructure/terraform/`
  - Complete infrastructure definitions
  - Variable-based customization
  - State management in Kubernetes

### Build Pipeline
- **Kaniko CronJob**: Daily builds at 2 AM
- **Manual Builds**: `./scripts/kaniko-build.sh`
- **Build Cache**: Stored in registry for faster rebuilds
- **Source**: Git-based or ConfigMap-based contexts

### Networking
- **Service Discovery**: Kubernetes DNS (*.svc.cluster.local)
- **External Access**: NodePort services
- **Environment Config**: `.env.cluster` for all endpoints

### Development Workflow
1. Code changes pushed to git
2. Kaniko builds new images in-cluster
3. Kustomize updates deployments
4. Ray autoscaler provisions workers as needed
5. Training jobs use Aim/MLflow for tracking
6. Results stored in SeaweedFS

### Key Design Principles
- **No Docker Daemon**: All builds use Kaniko/Buildah
- **Kubernetes-Native**: Everything runs in K8s
- **Declarative Config**: IaC for reproducibility
- **Modular Components**: Easy to swap monitoring/storage
- **Multi-Environment**: Dev/staging/prod via overlays

## Cross-Project Integration

### Shared Infrastructure
- **MLflow Server**: Shared across all LLM projects (Titans, Ezra Climate)
  - Deployed in `shared-services` namespace
  - Artifacts stored in SeaweedFS for persistence
  - Used for experiment tracking across projects

### Common Patterns from Ezra Climate
- **Kustomize Structure**: Base + overlays pattern
- **Build System**: Kaniko for in-cluster builds
- **Python Environment**: `uv` for dependency management
- **Development Workflow**: LLM-managed via CLAUDE.md

## Service Discovery

### Kubernetes Internal DNS (from manifests)
```bash
# Ray cluster (from k8s/raycluster-gpu.yaml)
ray://sedd-ray-head-service.ray-cluster.svc.cluster.local:10001

# MLflow (from infrastructure)
http://mlflow-server.mlflow.svc.cluster.local:5000

# ArgoCD (from argocd namespace)
http://argocd-server.argocd.svc.cluster.local:80

# Redis (from ray-cluster namespace)
redis://redis-service.ray-cluster.svc.cluster.local:6379

# Gitea (from gitea namespace)
http://gitea.gitea.svc.cluster.local:3000
```

## Training Pipeline Configuration

### Dataset
- **Exercism v2.0**: 26 programming languages, 11,211+ code samples
- **Configuration**: `configs/sedd_phase1_20250713_195124.yaml`
- **Batch Size**: 8 sequences of 256 tokens
- **Training Steps**: 100 (test run)

### GitOps Workflow
1. **Code changes** → Git commit → Gitea webhook
2. **ArgoCD sync** → Kubernetes deployment
3. **Monitoring** → Grafana/MLflow tracking
4. **Rollback** → Snapshot restore capabilities

### Known Issues & Solutions
1. **Ray Version Mismatch**: Local Ray 2.47.1 vs Cluster Ray 2.35.0
   - **Solution**: Run training jobs inside cluster with matching Ray version

2. **GPU Runtime**: Requires `runtimeClassName: nvidia` for GPU access
   - **Solution**: All GPU jobs use nvidia runtime class

3. **ArgoCD Sync**: Repository connection requires Gitea credentials
   - **Solution**: Manual deployment until Gitea auth configured

## Local Development Note

Local-specific configuration, IP addresses, ports, and current deployment status are documented in `CLAUDE.local.md` (not version controlled).

---

## Git Commit Policy

### IMPORTANT: Small, Focused Commits
- **Commit frequently**: Create smaller commits, especially after finishing major landmarks or phases
- **One logical unit per commit**: Each commit should represent one coherent change
- **Commit after milestones**: Always commit after completing:
  - Each implementation phase (Phase 1, Phase 2, etc.)
  - Each major feature or module
  - Each completed TODO item
  - Significant bug fixes
  - Documentation updates
  - Infrastructure changes

### Examples of Good Commits:
- `feat: implement SEDD discrete diffusion core (Phase 1)`
- `feat: add Mnemosyne memory integration`
- `fix: resolve tensor dimension mismatch in MoE routing`
- `docs: add deployment guide for Kubernetes`
- `infra: configure Grafana monitoring dashboard`

### Avoid:
- Massive commits with hundreds of files
- Mixing feature implementation with infrastructure changes
- Bundling multiple unrelated changes
- Waiting until "everything is done" to commit

**Remember**: Smaller commits make the history more useful for debugging, reviewing, and understanding code evolution.

## Issue Tracking with git-issue

Use `git-issue` to track larger implementation efforts and bugs:

### Basic Commands:
```bash
# Create new issue
git issue create "Initialize DiscreteForwardProcess with transition matrices"

# Update issue state/priority
git issue update <id> state in-progress
git issue update <id> priority high

# Add implementation notes
git issue comment <id> "Need to integrate DiscreteUniformTransition from discrete_diffusion.py"

# Link issue to commit
git issue link <id> <commit>

# List all issues
git issue list

# Show issue details
git issue show <id>
```

### Current Open Issues:
- **#8f0529c**: Initialize proper DiscreteForwardProcess with transition matrices (high priority)
- **#4617615**: Create custom SEDD-specific MLflow metrics (medium priority)
- **#f028913**: Fix MPS device tensor dtype compatibility for Apple Silicon

### When to Create Issues:
- Multi-step implementation tasks (e.g., "Implement Phase 2 Score Entropy Loss")
- Bugs that require investigation
- Performance optimizations
- Architecture refactoring
- Features that span multiple files/commits

This keeps larger efforts organized and provides context for future development.
