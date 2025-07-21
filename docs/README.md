# Documentation Structure

This directory contains all project documentation organized by topic.

## Directory Structure

### Core Documentation
- `design_document.md` - Overall architecture and design
- `quick_reference.md` - Quick command reference
- `API_REFERENCE.md` - API documentation
- `DATACARD.md` - Dataset card and specifications
- `PROJECT_INDEX.md` - Project structure overview
- `PROJECT_STRUCTURE.md` - Detailed project layout
- `NAVIGATION_INDEX.md` - Documentation navigation guide

### Implementation
- `implementation/` - Implementation guides and technical details
  - `sedd-mercury-implementation-guide.md` - Core implementation guide

### Deployment
- `deployment/` - Deployment and infrastructure documentation
  - `current-deployment-status.md` - Current cluster status
  - `ray-cluster-guide.md` - Ray cluster setup and usage
  - `multi-gpu-deployment-guide.md` - Multi-GPU training setup
  - `kubernetes-architecture-optimization.md` - K8s optimization plan

### Training
- `training/` - Training configuration and status
  - `current-training-status.md` - Active training runs
  - `expected-training-output.md` - Expected training results

### Monitoring
- `monitoring/` - Monitoring stack documentation
  - `monitoring-guide.md` - Complete monitoring setup
  - `grafana-dashboard-setup.md` - Grafana configuration

### Datasets
- `datasets/` - Dataset documentation
  - `dataset-guide.md` - Primary dataset guide
  - `EXERCISM_DATASET_V2_SUMMARY.md` - Exercism dataset details

### Research
- `research/` - Research papers and analysis
  - `papers/` - Core research papers (Mercury, SEDD, Titans, etc.)
  - `additional_papers/` - Supplementary research
  - Architecture recommendations and comparisons

### Planning
- `planning/` - Project planning documents
  - AI pair programming estimates
  - Multi-model research plans

### Technical
- `technical/` - Technical implementation details
  - SEDD-Titans integration strategies
  - Implementation gap analysis
  - Enhancement proposals

### Archive
- `archive/` - Outdated or superseded documentation
  - Old implementation summaries
  - Previous deployment configurations
  - Historical session notes

## Key Documents

### Getting Started
1. `quick_reference.md` - Essential commands
2. `deployment/current-deployment-status.md` - Current infrastructure
3. `training/current-training-status.md` - Active experiments

### Implementation
1. `implementation/sedd-mercury-implementation-guide.md` - Core guide
2. `design_document.md` - Architecture overview
3. `mnemosyne_diffusion_design.md` - Model design

### Operations
1. `deployment/ray-cluster-guide.md` - Distributed training
2. `monitoring/monitoring-guide.md` - Experiment tracking
3. `datasets/dataset-guide.md` - Data pipeline

## Environment Details

### Kubernetes Cluster
- **Host**: <gpu-host> (ndn-master)
- **Platform**: k3s on Linux workstation
- **Hardware**: 16 CPU, 64GB RAM, 2x NVIDIA GPUs

### Service Endpoints
- **Ray Dashboard**: http://<gpu-host>:31011
- **MLflow**: http://<gpu-host>:30500
- **Grafana**: http://<gpu-host>:30301
- **Prometheus**: http://<gpu-host>:30090

### Internal Services
- **Ray Client**: ray://<gpu-host>:31010
- **SeaweedFS**: seaweedfs-s3.seaweedfs:8333
- **Redis**: sedd-redis-service:6379
