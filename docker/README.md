# Docker-based SEDD + SmolLM3 Training

This Docker setup provides a containerized, scalable solution for distributed SEDD training with automatic GPU detection and easy deployment.

## 🚀 Quick Start

### 1. **Setup (One-time)**
```bash
# Build and test the Docker environment
./docker/docker-setup.sh setup
```

### 2. **Start Training Cluster**

**Option A: Local Development (Single Machine)**
```bash
# Start head node + worker on same machine
./docker/docker-setup.sh start

# Start training
docker-compose --profile training up trainer
```

**Option B: Distributed (Laptop + Workstation)**
```bash
# On laptop (head node):
docker-compose up -d ray-head

# On workstation (worker with GPUs):
docker-compose -f docker/docker-compose.workstation.yml up -d ray-worker

# Start training from either machine:
docker-compose --profile training up trainer
```

### 3. **Monitor Progress**
- **Ray Dashboard**: http://localhost:8265
- **Logs**: `docker-compose logs -f trainer`
- **GPU Usage**: `docker exec sedd-ray-worker nvidia-smi`

## 🛠️ Commands

```bash
# Setup and testing
./docker/docker-setup.sh setup      # Initial setup
./docker/docker-setup.sh start      # Start cluster
./docker/docker-setup.sh stop       # Stop cluster
./docker/docker-setup.sh status     # Check status
./docker/docker-setup.sh rebuild    # Rebuild image

# Training
docker-compose --profile training up trainer              # Start training
docker-compose --profile training up trainer -- --stage 2 # Different stage
docker-compose exec trainer python examples/sedd_demo.py  # Run demo

# Development
docker-compose exec ray-head bash   # Interactive shell
docker-compose exec ray-worker bash # Worker shell
docker-compose logs -f trainer      # Follow training logs
```

## 📊 Architecture

```
┌─────────────────┐    ┌──────────────────────┐
│   Laptop        │    │   Workstation        │
│                 │    │                      │
│ ┌─────────────┐ │    │ ┌──────────────────┐ │
│ │ Ray Head    │◄┼────┤►│ Ray Worker       │ │
│ │ (Coordinator)│ │    │ │ (2x GPU Compute) │ │
│ └─────────────┘ │    │ └──────────────────┘ │
│                 │    │                      │
│ ┌─────────────┐ │    │ ┌──────────────────┐ │
│ │ Trainer     │ │    │ │ NAS Storage      │ │
│ │ (Optional)  │ │    │ │ (Datasets)       │ │
│ └─────────────┘ │    │ └──────────────────┘ │
└─────────────────┘    └──────────────────────┘
```

## 🔧 Configuration

### Environment Variables (`.env`)
```bash
# Head Node
HEAD_NODE_IP=192.168.1.100

# Workers
WORKER_HOSTNAMES=<gpu-host>
WORKER_GPUS=2

# Storage
DATASETS_BASE_PATH=/mnt/nas/datasets
CHECKPOINTS_PATH=/mnt/nas/checkpoints

# Monitoring
WANDB_API_KEY=your_key_here
```

### GPU Configuration
The setup automatically detects and uses all available GPUs:
- **RTX 4070 Ti**: 12GB VRAM
- **RTX 3090**: 24GB VRAM
- **Total**: 36GB VRAM for training

## 🎯 Training Stages

```bash
# Stage 1: Foundation (85% Web, 12% Code, 3% Math)
docker-compose --profile training up trainer -- --stage 1

# Stage 2: Specialization (75% Web, 15% Code, 10% Math)
docker-compose --profile training up trainer -- --stage 2

# Stage 3: Expert (63% Web, 24% Code, 13% Math)
docker-compose --profile training up trainer -- --stage 3
```

## 🐛 Troubleshooting

### GPU Not Detected
```bash
# Test GPU access
docker run --rm --gpus all sedd-training:latest nvidia-smi

# Install nvidia-container-toolkit if needed
sudo apt install nvidia-container-toolkit
sudo systemctl restart docker
```

### Ray Connection Issues
```bash
# Check cluster status
docker exec sedd-ray-head ray status

# Check network connectivity
docker-compose exec ray-worker ping ray-head
```

### Storage Issues
```bash
# Verify NAS mount
docker exec sedd-ray-worker ls -la /workspace/data

# Check permissions
docker exec sedd-ray-worker touch /workspace/data/test.txt
```

## 📈 Scaling

### Add More Workers
```bash
# Copy workstation compose file to another machine
scp docker/docker-compose.workstation.yml user@worker2:~/

# Start additional worker
ssh user@worker2 'cd ~/sedd && docker-compose -f docker-compose.workstation.yml up -d'
```

### Adjust Resources
```yaml
# In docker-compose.yml
deploy:
  resources:
    limits:
      memory: 32G
    reservations:
      devices:
        - driver: nvidia
          count: 1  # Use specific GPU count
```

This containerized approach eliminates environment issues and makes scaling to multiple machines trivial!
