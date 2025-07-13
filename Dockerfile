# SEDD + SmolLM3 Distributed Training Container
FROM nvidia/cuda:12.1-devel-ubuntu22.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_VISIBLE_DEVICES=all

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.11 \
    python3.11-dev \
    python3-pip \
    git \
    wget \
    curl \
    openssh-client \
    rsync \
    htop \
    vim \
    tmux \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.11 as default
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1

# Install pip for Python 3.11
RUN curl -sS https://bootstrap.pypa.io/get-pip.py | python3.11

# Create working directory
WORKDIR /workspace

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install additional packages for distributed training
RUN pip install --no-cache-dir \
    torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 \
    ray[train]==2.45.0 \
    transformers \
    datasets \
    accelerate \
    wandb \
    python-dotenv

# Copy project code
COPY . .

# Create directories for data and checkpoints
RUN mkdir -p /workspace/data /workspace/checkpoints /workspace/logs

# Set up Ray configuration
ENV RAY_DISABLE_IMPORT_WARNING=1
ENV RAY_DEDUP_LOGS=0

# Create non-root user for security
RUN useradd -m -u 1000 -g users -s /bin/bash trainer && \
    chown -R trainer:users /workspace
USER trainer

# Expose Ray ports
EXPOSE 10001 8265 8000

# Set entrypoint
ENTRYPOINT ["/workspace/docker/entrypoint.sh"]
CMD ["ray", "start", "--head"]
