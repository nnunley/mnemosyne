# Custom Ray image with ML dependencies for SmolLM3 training
FROM rayproject/ray:2.47.1-py311-gpu

# Install system dependencies
USER root
RUN apt-get update && apt-get install -y \
    git \
    wget \
    vim \
    && rm -rf /var/lib/apt/lists/*

# Switch back to ray user
USER ray

# Upgrade pip
RUN pip install --no-cache-dir --upgrade pip

# Install PyTorch with CUDA support
RUN pip install --no-cache-dir \
    torch==2.1.0 \
    torchvision \
    torchaudio \
    --index-url https://download.pytorch.org/whl/cu118

# Install ML dependencies
RUN pip install --no-cache-dir \
    transformers==4.36.0 \
    datasets==2.16.0 \
    accelerate==0.25.0 \
    tokenizers>=0.13.0 \
    safetensors \
    sentencepiece

# Install experiment tracking and utilities
RUN pip install --no-cache-dir \
    mlflow==2.9.2 \
    wandb \
    aim \
    tensorboard \
    einops \
    scipy \
    omegaconf \
    pydantic \
    boto3 \
    pyarrow

# Install additional scientific computing packages
RUN pip install --no-cache-dir \
    numpy \
    pandas \
    scikit-learn \
    matplotlib \
    seaborn \
    tqdm

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
ENV CUDA_VISIBLE_DEVICES=0

# Create directories for caching
RUN mkdir -p /home/ray/.cache/huggingface /home/ray/.cache/torch

# Set working directory
WORKDIR /home/ray

# Pre-download some common models/tokenizers to speed up startup
RUN python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('HuggingFaceTB/SmolLM2-135M', trust_remote_code=True)"

# Verify installations
RUN python -c "import torch; print(f'PyTorch version: {torch.__version__}')" && \
    python -c "import transformers; print(f'Transformers version: {transformers.__version__}')" && \
    python -c "import ray; print(f'Ray version: {ray.__version__}')" && \
    python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

# Add labels
LABEL maintainer="SmolLM3 Team"
LABEL description="Ray image with ML dependencies for SmolLM3 SEDD training"
LABEL torch.version="2.1.0"
LABEL ray.version="2.47.1"
LABEL cuda.version="11.8"
