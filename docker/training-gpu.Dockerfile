# Custom GPU training image with pre-installed dependencies
FROM rayproject/ray:2.47.1-py311-gpu

# Set up apt caching to speed up package installs
RUN echo 'APT::Keep-Downloaded-Packages "true";' > /etc/apt/apt.conf.d/keep-cache

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Pre-install Python dependencies that are commonly used
# This avoids repeated pip installs in training jobs
RUN pip install --no-cache-dir \
    torch==2.0.1 \
    transformers==4.36.0 \
    datasets==2.14.0 \
    mlflow==2.12.1 \
    numpy==1.24.3 \
    tokenizers==0.15.0 \
    accelerate==0.26.1 \
    wandb==0.16.3 \
    scikit-learn==1.3.2 \
    matplotlib==3.7.3 \
    seaborn==0.12.2 \
    jupyter==1.0.0 \
    tqdm==4.66.1

# Create fast cache directories
RUN mkdir -p /fast/pip-cache /fast/huggingface /fast/checkpoints

# Set environment variables for caching
ENV HF_HOME=/fast/huggingface
ENV TRANSFORMERS_CACHE=/fast/huggingface
ENV HF_DATASETS_CACHE=/fast/huggingface

# Set working directory
WORKDIR /workspace

# Default command
CMD ["python", "-c", "print('GPU Training image ready!')"]
