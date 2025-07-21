# Kubernetes Templates

This directory contains Jinja2 templates for Kubernetes manifests that need sensitive information.

## Setup

1. Copy `.env.example` to `.env` in the project root:
   ```bash
   cp ../../.env.example ../../.env
   ```

2. Edit `.env` and add your actual HuggingFace token:
   ```bash
   HF_TOKEN=your_actual_token_here
   ```

3. Generate the Kubernetes manifests:
   ```bash
   # From project root
   python scripts/render-k8s-configs.py

   # Or use the helper script
   ./scripts/manage-hf-secret.sh generate
   ```

4. Apply the secret to the cluster:
   ```bash
   # Apply the generated secret
   kubectl apply -f ../generated/hf-token-secret.yaml

   # Or use the helper script
   ./scripts/manage-hf-secret.sh apply
   ```

## Available Templates

- `hf-token-secret.yaml.j2` - HuggingFace authentication secret

## Security Notes

- Never commit the generated files in `k8s/generated/`
- Never commit your actual `.env` file
- Always use Kubernetes secrets for sensitive data
- The generated files are ignored by git
