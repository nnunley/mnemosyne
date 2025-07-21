# Secrets Management Guide

This guide explains how to securely manage HuggingFace tokens and other secrets for the SEDD training pipeline.

## Overview

Instead of hardcoding secrets in YAML files, we use:
1. **dotenv files** (`.env`) for local configuration
2. **Jinja2 templates** for Kubernetes manifests
3. **Kubernetes secrets** for runtime secret injection

## Quick Start

### 1. Set up your environment

```bash
# Copy the example env file
cp .env.example .env

# Edit .env and add your HuggingFace token
# Replace 'your_huggingface_token_here' with your actual token
vim .env
```

### 2. Generate and apply the secret

```bash
# Generate the Kubernetes secret YAML from template
./scripts/manage-hf-secret.sh generate

# Apply the secret to the cluster
./scripts/manage-hf-secret.sh apply

# Or do both in one step
./scripts/manage-hf-secret.sh create
```

### 3. Verify the secret

```bash
# Check that the secret was created
./scripts/manage-hf-secret.sh verify
```

## Using Secrets in RayJobs

The secure RayJob configurations automatically mount the HuggingFace secret:

```yaml
spec:
  # Mount the HuggingFace secret as environment variable
  envFrom:
    - secretRef:
        name: huggingface-credentials
```

Use the secure configs:
- `k8s/test-dataset-loading-secure.yaml` - For testing
- `k8s/production-smollm3-secure.yaml` - For production training

## Directory Structure

```
.
├── .env.example              # Template for environment variables
├── .env                      # Your local configuration (git ignored)
├── k8s/
│   ├── templates/           # Jinja2 templates
│   │   └── hf-token-secret.yaml.j2
│   └── generated/           # Rendered YAML files (git ignored)
│       └── hf-token-secret.yaml
└── scripts/
    ├── render-k8s-configs.py # Render Jinja templates
    └── manage-hf-secret.sh   # Helper script for secret management
```

## Security Best Practices

1. **Never commit secrets**: The `.env` file and `k8s/generated/` directory are git-ignored
2. **Use environment-specific secrets**: Different tokens for dev/staging/prod
3. **Rotate tokens regularly**: Update your `.env` and re-run the generation
4. **Limit secret access**: Only pods that need the token should mount it
5. **Use RBAC**: Limit who can read/write secrets in the cluster

## Advanced Usage

### Custom Templates

Add new Jinja2 templates to `k8s/templates/` and update `render-k8s-configs.py`:

```python
template_mappings = [
    ("k8s/templates/hf-token-secret.yaml.j2", "k8s/generated/hf-token-secret.yaml"),
    ("k8s/templates/my-new-secret.yaml.j2", "k8s/generated/my-new-secret.yaml"),  # Add here
]
```

### Multiple Environments

Use different `.env` files for different environments:

```bash
# Development
python scripts/render-k8s-configs.py --env-file .env.dev

# Production
python scripts/render-k8s-configs.py --env-file .env.prod
```

### Dry Run

Preview generated YAML without writing files:

```bash
python scripts/render-k8s-configs.py --dry-run
```

## Troubleshooting

### Secret not found in pod

1. Check the secret exists:
   ```bash
   kubectl get secret huggingface-credentials -n ray-cluster
   ```

2. Check the pod has the secret mounted:
   ```bash
   kubectl describe pod <pod-name> -n ray-cluster | grep -A5 "Environment Variables from"
   ```

3. Verify the secret content:
   ```bash
   ./scripts/manage-hf-secret.sh verify
   ```

### Token authentication failures

1. Ensure your token has the required permissions
2. Check for typos or extra spaces in the `.env` file
3. Regenerate and reapply the secret after changes
