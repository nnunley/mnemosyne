# Configuration Files

## Active Configurations

### Templates (Primary)
- `stage1_minimal.yaml.j2` - Basic Stage 1 training template with environment variables
- `stage1_smollm_schedule.yaml.j2` - SmolLM3 3-stage training schedule with ByteDance model merging

### Core Configs (Keep)
- `stage1_minimal.yaml` - Generated from template, Stage 1 foundation training
- `sedd_exercism_production.yaml` - Production config for Exercism dataset
- `mnemosyne_base.yaml` - Base Mnemosyne memory configuration
- `smoke_test_config.yaml` - Quick testing configuration

### Dataset Configs (Keep)
- `dataset_structure.yaml` - Dataset organization structure
- `multilingual_dataset.yaml` - Multilingual dataset configuration
- `translation_pairs.yaml` - Translation pair mappings

## Removed Configurations

The following redundant configurations have been removed:
- Test configurations (replaced by smoke_test_config.yaml)
- Multiple stage1 variations (consolidated into template)
- Duplicate training configs
- Old experimental configs

## Usage

Use the Jinja2 template system for new configurations:

```bash
# Development
python train.py --config configs/stage1_minimal.yaml.j2 --environment development

# Production
python train.py --config configs/stage1_minimal.yaml.j2 --environment production

# Cluster
python train.py --config configs/stage1_minimal.yaml.j2 --environment cluster
```
