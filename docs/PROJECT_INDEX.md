# Project Documentation Index

## 📚 Complete Documentation Guide

This is the comprehensive documentation index for the Mercury-SEDD Diffusion Model project. Navigate to specific sections based on your needs.

---

## 🎯 Quick Start Guides

### For New Users
- **[README.md](../README.md)** - Main project overview and quick start
- **[docs/quick_reference.md](quick_reference.md)** - Essential commands and concepts
- **[examples/use_new_architecture.py](../examples/use_new_architecture.py)** - New architecture demo

### For Developers
- **[CLI_DOCUMENTATION.md](../CLI_DOCUMENTATION.md)** - Complete CLI reference
- **[docs/design_document.md](design_document.md)** - Overall architecture design
- **[src/config/simplified_config.py](../src/config/simplified_config.py)** - New configuration system

### For Deployment
- **[docs/mnemosyne-deployment-guide.md](mnemosyne-deployment-guide.md)** - Production deployment
- **[k3s-setup/CURRENT_STATUS.md](../k3s-setup/CURRENT_STATUS.md)** - Infrastructure status
- **[DEPLOYMENT_COMPLETE.md](../DEPLOYMENT_COMPLETE.md)** - Deployment summary

---

## 🏗️ Architecture Documentation

### Core Architecture
- **[docs/design_document.md](design_document.md)** - System design and components
- **[aidocs/project_overview.md](../aidocs/project_overview.md)** - Project overview and structure
- **[docs/architecture_comparison_recommendations.md](architecture_comparison_recommendations.md)** - Architecture decisions

### New Architecture (Latest)
- **[src/models/base.py](../src/models/base.py)** - Base classes and interfaces
- **[src/models/components.py](../src/models/components.py)** - Shared components
- **[src/models/refactored_sedd.py](../src/models/refactored_sedd.py)** - Refactored SEDD implementation
- **[src/config/simplified_config.py](../src/config/simplified_config.py)** - Simplified configuration system

### Legacy Architecture
- **[src/models/sedd_model.py](../src/models/sedd_model.py)** - Original SEDD implementation
- **[src/models/transformer.py](../src/models/transformer.py)** - Legacy transformer
- **[src/config.py](../src/config.py)** - Legacy configuration

---

## 📖 Research Papers & Theory

### Implemented Papers
- **[docs/Mercury_Ultra-Fast_Language_Models_Based_on_Diffusion.md](Mercury_Ultra-Fast_Language_Models_Based_on_Diffusion.md)** - Mercury paper
- **[docs/Discrete_Diffusion_Modeling_by_Estimating_the_Ratios_of_the_Data_Distribution.md](Discrete_Diffusion_Modeling_by_Estimating_the_Ratios_of_the_Data_Distribution.md)** - SEDD paper
- **[docs/Titans_Learning_to_Memorize_at_Test_Time.md](Titans_Learning_to_Memorize_at_Test_Time.md)** - Mnemosyne/Titans paper
- **[docs/LLaDA_Large_Language_Diffusion_Models.md](LLaDA_Large_Language_Diffusion_Models.md)** - LLaDA paper

### Implementation Analysis
- **[docs/sedd_implementation_analysis.md](sedd_implementation_analysis.md)** - SEDD implementation details
- **[docs/mercury_sedd_integration_plan.md](mercury_sedd_integration_plan.md)** - Integration strategy
- **[docs/papers_implemented.md](papers_implemented.md)** - Implementation status

### Additional Research
- **[docs/DeepSeek-V2_A_Strong_Economical_and_Efficient_Mixture-of-Experts_Language_Model.md](DeepSeek-V2_A_Strong_Economical_and_Efficient_Mixture-of-Experts_Language_Model.md)** - MoE architecture
- **[docs/Improving_Rule-based_Reasoning_in_LLMs_using_Neurosymbolic_Representations.md](Improving_Rule-based_Reasoning_in_LLMs_using_Neurosymbolic_Representations.md)** - Neurosymbolic reasoning
- **[docs/Scaling_up_Test-Time_Compute_with_Latent_Reasoning.md](Scaling_up_Test-Time_Compute_with_Latent_Reasoning.md)** - Test-time compute

---

## 🔧 Configuration & Setup

### Configuration Systems
- **[configs/presets/](../configs/presets/)** - Configuration presets (debug, research, production, custom)
- **[src/config/simplified_config.py](../src/config/simplified_config.py)** - New simplified configuration
- **[src/config/mnemosyne_config.py](../src/config/mnemosyne_config.py)** - Mnemosyne-specific config
- **[docs/hyperparameter_configurations.md](hyperparameter_configurations.md)** - Hyperparameter guide

### Environment Setup
- **[setup_env.py](../setup_env.py)** - Environment setup script
- **[pyproject.toml](../pyproject.toml)** - Project dependencies
- **[requirements.txt](../requirements.txt)** - Python requirements
- **[docs/python-version-fix.md](python-version-fix.md)** - Python version fixes

---

## 🚀 Training & Deployment

### Training Guides
- **[docs/ray_distributed_setup.md](ray_distributed_setup.md)** - Distributed training setup
- **[docs/mnemosyne_quick_start.md](mnemosyne_quick_start.md)** - Quick training start
- **[docs/training_schedule_adaptations.md](training_schedule_adaptations.md)** - Training schedules

### Deployment Infrastructure
- **[infrastructure/](../infrastructure/)** - Infrastructure as code
- **[k3s-setup/](../k3s-setup/)** - Kubernetes setup scripts
- **[docker/](../docker/)** - Docker configurations
- **[kustomize/](../kustomize/)** - Kubernetes manifests

### Monitoring & Observability
- **[docs/monitoring-setup.md](monitoring-setup.md)** - Monitoring configuration
- **[docs/monitoring_and_visualization_plan.md](monitoring_and_visualization_plan.md)** - Monitoring strategy
- **[MONITOR.md](../MONITOR.md)** - Monitoring usage guide

---

## 📊 Data & Datasets

### Dataset Documentation
- **[docs/DATACARD.md](DATACARD.md)** - Comprehensive dataset card
- **[docs/complete_dataset_inventory.md](complete_dataset_inventory.md)** - Full dataset inventory
- **[docs/enhanced_code_dataset_summary.md](enhanced_code_dataset_summary.md)** - Code dataset details
- **[EXERCISM_DATASET_V2_SUMMARY.md](../EXERCISM_DATASET_V2_SUMMARY.md)** - Exercism dataset summary

### Data Processing
- **[src/data/](../src/data/)** - Data loading and processing modules
- **[scripts/](../scripts/)** - Data processing scripts
- **[docs/code_dataset_orchestration.md](code_dataset_orchestration.md)** - Dataset orchestration

---

## 🔬 Model Implementation

### Core Models
- **[src/models/mercury.py](../src/models/mercury.py)** - Mercury parallel generation
- **[src/models/sedd_model.py](../src/models/sedd_model.py)** - SEDD implementation
- **[src/models/mnemosyne_model.py](../src/models/mnemosyne_model.py)** - Mnemosyne memory model
- **[src/models/transformer.py](../src/models/transformer.py)** - Transformer backbone

### Specialized Components
- **[src/models/discrete_diffusion.py](../src/models/discrete_diffusion.py)** - Discrete diffusion
- **[src/models/syntax_aware_masking.py](../src/models/syntax_aware_masking.py)** - Syntax masking
- **[src/models/neurosymbolic_reasoning.py](../src/models/neurosymbolic_reasoning.py)** - Neurosymbolic reasoning
- **[src/models/efficiency_optimizations.py](../src/models/efficiency_optimizations.py)** - Performance optimizations

### Training & Optimization
- **[src/training/](../src/training/)** - Training loop implementations
- **[src/optimization/](../src/optimization/)** - Hyperparameter optimization
- **[src/tracking/](../src/tracking/)** - Experiment tracking

---

## 🧪 Testing & Quality

### Test Suites
- **[tests/](../tests/)** - Complete test suite
  - **[tests/unit/](../tests/unit/)** - Unit tests
  - **[tests/integration/](../tests/integration/)** - Integration tests
  - **[tests/fixtures/](../tests/fixtures/)** - Test fixtures

### Quality Assurance
- **[run_tests.py](../run_tests.py)** - Test runner
- **[pytest.ini](../pytest.ini)** - Test configuration
- **[.pre-commit-config.yaml](../.pre-commit-config.yaml)** - Code quality hooks

---

## 🔧 Utilities & Scripts

### Core Scripts
- **[scripts/](../scripts/)** - Utility scripts
- **[hermes.py](../hermes.py)** - Main CLI interface
- **[train.py](../train.py)** - Training entry point

### Infrastructure Scripts
- **[scripts/setup_networking.py](../scripts/setup_networking.py)** - Network setup
- **[scripts/deploy-ray-cluster.sh](../scripts/deploy-ray-cluster.sh)** - Ray deployment
- **[scripts/monitor.py](../scripts/monitor.py)** - Training monitoring

---

## 📝 Development Notes

### Project Status
- **[TODO.md](../TODO.md)** - Project TODO list
- **[TRAINING_STATUS.md](../TRAINING_STATUS.md)** - Training status
- **[RAY_TROUBLESHOOTING_PLAN.md](../RAY_TROUBLESHOOTING_PLAN.md)** - Ray troubleshooting

### Development History
- **[docs/session-notes-2025-01-10.md](session-notes-2025-01-10.md)** - Session notes
- **[docs/training-status-report.md](training-status-report.md)** - Training reports
- **[docs/phase4_completion_summary.md](phase4_completion_summary.md)** - Phase completion

---

## 🌐 External Resources

### AI Documentation
- **[aidocs/](../aidocs/)** - AI-focused documentation
  - **[aidocs/api_reference.md](../aidocs/api_reference.md)** - API reference
  - **[aidocs/key_concepts.md](../aidocs/key_concepts.md)** - Key concepts
  - **[aidocs/ray_*.md](../aidocs/)** - Ray documentation

### Comparison & Analysis
- **[oss-comparison.md](../oss-comparison.md)** - Open source comparison
- **[docs/Implementation_Gap_Analysis.md](Implementation_Gap_Analysis.md)** - Gap analysis

---

## 🔍 Navigation Tips

### By Role
- **Researchers**: Start with [Research Papers](#-research-papers--theory)
- **Developers**: Begin with [Architecture Documentation](#-architecture-documentation)
- **DevOps**: Focus on [Training & Deployment](#-training--deployment)
- **Data Scientists**: Check [Data & Datasets](#-data--datasets)

### By Task
- **Getting Started**: [Quick Start Guides](#-quick-start-guides)
- **Understanding Code**: [Model Implementation](#-model-implementation)
- **Setting Up**: [Configuration & Setup](#-configuration--setup)
- **Troubleshooting**: [Development Notes](#-development-notes)

### By Recency
- **Latest**: New architecture files (base.py, components.py, simplified_config.py)
- **Current**: Mnemosyne integration and deployment guides
- **Legacy**: Original SEDD and Mercury implementations

---

*Last Updated: 2025-01-15 | For questions, see [CLAUDE.md](../CLAUDE.md)*
