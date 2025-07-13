# Code Dataset Orchestration System

## Overview

The Code Dataset Orchestration System transforms our current 486MB mostly-Python dataset into a balanced 8-10GB multilingual code corpus that our Mnemosyne diffusion model can learn from effectively. This system coordinates multiple data extraction and processing agents using Ray-based distributed processing across our Kubernetes cluster.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                          Code Dataset Orchestration System                          │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                     │
│  ┌─────────────────┐    ┌──────────────────┐    ┌─────────────────────────────────┐  │
│  │   Data Sources  │    │   Ray Cluster    │    │      Quality & Balance        │  │
│  │                 │    │                  │    │                               │  │
│  │ • Learn X       │───▶│ • Head Node      │───▶│ • Quality Validation         │  │
│  │ • Rosetta Code  │    │ • GPU Workers    │    │ • Language Balancing         │  │
│  │ • GitHub Repos  │    │ • Processing     │    │ • Size Optimization          │  │
│  │ • Multilingual  │    │   Agents         │    │ • Deduplication              │  │
│  └─────────────────┘    └──────────────────┘    └─────────────────────────────────┘  │
│           │                       │                            │                     │
│           │                       │                            │                     │
│           ▼                       ▼                            ▼                     │
│  ┌─────────────────┐    ┌──────────────────┐    ┌─────────────────────────────────┐  │
│  │   Monitoring    │    │   S3 Storage     │    │      Training Pipeline       │  │
│  │                 │    │                  │    │                               │  │
│  │ • MLflow        │    │ • SeaweedFS      │    │ • Mnemosyne Training         │  │
│  │ • Aim Tracking  │    │ • Checkpoints    │    │ • Curriculum Learning        │  │
│  │ • Prometheus    │    │ • Artifacts      │    │ • Auto Dataset Detection     │  │
│  │ • Grafana       │    │ • Final Dataset  │    │ • Enhanced Data Module       │  │
│  └─────────────────┘    └──────────────────┘    └─────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────────────┘
```

## Key Components

### 1. Main Orchestration Script (`scripts/orchestrate_code_dataset.py`)

The central coordinator that:
- Manages parallel execution of all data extraction agents
- Uses Ray to distribute work across the Kubernetes cluster
- Monitors progress and handles failures gracefully
- Validates data quality and balances languages
- Integrates with S3 storage and training pipeline
- Creates comprehensive metrics and reporting

**Key Features:**
- **Distributed Processing**: Ray-based parallel execution across cluster nodes
- **Quality Validation**: Configurable quality thresholds and syntax validation
- **Language Balancing**: Ensures balanced representation across programming languages
- **Fault Tolerance**: Retry mechanisms and graceful error handling
- **Progress Monitoring**: Real-time progress tracking with ETAs
- **S3 Integration**: Seamless upload and storage of processed datasets

### 2. Kubernetes Infrastructure

#### CronJob (`k8s/code-dataset-orchestration-cronjob.yaml`)
- **Schedule**: Weekly runs (Sundays at 2 AM)
- **Resource Allocation**: 4-8GB RAM, 2-4 CPU cores
- **Service Account**: Proper RBAC permissions for cluster access
- **Configuration**: ConfigMap-based settings for easy updates

#### Monitoring Dashboard (`k8s/orchestration-monitoring-dashboard.yaml`)
- **Metrics Exporter**: Custom Prometheus metrics from MLflow/Aim
- **Grafana Dashboard**: Visual monitoring of orchestration progress
- **Service Monitor**: Integration with Prometheus for metric collection

### 3. Enhanced Training Integration (`scripts/train_with_orchestrated_dataset.py`)

Enhanced training script that:
- **Auto-Discovery**: Automatically finds latest orchestrated dataset
- **Curriculum Learning**: Progressive training on quality-ranked samples
- **Enhanced Metrics**: Language distribution and quality score tracking
- **Seamless Integration**: Drop-in replacement for existing training scripts

### 4. Deployment System (`scripts/deploy_orchestration_system.sh`)

Automated deployment script that:
- Deploys Ray cluster infrastructure
- Sets up orchestration CronJobs and monitoring
- Runs initial dataset creation
- Provides access URLs and monitoring instructions

## Dataset Transformation Pipeline

### Input: Current Dataset (486MB)
- **Size**: ~486MB mostly Python code
- **Languages**: Primarily Python with some mixed content
- **Quality**: Variable quality, not optimized for training
- **Structure**: Unorganized file collection

### Output: Orchestrated Dataset (8-10GB)
- **Size**: 8-10GB balanced multilingual corpus
- **Languages**: 20+ programming languages with balanced representation
- **Quality**: High-quality samples (score ≥ 0.7) with syntax validation
- **Structure**: Organized, indexed, and optimized for training

### Transformation Process

1. **Discovery Phase**
   - Scan Learn X courses and exercises
   - Fetch Rosetta Code problems and solutions
   - Clone high-quality GitHub repositories
   - Index all available source files

2. **Parallel Processing Phase**
   - Distribute work across Ray cluster workers
   - Process files in configurable chunks (500-1000 files each)
   - Apply quality validation and syntax checking
   - Extract metadata (language, complexity, educational value)

3. **Quality Validation Phase**
   - Syntax validation for each programming language
   - Code complexity analysis (minimum viable complexity)
   - Educational value detection (tutorials, examples)
   - Duplicate detection and removal

4. **Balancing Phase**
   - Language distribution balancing (3-20% per language)
   - Quality score distribution optimization
   - Size targeting (reach 8-10GB total)
   - Final compilation and indexing

5. **Upload and Integration Phase**
   - Upload to S3 storage (SeaweedFS)
   - Create searchable index
   - Generate metadata and quality reports
   - Integration with training pipeline

## Configuration

### Target Languages
```yaml
target_languages:
  - python        # 15-20% of dataset
  - javascript    # 15-20% of dataset
  - typescript    # 8-12% of dataset
  - java          # 10-15% of dataset
  - cpp           # 8-12% of dataset
  - c             # 5-8% of dataset
  - csharp        # 5-8% of dataset
  - go            # 5-8% of dataset
  - rust          # 5-8% of dataset
  - ruby          # 3-5% of dataset
  - php           # 3-5% of dataset
  - swift         # 3-5% of dataset
  - kotlin        # 3-5% of dataset
  - scala         # 3-5% of dataset
  - r             # 3-5% of dataset
  - julia         # 3-5% of dataset
  - clojure       # 3-5% of dataset
  - haskell       # 3-5% of dataset
  - ocaml         # 3-5% of dataset
  - erlang        # 3-5% of dataset
  - elixir        # 3-5% of dataset
```

### Quality Thresholds
- **Minimum Quality Score**: 0.7 (configurable)
- **Minimum Lines**: 5 lines per sample
- **Maximum Lines**: 1000 lines per sample
- **Syntax Validation**: Required for all samples
- **Educational Value**: Prioritize tutorial and example code

### Processing Configuration
- **Chunk Size**: 500-1000 files per processing unit
- **Max Workers**: 12-16 parallel workers
- **Retry Attempts**: 3 attempts for failed files
- **Timeout**: 6-12 hours maximum runtime
- **Memory**: 4-8GB per worker

## Usage

### 1. Deploy the System

```bash
# Deploy the complete orchestration system
./scripts/deploy_orchestration_system.sh
```

This will:
- Ensure Ray cluster is running
- Deploy CronJob for weekly updates
- Set up monitoring dashboard
- Run initial dataset creation
- Provide access URLs and instructions

### 2. Monitor Progress

#### Ray Dashboard
```bash
# Check Ray cluster status
kubectl get pods -n ray-cluster

# Access Ray dashboard
open http://<gpu-host>:30265
```

#### MLflow Tracking
```bash
# View experiment progress
open http://<gpu-host>:30500
```

#### Orchestration Logs
```bash
# Watch current orchestration job
kubectl logs -f job/code-dataset-orchestration-manual-<timestamp> -n ray-cluster

# View CronJob status
kubectl get cronjobs -n ray-cluster
```

### 3. Train with Orchestrated Dataset

```bash
# Use the enhanced training script
python scripts/train_with_orchestrated_dataset.py \
    --config full \
    --max-steps 50000 \
    --curriculum-learning \
    --experiment-name mnemosyne_orchestrated_training
```

### 4. Manual Orchestration

```bash
# Trigger manual orchestration
kubectl create job \
    --from=cronjob/code-dataset-orchestration \
    manual-orchestration-$(date +%s) \
    -n ray-cluster

# Monitor the job
kubectl logs -f job/manual-orchestration-<timestamp> -n ray-cluster
```

## Monitoring and Metrics

### Key Performance Indicators

1. **Processing Rate**
   - Target: 100+ MB/hour sustained processing
   - Files per second throughput
   - Ray cluster resource utilization

2. **Quality Metrics**
   - Average quality score (target: >0.75)
   - Syntax validation pass rate (target: >95%)
   - Language distribution balance

3. **System Health**
   - Ray cluster uptime and stability
   - Storage usage and upload rates
   - Error rates and retry success

### Grafana Dashboard

The system includes a comprehensive Grafana dashboard that shows:
- Real-time processing progress
- Language distribution pie charts
- Quality score distributions
- Ray cluster resource usage
- Storage and upload metrics
- Pipeline health indicators

### Alert Conditions

Alerts are configured for:
- Processing rate drops below 50 MB/hour
- Quality score average drops below 0.7
- Ray cluster node failures
- Storage quota approaching limits
- Job failures or timeouts

## Integration with Training Pipeline

The orchestrated dataset seamlessly integrates with the existing Mnemosyne training infrastructure:

### Enhanced Data Module
- **Auto-Discovery**: Automatically finds latest orchestrated dataset
- **Quality-Aware Sampling**: Can prioritize high-quality samples
- **Language-Balanced Batching**: Ensures diverse language representation in batches
- **Curriculum Learning**: Progressive training from high to lower quality samples

### Training Enhancements
- **Metadata Logging**: Track language distribution and quality in experiments
- **Dynamic Dataset Updates**: Automatically switch to newer orchestrated datasets
- **Improved Evaluation**: Language-specific evaluation metrics

### Example Training Configuration
```python
# Enhanced training with orchestrated dataset
trainer = EnhancedProductionTrainer(
    config_name="full",
    experiment_name="mnemosyne_orchestrated_multilingual",
    dataset_path="s3://mnemosyne-data/code-datasets/latest/index.json"
)

# Train with curriculum learning
final_checkpoint = trainer.train_with_orchestrated_data(
    max_steps=50000,
    use_curriculum_learning=True,
    eval_steps=1000,
    save_steps=5000
)
```

## Performance Targets

### Dataset Metrics
- **Size**: 8-10GB total corpus
- **Languages**: 20+ programming languages
- **Quality**: Average score ≥ 0.75
- **Balance**: No single language >20%, all major languages ≥3%

### Processing Performance
- **Throughput**: 100+ MB/hour sustained
- **Efficiency**: ≥80% file success rate
- **Utilization**: 70-90% Ray cluster resource usage
- **Latency**: Weekly updates complete within 12 hours

### Training Improvements
- **Perplexity**: 25-75% reduction vs baseline
- **Speed**: 100+ tokens/sec generation
- **Quality**: MAUVE score >0.95
- **Diversity**: Improved cross-language code understanding

## Troubleshooting

### Common Issues

1. **Ray Cluster Connection Failed**
   ```bash
   # Check Ray cluster status
   kubectl get pods -n ray-cluster

   # Restart Ray head if needed
   kubectl rollout restart deployment/sedd-ray-head -n ray-cluster
   ```

2. **S3 Upload Failures**
   ```bash
   # Check SeaweedFS status
   kubectl get pods -n seaweedfs

   # Test S3 connectivity
   python -c "import boto3; print('S3 OK')"
   ```

3. **Quality Validation Failures**
   ```bash
   # Check orchestration logs for error patterns
   kubectl logs deployment/code-dataset-orchestration -n ray-cluster

   # Adjust quality thresholds in ConfigMap
   kubectl edit configmap orchestration-config -n ray-cluster
   ```

4. **Memory Issues**
   ```bash
   # Monitor resource usage
   kubectl top pods -n ray-cluster

   # Reduce chunk size or increase worker memory
   kubectl edit cronjob code-dataset-orchestration -n ray-cluster
   ```

### Log Analysis

Important log patterns to monitor:
- `📊 Progress:` - Processing progress updates
- `❌ Chunk processing failed:` - Individual chunk failures
- `⚖️ Balancing dataset` - Dataset balancing phase
- `✅ Final dataset uploaded` - Successful completion

### Configuration Updates

To update orchestration configuration:
```bash
# Edit the ConfigMap
kubectl edit configmap orchestration-config -n ray-cluster

# Restart CronJob to pick up changes
kubectl patch cronjob code-dataset-orchestration -n ray-cluster -p '{"spec":{"suspend":true}}'
kubectl patch cronjob code-dataset-orchestration -n ray-cluster -p '{"spec":{"suspend":false}}'
```

## Future Enhancements

### Planned Improvements

1. **Dynamic Language Selection**
   - ML-based language importance scoring
   - Adaptive language balancing based on training progress
   - User feedback integration for language preferences

2. **Advanced Quality Metrics**
   - Code complexity analysis (cyclomatic complexity)
   - Readability scoring (comment density, naming conventions)
   - Educational value detection (step-by-step tutorials)

3. **Real-time Dataset Updates**
   - Streaming updates for high-velocity sources
   - Incremental processing for new content
   - Version control for dataset changes

4. **Enhanced Monitoring**
   - Predictive alerts for system issues
   - Cost optimization recommendations
   - Performance trend analysis

### Integration Roadmap

- **Q2 2024**: Basic orchestration system deployment
- **Q3 2024**: Advanced quality metrics and curriculum learning
- **Q4 2024**: Real-time updates and streaming processing
- **Q1 2025**: ML-driven optimization and autonomous operation

## Conclusion

The Code Dataset Orchestration System represents a significant advancement in our data pipeline, transforming a small, imbalanced dataset into a large, high-quality, multilingual corpus optimized for training our Mnemosyne diffusion model. Through distributed processing, quality validation, and intelligent balancing, we achieve both scale and quality necessary for effective model training.

The system's integration with our existing Kubernetes infrastructure ensures reliability and scalability, while comprehensive monitoring provides visibility into every aspect of the pipeline. With automated weekly updates and seamless training integration, the orchestration system provides a solid foundation for continuous improvement of our code generation capabilities.
