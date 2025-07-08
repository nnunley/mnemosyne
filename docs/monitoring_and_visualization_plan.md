# Monitoring and Visualization Plan for Mercury-SEDD Development

## Overview

This document outlines a comprehensive monitoring strategy using TensorBoard, Weights & Biases (W&B), and Ray Dashboard to track progress during the Mercury-SEDD diffusion model development.

## Monitoring Stack

### 1. TensorBoard (Primary - Local Development)
- Real-time loss tracking
- Model architecture visualization
- Gradient flow analysis
- Memory profiling
- Custom metrics

### 2. Weights & Biases (Primary - Experiment Tracking)
- Hyperparameter tracking
- Model versioning
- Collaborative experiment comparison
- Automated alerts
- Report generation

### 3. Ray Dashboard (Distributed Training)
- Cluster resource utilization
- Job progress tracking
- GPU/CPU monitoring
- Worker health status

## Implementation Guide

### Phase 1: TensorBoard Setup

#### Installation and Configuration
```bash
# Add to requirements.txt
tensorboard==2.15.0
torch-tb-profiler==0.4.3
tensorboardX==2.6

# Create logging directory structure
mkdir -p logs/{train,val,test,profile}
```

#### Integration with Training Code
```python
# src/training/monitoring.py
from torch.utils.tensorboard import SummaryWriter
import torch.profiler
from datetime import datetime

class TrainingMonitor:
    def __init__(self, log_dir="logs", experiment_name=None):
        if experiment_name is None:
            experiment_name = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.writer = SummaryWriter(f"{log_dir}/train/{experiment_name}")
        self.val_writer = SummaryWriter(f"{log_dir}/val/{experiment_name}")
        self.step = 0

    def log_scalars(self, metrics, step=None, phase="train"):
        """Log scalar metrics to TensorBoard."""
        writer = self.writer if phase == "train" else self.val_writer
        step = step or self.step

        for name, value in metrics.items():
            writer.add_scalar(name, value, step)

    def log_histograms(self, model, step=None):
        """Log parameter and gradient histograms."""
        step = step or self.step

        for name, param in model.named_parameters():
            if param.grad is not None:
                self.writer.add_histogram(f"gradients/{name}", param.grad, step)
                self.writer.add_histogram(f"parameters/{name}", param, step)

    def log_model_graph(self, model, sample_input):
        """Log model architecture."""
        self.writer.add_graph(model, sample_input)

    def log_images(self, images, tag, step=None):
        """Log image grids for visualization."""
        step = step or self.step
        self.writer.add_images(tag, images, step)

    def profile_step(self, model, batch, device):
        """Profile a training step."""
        activities = [
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]

        with torch.profiler.profile(
            activities=activities,
            record_shapes=True,
            profile_memory=True,
            with_stack=True
        ) as prof:
            with torch.profiler.record_function("model_forward"):
                output = model(batch)

        # Save profiling results
        prof.export_chrome_trace(f"logs/profile/trace_{self.step}.json")

        # Log to TensorBoard
        self.writer.add_text(
            "profiling/memory",
            prof.key_averages().table(sort_by="self_cuda_memory_usage", row_limit=10),
            self.step
        )
```

#### Custom Metrics for Diffusion Models
```python
# src/training/diffusion_metrics.py
class DiffusionMetrics:
    """Custom metrics for diffusion model monitoring."""

    @staticmethod
    def log_noise_schedule(monitor, scheduler, num_steps=1000):
        """Visualize noise schedule parameters."""
        timesteps = torch.linspace(0, 1, num_steps)

        # For different schedule types
        for schedule_type in ["uniform", "absorb"]:
            betas = []
            alphas = []

            for t in timesteps:
                beta = scheduler.get_beta(t, schedule_type)
                alpha = scheduler.get_alpha(t, schedule_type)
                betas.append(beta)
                alphas.append(alpha)

            monitor.writer.add_histogram(f"schedule/{schedule_type}/betas",
                                        torch.tensor(betas), 0)
            monitor.writer.add_histogram(f"schedule/{schedule_type}/alphas",
                                        torch.tensor(alphas), 0)

    @staticmethod
    def log_generation_quality(monitor, samples, step):
        """Log generation quality metrics."""
        metrics = {
            "generation/diversity": calculate_diversity(samples),
            "generation/perplexity": calculate_perplexity(samples),
            "generation/bleu": calculate_bleu(samples),
        }
        monitor.log_scalars(metrics, step)

    @staticmethod
    def log_score_entropy_components(monitor, loss_components, step):
        """Log score entropy loss breakdown."""
        components = {
            "loss/score_entropy": loss_components['total'],
            "loss/kl_term": loss_components['kl'],
            "loss/entropy_term": loss_components['entropy'],
            "loss/regularization": loss_components['reg'],
        }
        monitor.log_scalars(components, step)
```

### Phase 2: Weights & Biases Integration

#### Setup and Configuration
```python
# src/training/wandb_integration.py
import wandb
from typing import Dict, Any

class WandBTracker:
    def __init__(self, project_name="mercury-sedd", config=None):
        self.run = wandb.init(
            project=project_name,
            config=config,
            tags=["diffusion", "code-generation", "sedd"],
            notes="Mercury-SEDD integration experiment"
        )

        # Define custom metrics
        wandb.define_metric("epoch")
        wandb.define_metric("train/*", step_metric="epoch")
        wandb.define_metric("val/*", step_metric="epoch")

        # Set up alerts
        self.setup_alerts()

    def setup_alerts(self):
        """Configure automated alerts."""
        wandb.alert(
            title="Training Divergence",
            text="Loss has increased by more than 50% in the last 100 steps",
            level=wandb.AlertLevel.ERROR,
            wait_duration=300
        )

        wandb.alert(
            title="Memory Warning",
            text="GPU memory usage exceeded 90%",
            level=wandb.AlertLevel.WARN,
            wait_duration=60
        )

    def log_metrics(self, metrics: Dict[str, Any], step: int):
        """Log metrics to W&B."""
        wandb.log(metrics, step=step)

    def log_model(self, model_path: str, aliases: list = None):
        """Log model checkpoint."""
        artifact = wandb.Artifact(
            name="mercury-sedd-model",
            type="model",
            metadata={"framework": "pytorch", "architecture": "diffusion"}
        )
        artifact.add_file(model_path)
        self.run.log_artifact(artifact, aliases=aliases or ["latest"])

    def log_code(self):
        """Log code for reproducibility."""
        wandb.run.log_code("src/")

    def create_report(self):
        """Generate automated report."""
        report = wandb.Report(
            project=self.run.project,
            title="Mercury-SEDD Training Progress",
            description="Automated training analysis"
        )

        # Add visualizations
        report.blocks = [
            wandb.reports.LinePlot(
                title="Loss Curves",
                x="epoch",
                y=["train/loss", "val/loss"]
            ),
            wandb.reports.ScalarChart(
                title="Performance Metrics",
                metric="val/perplexity"
            ),
            wandb.reports.ParameterImportance(
                title="Hyperparameter Importance"
            )
        ]

        report.save()
```

#### Experiment Tracking Configuration
```python
# configs/wandb_config.yaml
wandb:
  project: mercury-sedd
  entity: your-team-name

  sweep_config:
    method: bayes
    metric:
      name: val/perplexity
      goal: minimize

    parameters:
      learning_rate:
        distribution: log_uniform_values
        min: 1e-5
        max: 1e-3

      batch_size:
        values: [8, 16, 32, 64]

      schedule_type:
        values: ["uniform", "absorb"]

      hidden_size:
        values: [256, 512, 768]

      num_heads:
        values: [8, 12, 16]

      loss_type:
        values: ["score_entropy", "cross_entropy"]

    early_terminate:
      type: hyperband
      min_iter: 10
      eta: 3
```

### Phase 3: Ray Dashboard Integration

#### Ray Monitoring Setup
```python
# src/training/ray_monitor.py
import ray
from ray import train
from ray.train import Checkpoint
import psutil
import GPUtil

@ray.remote
class MetricsActor:
    """Actor for collecting system metrics across the cluster."""

    def __init__(self):
        self.metrics_history = []

    def collect_metrics(self):
        """Collect system metrics from all nodes."""
        # CPU metrics
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()

        # GPU metrics
        gpus = GPUtil.getGPUs()
        gpu_metrics = []
        for gpu in gpus:
            gpu_metrics.append({
                "id": gpu.id,
                "name": gpu.name,
                "load": gpu.load * 100,
                "memory_used": gpu.memoryUsed,
                "memory_total": gpu.memoryTotal,
                "temperature": gpu.temperature
            })

        metrics = {
            "timestamp": time.time(),
            "cpu_percent": cpu_percent,
            "memory_percent": memory.percent,
            "memory_available_gb": memory.available / (1024**3),
            "gpus": gpu_metrics
        }

        self.metrics_history.append(metrics)
        return metrics

    def get_history(self):
        return self.metrics_history

class RayTrainingMonitor:
    """Monitor for Ray distributed training."""

    def __init__(self):
        self.metrics_actor = MetricsActor.remote()
        self.tb_monitor = TrainingMonitor()
        self.wandb_tracker = WandBTracker()

    def training_loop(self, config):
        """Training loop with comprehensive monitoring."""

        def train_func(config):
            # Initialize model and data
            model = MercuryModel(config)

            for epoch in range(config["num_epochs"]):
                # Collect system metrics
                system_metrics = ray.get(
                    self.metrics_actor.collect_metrics.remote()
                )

                # Training step
                train_metrics = train_epoch(model, train_loader)
                val_metrics = validate(model, val_loader)

                # Log to all platforms
                all_metrics = {
                    **train_metrics,
                    **val_metrics,
                    **system_metrics
                }

                # TensorBoard
                self.tb_monitor.log_scalars(all_metrics, epoch)

                # W&B
                self.wandb_tracker.log_metrics(all_metrics, epoch)

                # Ray Train
                train.report(all_metrics)

                # Save checkpoint if best
                if val_metrics["perplexity"] < best_perplexity:
                    checkpoint = Checkpoint.from_dict({
                        "epoch": epoch,
                        "model_state": model.state_dict(),
                        "metrics": all_metrics
                    })
                    train.report(all_metrics, checkpoint=checkpoint)

        # Launch training
        trainer = TorchTrainer(
            train_func,
            scaling_config=ScalingConfig(num_workers=2, use_gpu=True),
            run_config=train.RunConfig(
                name="mercury-sedd-experiment",
                storage_path="/tmp/ray_results",
                checkpoint_config=train.CheckpointConfig(
                    num_to_keep=3,
                    checkpoint_score_attribute="perplexity",
                    checkpoint_score_order="min"
                )
            )
        )

        return trainer.fit()
```

### Phase 4: Unified Dashboard

#### Creating a Unified Monitoring Dashboard
```python
# src/monitoring/unified_dashboard.py
from flask import Flask, render_template, jsonify
import threading
import time

class UnifiedDashboard:
    """Web dashboard aggregating all monitoring sources."""

    def __init__(self, tb_logdir, wandb_project, ray_address):
        self.app = Flask(__name__)
        self.tb_logdir = tb_logdir
        self.wandb_project = wandb_project
        self.ray_address = ray_address

        self.setup_routes()
        self.start_data_collection()

    def setup_routes(self):
        @self.app.route('/')
        def index():
            return render_template('dashboard.html')

        @self.app.route('/api/metrics')
        def get_metrics():
            return jsonify({
                'tensorboard': self.get_tb_metrics(),
                'wandb': self.get_wandb_metrics(),
                'ray': self.get_ray_metrics(),
                'custom': self.get_custom_metrics()
            })

    def get_custom_metrics(self):
        """Calculate custom diffusion-specific metrics."""
        return {
            'noise_schedule_entropy': self.calculate_schedule_entropy(),
            'generation_diversity': self.calculate_generation_diversity(),
            'score_stability': self.calculate_score_stability(),
            'memory_efficiency': self.calculate_memory_efficiency()
        }

    def run(self, host='0.0.0.0', port=5000):
        self.app.run(host=host, port=port)
```

#### Dashboard HTML Template
```html
<!-- templates/dashboard.html -->
<!DOCTYPE html>
<html>
<head>
    <title>Mercury-SEDD Training Dashboard</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        .metric-card {
            border: 1px solid #ddd;
            padding: 15px;
            margin: 10px;
            border-radius: 5px;
        }
        .chart-container {
            width: 45%;
            display: inline-block;
            margin: 10px;
        }
    </style>
</head>
<body>
    <h1>Mercury-SEDD Training Dashboard</h1>

    <div id="overview">
        <h2>Training Overview</h2>
        <div class="metric-card">
            <h3>Current Epoch: <span id="current-epoch">0</span></h3>
            <h3>Training Loss: <span id="train-loss">0.0</span></h3>
            <h3>Validation Perplexity: <span id="val-perplexity">0.0</span></h3>
            <h3>Tokens/sec: <span id="tokens-per-sec">0</span></h3>
        </div>
    </div>

    <div id="charts">
        <div class="chart-container">
            <div id="loss-chart"></div>
        </div>
        <div class="chart-container">
            <div id="perplexity-chart"></div>
        </div>
        <div class="chart-container">
            <div id="gpu-usage-chart"></div>
        </div>
        <div class="chart-container">
            <div id="generation-quality-chart"></div>
        </div>
    </div>

    <script>
        // Update metrics every 5 seconds
        setInterval(updateMetrics, 5000);

        function updateMetrics() {
            fetch('/api/metrics')
                .then(response => response.json())
                .then(data => {
                    updateOverview(data);
                    updateCharts(data);
                });
        }

        function updateCharts(data) {
            // Loss chart
            Plotly.newPlot('loss-chart', [{
                x: data.tensorboard.epochs,
                y: data.tensorboard.train_loss,
                name: 'Train Loss',
                type: 'scatter'
            }, {
                x: data.tensorboard.epochs,
                y: data.tensorboard.val_loss,
                name: 'Val Loss',
                type: 'scatter'
            }], {title: 'Loss Curves'});

            // Add more charts...
        }
    </script>
</body>
</html>
```

## Monitoring Best Practices

### 1. Key Metrics to Track

#### Training Metrics
- Loss (total, components)
- Learning rate
- Gradient norms
- Parameter updates

#### Model-Specific Metrics
- Score entropy components
- Transition matrix properties
- Sampling efficiency
- Generation quality (BLEU, perplexity)

#### System Metrics
- GPU utilization
- Memory usage
- Batch processing time
- Data loading time

### 2. Alerting Rules

```python
# src/monitoring/alerts.py
class AlertManager:
    def __init__(self, slack_webhook=None, email_config=None):
        self.alerts = {
            'loss_explosion': {
                'condition': lambda m: m['loss'] > 1000,
                'message': 'Loss has exploded! Current value: {loss}',
                'severity': 'critical'
            },
            'memory_warning': {
                'condition': lambda m: m['gpu_memory_percent'] > 90,
                'message': 'High GPU memory usage: {gpu_memory_percent}%',
                'severity': 'warning'
            },
            'slow_training': {
                'condition': lambda m: m['tokens_per_sec'] < 50,
                'message': 'Training speed below threshold: {tokens_per_sec} tok/s',
                'severity': 'info'
            }
        }

    def check_alerts(self, metrics):
        for alert_name, alert_config in self.alerts.items():
            if alert_config['condition'](metrics):
                self.send_alert(
                    alert_config['message'].format(**metrics),
                    alert_config['severity']
                )
```

### 3. Experiment Comparison

```python
# src/monitoring/experiment_compare.py
def compare_experiments(experiment_ids):
    """Generate comparison report for multiple experiments."""

    # Load metrics from TensorBoard
    tb_data = load_tensorboard_data(experiment_ids)

    # Load from W&B
    wandb_data = load_wandb_data(experiment_ids)

    # Generate comparison plots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Loss comparison
    for exp_id in experiment_ids:
        axes[0, 0].plot(tb_data[exp_id]['loss'], label=exp_id)
    axes[0, 0].set_title('Loss Comparison')
    axes[0, 0].legend()

    # Save report
    plt.savefig('experiments_comparison.png')

    # Generate markdown report
    generate_markdown_report(tb_data, wandb_data)
```

## Quick Start Commands

```bash
# Start TensorBoard
tensorboard --logdir=logs --port=6006

# Start W&B sweep
wandb sweep configs/wandb_config.yaml
wandb agent <sweep-id>

# Access Ray Dashboard
ray dashboard  # Opens at localhost:8265

# Launch unified dashboard
python -m src.monitoring.unified_dashboard

# Generate experiment report
python scripts/generate_report.py --experiments exp1,exp2,exp3
```

## Integration with CI/CD

```yaml
# .github/workflows/monitoring.yml
name: Training Monitoring
on:
  schedule:
    - cron: '0 */6 * * *'  # Every 6 hours

jobs:
  check-training:
    runs-on: ubuntu-latest
    steps:
      - name: Check training metrics
        run: |
          python scripts/check_training_health.py

      - name: Generate report
        run: |
          python scripts/generate_daily_report.py

      - name: Upload to S3
        run: |
          aws s3 cp reports/ s3://mercury-sedd-reports/ --recursive
```

## Cost Monitoring

```python
# src/monitoring/cost_tracker.py
class CostTracker:
    """Track training costs across different platforms."""

    GPU_COSTS = {
        'H100': 3.50,  # per hour
        'A100': 2.10,
        'V100': 0.90,
        'M2': 0.00,    # Local
    }

    def calculate_training_cost(self, duration_hours, gpu_type, num_gpus):
        return duration_hours * self.GPU_COSTS.get(gpu_type, 0) * num_gpus
```

---

This comprehensive monitoring plan ensures complete visibility into the Mercury-SEDD development process, enabling rapid iteration and optimization.
