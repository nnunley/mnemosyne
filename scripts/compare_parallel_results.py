#!/usr/bin/env python3
"""
Compare Results from Parallel Experiments
=========================================

Analyze and visualize results from parallel GPU experiments.
Compare perplexity, loss, training time, and other metrics.

Usage:
    python compare_parallel_results.py --experiment-suite=pma_comparison
    python compare_parallel_results.py --mlflow-experiment="sedd_pma_perplexity"
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import pandas as pd
import numpy as np

# Add project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import mlflow
    import mlflow.pytorch
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    print("⚠️  MLflow not available - using log files only")

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOT_AVAILABLE = True
except ImportError:
    PLOT_AVAILABLE = False
    print("⚠️  Matplotlib not available - text output only")


@dataclass
class ExperimentResult:
    """Results from a single experiment."""
    
    name: str
    gpu_id: int
    config: Dict[str, Any]
    metrics: Dict[str, float]
    history: Dict[str, List[float]]
    runtime: float
    early_exit: bool = False
    exit_reason: str = ""


class ParallelResultsAnalyzer:
    """Analyze results from parallel experiments."""
    
    def __init__(self, mlflow_uri: Optional[str] = None):
        self.mlflow_uri = mlflow_uri or os.environ.get(
            "MLFLOW_TRACKING_URI", 
            "http://<gpu-host>:30500"
        )
        
        if MLFLOW_AVAILABLE and self.mlflow_uri:
            mlflow.set_tracking_uri(self.mlflow_uri)
    
    def load_mlflow_results(self, experiment_name: str) -> List[ExperimentResult]:
        """Load results from MLflow."""
        
        if not MLFLOW_AVAILABLE:
            print("❌ MLflow not available")
            return []
        
        results = []
        
        # Get experiment
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if not experiment:
            print(f"❌ Experiment '{experiment_name}' not found")
            return []
        
        # Get runs
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["start_time DESC"]
        )
        
        print(f"📊 Found {len(runs)} runs in experiment '{experiment_name}'")
        
        for _, run in runs.iterrows():
            # Extract GPU ID from run name if available
            gpu_id = -1
            if 'gpu' in run['tags.mlflow.runName']:
                try:
                    gpu_id = int(run['tags.mlflow.runName'].split('gpu')[-1])
                except:
                    pass
            
            # Get metrics history
            client = mlflow.tracking.MlflowClient()
            
            # Key metrics to track
            metric_names = [
                'loss', 'perplexity/current', 'perplexity/best',
                'pma/global_step', 'learning_rate'
            ]
            
            history = {}
            for metric_name in metric_names:
                try:
                    metric_history = client.get_metric_history(
                        run['run_id'], 
                        metric_name
                    )
                    history[metric_name] = [m.value for m in metric_history]
                except:
                    history[metric_name] = []
            
            # Build result
            result = ExperimentResult(
                name=run['tags.mlflow.runName'],
                gpu_id=gpu_id,
                config={
                    'perplexity_threshold': float(run.get('params.perplexity_threshold', 15.0)),
                    'pma_enabled': run.get('params.pma_enabled', 'true').lower() == 'true',
                    'learning_rate': float(run.get('params.learning_rate', 5e-4)),
                },
                metrics={
                    'final_loss': run.get('metrics.loss', np.nan),
                    'best_perplexity': run.get('metrics.perplexity/best', np.nan),
                    'final_perplexity': run.get('metrics.perplexity/final', np.nan),
                    'total_steps': int(run.get('metrics.total_steps', 0)),
                },
                history=history,
                runtime=(run['end_time'] - run['start_time']).total_seconds() if run['end_time'] else 0,
                early_exit=run.get('metrics.early_exit', False),
                exit_reason=run.get('metrics.exit_reason', ''),
            )
            
            results.append(result)
        
        return results
    
    def load_log_results(self, log_dir: str = "logs/parallel_experiments") -> List[ExperimentResult]:
        """Load results from log files."""
        
        results = []
        log_path = Path(log_dir)
        
        if not log_path.exists():
            print(f"❌ Log directory not found: {log_dir}")
            return []
        
        # Parse each log file
        for log_file in log_path.glob("*.log"):
            # Extract experiment name from filename
            name = log_file.stem.split('_')[0]
            
            # Parse log for metrics
            metrics = {}
            history = {'loss': [], 'perplexity': []}
            
            with open(log_file) as f:
                for line in f:
                    # Look for loss values
                    if 'loss=' in line:
                        try:
                            loss = float(line.split('loss=')[1].split()[0].rstrip(','))
                            history['loss'].append(loss)
                            metrics['final_loss'] = loss
                        except:
                            pass
                    
                    # Look for perplexity
                    if 'perplexity=' in line:
                        try:
                            perp = float(line.split('perplexity=')[1].split()[0].rstrip(','))
                            history['perplexity'].append(perp)
                            metrics['final_perplexity'] = perp
                            if 'best_perplexity' not in metrics or perp < metrics['best_perplexity']:
                                metrics['best_perplexity'] = perp
                        except:
                            pass
                    
                    # Look for early exit
                    if 'early exit triggered' in line.lower():
                        metrics['early_exit'] = True
                        metrics['exit_reason'] = line.strip()
            
            # Create result
            result = ExperimentResult(
                name=name,
                gpu_id=-1,  # Unknown from logs
                config={},  # Unknown from logs
                metrics=metrics,
                history=history,
                runtime=0,  # Unknown from logs
                early_exit=metrics.get('early_exit', False),
                exit_reason=metrics.get('exit_reason', ''),
            )
            
            results.append(result)
        
        return results
    
    def compare_results(self, results: List[ExperimentResult]):
        """Compare and analyze results."""
        
        if not results:
            print("❌ No results to compare")
            return
        
        print("\n" + "="*80)
        print("📊 EXPERIMENT COMPARISON")
        print("="*80)
        
        # Summary table
        summary_data = []
        for r in results:
            summary_data.append({
                'Experiment': r.name,
                'GPU': r.gpu_id,
                'Final Loss': f"{r.metrics.get('final_loss', np.nan):.4f}",
                'Best Perplexity': f"{r.metrics.get('best_perplexity', np.nan):.2f}",
                'Final Perplexity': f"{r.metrics.get('final_perplexity', np.nan):.2f}",
                'Steps': r.metrics.get('total_steps', 0),
                'Runtime (s)': f"{r.runtime:.1f}",
                'Early Exit': '✓' if r.early_exit else '✗',
            })
        
        df = pd.DataFrame(summary_data)
        print("\n📋 Summary Table:")
        print(df.to_string(index=False))
        
        # Best performer analysis
        print("\n🏆 Best Performers:")
        
        # Best final loss
        best_loss_idx = df['Final Loss'].astype(float).idxmin()
        print(f"   Best Loss: {df.iloc[best_loss_idx]['Experiment']} "
              f"(Loss: {df.iloc[best_loss_idx]['Final Loss']})")
        
        # Best perplexity
        best_perp_idx = df['Best Perplexity'].astype(float).idxmin()
        print(f"   Best Perplexity: {df.iloc[best_perp_idx]['Experiment']} "
              f"(Perplexity: {df.iloc[best_perp_idx]['Best Perplexity']})")
        
        # Fastest
        if any(r.runtime > 0 for r in results):
            fastest_idx = df['Runtime (s)'].astype(float).idxmin()
            print(f"   Fastest: {df.iloc[fastest_idx]['Experiment']} "
                  f"(Runtime: {df.iloc[fastest_idx]['Runtime (s)']}s)")
        
        # Early exit analysis
        early_exits = [r for r in results if r.early_exit]
        if early_exits:
            print(f"\n⚠️  Early Exits: {len(early_exits)}/{len(results)}")
            for r in early_exits:
                print(f"   - {r.name}: {r.exit_reason}")
        
        # Plot if available
        if PLOT_AVAILABLE and any(r.history for r in results):
            self.plot_comparisons(results)
    
    def plot_comparisons(self, results: List[ExperimentResult]):
        """Create comparison plots."""
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Parallel Experiment Comparison', fontsize=16)
        
        # Loss curves
        ax = axes[0, 0]
        for r in results:
            if 'loss' in r.history and r.history['loss']:
                ax.plot(r.history['loss'], label=r.name, alpha=0.8)
        ax.set_xlabel('Step')
        ax.set_ylabel('Loss')
        ax.set_title('Training Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Perplexity curves
        ax = axes[0, 1]
        for r in results:
            perp_key = 'perplexity/current' if 'perplexity/current' in r.history else 'perplexity'
            if perp_key in r.history and r.history[perp_key]:
                ax.plot(r.history[perp_key], label=r.name, alpha=0.8)
        ax.set_xlabel('Step')
        ax.set_ylabel('Perplexity')
        ax.set_title('Perplexity Evolution')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Final metrics bar chart
        ax = axes[1, 0]
        names = [r.name for r in results]
        final_perplexities = [r.metrics.get('best_perplexity', np.nan) for r in results]
        
        bars = ax.bar(names, final_perplexities)
        # Color by early exit
        for i, (bar, r) in enumerate(zip(bars, results)):
            if r.early_exit:
                bar.set_color('orange')
            else:
                bar.set_color('green')
        
        ax.set_ylabel('Best Perplexity')
        ax.set_title('Best Perplexity by Experiment')
        ax.tick_params(axis='x', rotation=45)
        
        # Runtime comparison
        ax = axes[1, 1]
        runtimes = [r.runtime for r in results if r.runtime > 0]
        if runtimes:
            names = [r.name for r in results if r.runtime > 0]
            ax.bar(names, runtimes)
            ax.set_ylabel('Runtime (seconds)')
            ax.set_title('Training Time Comparison')
            ax.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        # Save plot
        output_path = Path("results/parallel_comparison.png")
        output_path.parent.mkdir(exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"\n📊 Plots saved to: {output_path}")
        
        plt.show()
    
    def generate_report(self, results: List[ExperimentResult], output_file: str = "results/parallel_report.md"):
        """Generate a markdown report."""
        
        output_path = Path(output_file)
        output_path.parent.mkdir(exist_ok=True)
        
        with open(output_path, 'w') as f:
            f.write("# Parallel Experiments Report\n\n")
            f.write(f"Total Experiments: {len(results)}\n\n")
            
            # Summary table
            f.write("## Summary\n\n")
            f.write("| Experiment | GPU | Final Loss | Best Perplexity | Runtime | Early Exit |\n")
            f.write("|------------|-----|------------|-----------------|---------|------------|\n")
            
            for r in results:
                f.write(f"| {r.name} | {r.gpu_id} | "
                       f"{r.metrics.get('final_loss', np.nan):.4f} | "
                       f"{r.metrics.get('best_perplexity', np.nan):.2f} | "
                       f"{r.runtime:.1f}s | "
                       f"{'Yes' if r.early_exit else 'No'} |\n")
            
            # Best performers
            f.write("\n## Best Performers\n\n")
            
            # Find best by different metrics
            if results:
                best_loss = min(results, key=lambda r: r.metrics.get('final_loss', float('inf')))
                best_perp = min(results, key=lambda r: r.metrics.get('best_perplexity', float('inf')))
                
                f.write(f"- **Best Loss**: {best_loss.name} ({best_loss.metrics.get('final_loss', np.nan):.4f})\n")
                f.write(f"- **Best Perplexity**: {best_perp.name} ({best_perp.metrics.get('best_perplexity', np.nan):.2f})\n")
                
                if any(r.runtime > 0 for r in results):
                    fastest = min([r for r in results if r.runtime > 0], key=lambda r: r.runtime)
                    f.write(f"- **Fastest**: {fastest.name} ({fastest.runtime:.1f}s)\n")
            
            # Configuration details
            f.write("\n## Configuration Details\n\n")
            for r in results:
                f.write(f"### {r.name}\n")
                f.write(f"- GPU: {r.gpu_id}\n")
                for k, v in r.config.items():
                    f.write(f"- {k}: {v}\n")
                f.write("\n")
        
        print(f"\n📝 Report saved to: {output_path}")


def main():
    """Main entry point."""
    
    parser = argparse.ArgumentParser(description="Compare Parallel Experiment Results")
    parser.add_argument(
        '--mlflow-experiment',
        help='MLflow experiment name to analyze'
    )
    parser.add_argument(
        '--log-dir',
        default='logs/parallel_experiments',
        help='Directory containing log files'
    )
    parser.add_argument(
        '--output-report',
        default='results/parallel_report.md',
        help='Output report file'
    )
    
    args = parser.parse_args()
    
    # Create analyzer
    analyzer = ParallelResultsAnalyzer()
    
    # Load results
    results = []
    
    if args.mlflow_experiment and MLFLOW_AVAILABLE:
        print(f"📊 Loading from MLflow: {args.mlflow_experiment}")
        results.extend(analyzer.load_mlflow_results(args.mlflow_experiment))
    
    if not results:
        print(f"📁 Loading from logs: {args.log_dir}")
        results.extend(analyzer.load_log_results(args.log_dir))
    
    # Analyze
    if results:
        analyzer.compare_results(results)
        analyzer.generate_report(results, args.output_report)
    else:
        print("❌ No results found to analyze")


if __name__ == "__main__":
    main()