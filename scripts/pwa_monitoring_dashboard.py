#!/usr/bin/env python3
"""
PWA Monitoring Dashboard - Real-time monitoring of PWA effectiveness
"""

import json
import pickle
from datetime import datetime
from typing import Dict, List

import dash
import mlflow
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objs as go
import redis
from dash import dash_table, dcc, html
from dash.dependencies import Input, Output

# Initialize Dash app
app = dash.Dash(__name__)

# Redis connection
redis_client = redis.Redis(host="<gpu-host>", port=6379, decode_responses=False)

# MLflow connection
mlflow.set_tracking_uri("http://<gpu-host>:30500")


def get_checkpoint_metadata():
    """Fetch all checkpoint metadata from Redis"""
    metadata_list = []

    # Get all checkpoint metadata
    for key in redis_client.hkeys("checkpoint_metadata"):
        meta_data = redis_client.hget("checkpoint_metadata", key)
        if meta_data:
            metadata = pickle.loads(meta_data)
            metadata_list.append(metadata)

    return metadata_list


def get_pwa_history():
    """Get PWA merge history"""
    pwa_history = []

    # Get PWA events from Redis
    pwa_keys = redis_client.keys("pwa_history:*")
    for key in pwa_keys:
        pwa_data = redis_client.get(key)
        if pwa_data:
            pwa_history.append(json.loads(pwa_data))

    return sorted(pwa_history, key=lambda x: x["timestamp"])


def get_worker_performance():
    """Get worker performance metrics"""
    worker_stats = {}

    # Aggregate performance by worker
    metadata_list = get_checkpoint_metadata()

    for metadata in metadata_list:
        worker_id = metadata["worker_id"]
        if worker_id not in worker_stats:
            worker_stats[worker_id] = {
                "checkpoints": 0,
                "total_loss": 0,
                "total_perplexity": 0,
                "total_memory_score": 0,
                "total_time": 0,
                "gpu_type": "Unknown",
            }

        stats = worker_stats[worker_id]
        stats["checkpoints"] += 1
        stats["total_loss"] += metadata["loss"]
        stats["total_perplexity"] += metadata["perplexity"]
        stats["total_memory_score"] += metadata["memory_score"]
        stats["total_time"] += metadata["training_time"]

    # Calculate averages
    for worker_id, stats in worker_stats.items():
        n = stats["checkpoints"]
        if n > 0:
            stats["avg_loss"] = stats["total_loss"] / n
            stats["avg_perplexity"] = stats["total_perplexity"] / n
            stats["avg_memory_score"] = stats["total_memory_score"] / n
            stats["avg_time"] = stats["total_time"] / n

        # Detect GPU type from worker ID
        if "gpu-0" in worker_id:
            stats["gpu_type"] = "RTX 4070 Ti"
        elif "gpu-1" in worker_id:
            stats["gpu_type"] = "RTX 3090"

    return worker_stats


def get_shard_distribution():
    """Get data shard distribution across workers"""
    shard_dist = {}

    # Get completed work units
    completed_keys = redis_client.keys("completed:*")

    for key in completed_keys:
        work_data = redis_client.get(key)
        if work_data:
            work = pickle.loads(work_data)
            worker_id = work.assigned_to
            shard_id = work.data_shard_id

            if worker_id not in shard_dist:
                shard_dist[worker_id] = {}

            if shard_id not in shard_dist[worker_id]:
                shard_dist[worker_id][shard_id] = 0

            shard_dist[worker_id][shard_id] += 1

    return shard_dist


# Define app layout
app.layout = html.Div(
    [
        html.H1("PWA Monitoring Dashboard", style={"text-align": "center"}),
        # Auto-refresh interval
        dcc.Interval(
            id="interval-component", interval=5000, n_intervals=0  # Update every 5 seconds
        ),
        # Main metrics row
        html.Div(
            [
                html.Div(
                    [
                        html.H3("Active Workers"),
                        html.H2(id="active-workers", children="0"),
                    ],
                    className="metric-box",
                    style={"width": "23%", "display": "inline-block"},
                ),
                html.Div(
                    [
                        html.H3("Total Checkpoints"),
                        html.H2(id="total-checkpoints", children="0"),
                    ],
                    className="metric-box",
                    style={"width": "23%", "display": "inline-block"},
                ),
                html.Div(
                    [
                        html.H3("PWA Merges"),
                        html.H2(id="pwa-merges", children="0"),
                    ],
                    className="metric-box",
                    style={"width": "23%", "display": "inline-block"},
                ),
                html.Div(
                    [
                        html.H3("Avg Improvement"),
                        html.H2(id="avg-improvement", children="0%"),
                    ],
                    className="metric-box",
                    style={"width": "23%", "display": "inline-block"},
                ),
            ],
            style={"margin": "20px"},
        ),
        # Performance charts
        html.Div(
            [
                # PWA Weight Distribution
                html.Div(
                    [
                        html.H3("PWA Weight Distribution Over Time"),
                        dcc.Graph(id="pwa-weights-chart"),
                    ],
                    style={"width": "48%", "display": "inline-block"},
                ),
                # Worker Performance Comparison
                html.Div(
                    [
                        html.H3("Worker Performance Comparison"),
                        dcc.Graph(id="worker-performance-chart"),
                    ],
                    style={"width": "48%", "display": "inline-block", "float": "right"},
                ),
            ]
        ),
        # Loss/Perplexity trends
        html.Div(
            [
                html.Div(
                    [html.H3("Loss Convergence"), dcc.Graph(id="loss-trend-chart")],
                    style={"width": "48%", "display": "inline-block"},
                ),
                html.Div(
                    [html.H3("Perplexity Convergence"), dcc.Graph(id="perplexity-trend-chart")],
                    style={"width": "48%", "display": "inline-block", "float": "right"},
                ),
            ]
        ),
        # Shard distribution heatmap
        html.Div([html.H3("Data Shard Distribution"), dcc.Graph(id="shard-distribution-heatmap")]),
        # Worker statistics table
        html.Div(
            [html.H3("Worker Statistics"), html.Div(id="worker-stats-table")],
            style={"margin": "20px"},
        ),
        # PWA history table
        html.Div(
            [html.H3("Recent PWA Merges"), html.Div(id="pwa-history-table")],
            style={"margin": "20px"},
        ),
    ]
)


# Callbacks for updating charts
@app.callback(
    [
        Output("active-workers", "children"),
        Output("total-checkpoints", "children"),
        Output("pwa-merges", "children"),
        Output("avg-improvement", "children"),
    ],
    [Input("interval-component", "n_intervals")],
)
def update_metrics(n):
    """Update main metrics"""
    worker_stats = get_worker_performance()
    active_workers = len(worker_stats)

    total_checkpoints = sum(stats["checkpoints"] for stats in worker_stats.values())

    pwa_history = get_pwa_history()
    pwa_merges = len(pwa_history)

    # Calculate average improvement
    if pwa_history and len(pwa_history) > 1:
        initial_loss = pwa_history[0].get("avg_loss", 0)
        current_loss = pwa_history[-1].get("avg_loss", initial_loss)
        improvement = (
            ((initial_loss - current_loss) / initial_loss) * 100 if initial_loss > 0 else 0
        )
    else:
        improvement = 0

    return active_workers, total_checkpoints, pwa_merges, f"{improvement:.1f}%"


@app.callback(Output("pwa-weights-chart", "figure"), [Input("interval-component", "n_intervals")])
def update_pwa_weights_chart(n):
    """Update PWA weights distribution chart"""
    pwa_history = get_pwa_history()

    if not pwa_history:
        return go.Figure()

    # Extract weight data
    timestamps = []
    weight_data = []

    for pwa_event in pwa_history[-10:]:  # Last 10 PWA merges
        timestamps.append(pwa_event["timestamp"])
        weights = pwa_event.get("weights", {})
        weight_data.append(list(weights.values()))

    # Create stacked area chart
    fig = go.Figure()

    if weight_data:
        num_checkpoints = max(len(w) for w in weight_data)

        for i in range(num_checkpoints):
            y_data = [w[i] if i < len(w) else 0 for w in weight_data]
            fig.add_trace(
                go.Scatter(
                    x=timestamps, y=y_data, mode="lines", stackgroup="one", name=f"Checkpoint {i+1}"
                )
            )

    fig.update_layout(xaxis_title="Time", yaxis_title="Weight", hovermode="x unified")

    return fig


@app.callback(
    Output("worker-performance-chart", "figure"), [Input("interval-component", "n_intervals")]
)
def update_worker_performance_chart(n):
    """Update worker performance comparison"""
    worker_stats = get_worker_performance()

    if not worker_stats:
        return go.Figure()

    # Create grouped bar chart
    workers = list(worker_stats.keys())

    fig = go.Figure()

    # Add bars for different metrics
    fig.add_trace(
        go.Bar(
            name="Avg Loss",
            x=workers,
            y=[stats.get("avg_loss", 0) for stats in worker_stats.values()],
            text=[f"{stats.get('gpu_type', 'Unknown')}" for stats in worker_stats.values()],
            textposition="outside",
        )
    )

    fig.add_trace(
        go.Bar(
            name="Avg Memory Score",
            x=workers,
            y=[stats.get("avg_memory_score", 0) for stats in worker_stats.values()],
            yaxis="y2",
        )
    )

    fig.update_layout(
        yaxis=dict(title="Loss"),
        yaxis2=dict(title="Memory Score", overlaying="y", side="right"),
        barmode="group",
        hovermode="x unified",
    )

    return fig


@app.callback(Output("loss-trend-chart", "figure"), [Input("interval-component", "n_intervals")])
def update_loss_trend(n):
    """Update loss convergence chart"""
    # Get MLflow runs
    try:
        experiment = mlflow.get_experiment_by_name("scatter-gather-advanced-pwa")
        if experiment:
            runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])

            if not runs.empty and "metrics.loss" in runs.columns:
                # Group by worker and plot trends
                fig = go.Figure()

                for worker in runs["tags.worker"].unique():
                    if pd.notna(worker):
                        worker_runs = runs[runs["tags.worker"] == worker].sort_values("start_time")
                        fig.add_trace(
                            go.Scatter(
                                x=worker_runs["start_time"],
                                y=worker_runs["metrics.loss"],
                                mode="lines+markers",
                                name=worker,
                            )
                        )

                fig.update_layout(xaxis_title="Time", yaxis_title="Loss", hovermode="x unified")

                return fig
    except:
        pass

    return go.Figure()


@app.callback(
    Output("shard-distribution-heatmap", "figure"), [Input("interval-component", "n_intervals")]
)
def update_shard_distribution(n):
    """Update shard distribution heatmap"""
    shard_dist = get_shard_distribution()

    if not shard_dist:
        return go.Figure()

    # Convert to matrix format
    workers = sorted(shard_dist.keys())
    all_shards = sorted(
        set(shard for worker_shards in shard_dist.values() for shard in worker_shards.keys())
    )

    z_data = []
    for worker in workers:
        row = [shard_dist[worker].get(shard, 0) for shard in all_shards]
        z_data.append(row)

    fig = go.Figure(
        data=go.Heatmap(
            z=z_data,
            x=[f"Shard {s}" for s in all_shards],
            y=workers,
            colorscale="Viridis",
            text=z_data,
            texttemplate="%{text}",
            textfont={"size": 10},
        )
    )

    fig.update_layout(
        xaxis_title="Data Shard", yaxis_title="Worker", title="Work Units Processed per Shard"
    )

    return fig


@app.callback(
    Output("worker-stats-table", "children"), [Input("interval-component", "n_intervals")]
)
def update_worker_stats_table(n):
    """Update worker statistics table"""
    worker_stats = get_worker_performance()

    if not worker_stats:
        return html.Div("No worker data available")

    # Convert to DataFrame
    data = []
    for worker_id, stats in worker_stats.items():
        data.append(
            {
                "Worker": worker_id,
                "GPU": stats.get("gpu_type", "Unknown"),
                "Checkpoints": stats.get("checkpoints", 0),
                "Avg Loss": f"{stats.get('avg_loss', 0):.4f}",
                "Avg Perplexity": f"{stats.get('avg_perplexity', 0):.2f}",
                "Avg Memory Score": f"{stats.get('avg_memory_score', 0):.4f}",
                "Avg Time (s)": f"{stats.get('avg_time', 0):.1f}",
            }
        )

    df = pd.DataFrame(data)

    return dash_table.DataTable(
        data=df.to_dict("records"),
        columns=[{"name": i, "id": i} for i in df.columns],
        style_cell={"textAlign": "left"},
        style_data_conditional=[
            {"if": {"row_index": "odd"}, "backgroundColor": "rgb(248, 248, 248)"}
        ],
    )


# CSS styling
app.index_string = """
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            body {
                font-family: Arial, sans-serif;
                margin: 0;
                padding: 0;
                background-color: #f5f5f5;
            }
            .metric-box {
                background-color: white;
                border-radius: 8px;
                padding: 20px;
                margin: 10px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                text-align: center;
            }
            .metric-box h3 {
                margin: 0;
                color: #666;
                font-size: 16px;
            }
            .metric-box h2 {
                margin: 10px 0 0 0;
                color: #333;
                font-size: 32px;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
"""


if __name__ == "__main__":
    app.run_server(debug=True, host="0.0.0.0", port=8050)
