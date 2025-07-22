#!/bin/bash
# View MLflow experiments and their runs

echo "📊 MLflow Experiments"
echo "===================="
echo ""

# MLflow server URL
MLFLOW_URL="${MLFLOW_URL:-http://<gpu-host>:30500}"

# List experiments
echo "🧪 Available Experiments:"
curl -s "$MLFLOW_URL/api/2.0/mlflow/experiments/search" | \
  python3 -m json.tool | \
  grep -E '"experiment_id"|"name"|"lifecycle_stage"' | \
  sed 's/,$//' | \
  paste -d' ' - - - | \
  sed 's/"experiment_id": /ID: /g' | \
  sed 's/"name": /Name: /g' | \
  sed 's/"lifecycle_stage": /Status: /g' | \
  sed 's/"//g'

echo ""
echo "🔗 MLflow UI: $MLFLOW_URL"
echo ""

# Show stable experiment names
echo "📋 Stable Experiment Names (from configs/experiment_names.yaml):"
echo ""
echo "Production:"
echo "  - sedd-mercury-prod     : Main Mercury+SEDD production"
echo "  - sedd-bytedance-pma    : ByteDance PMA strategy"
echo "  - sedd-smollm3-staged   : SmolLM3 multi-stage training"
echo "  - sedd-exercism-base    : Exercism dataset baseline"
echo ""
echo "Development:"
echo "  - sedd-dev              : Development experiments (default)"
echo "  - sedd-test             : Test runs"
echo "  - sedd-debug            : Debug runs"
echo ""
echo "💡 Usage:"
echo "  ./scripts/submit_ray_job_simple.sh <config> <ray_address> <experiment_name>"
echo "  Example: ./scripts/submit_ray_job_simple.sh configs/stage1_minimal.yaml ray://<gpu-host>:31010 sedd-dev"
