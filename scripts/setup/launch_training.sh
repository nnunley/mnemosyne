#!/bin/bash
# Launch SEDD training with monitoring and metrics

set -e

# Default values
STAGE=1
DATA_PATH="./data"
EXPERIMENT_NAME=""
USE_WANDB=false
USE_TENSORBOARD=true
MONITOR_GPUS=true

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m'

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --stage)
            STAGE="$2"
            shift 2
            ;;
        --data)
            DATA_PATH="$2"
            shift 2
            ;;
        --name)
            EXPERIMENT_NAME="$2"
            shift 2
            ;;
        --wandb)
            USE_WANDB=true
            shift
            ;;
        --no-tensorboard)
            USE_TENSORBOARD=false
            shift
            ;;
        --no-gpu-monitor)
            MONITOR_GPUS=false
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--stage N] [--data PATH] [--name NAME] [--wandb] [--no-tensorboard] [--no-gpu-monitor]"
            exit 1
            ;;
    esac
done

# Generate experiment name if not provided
if [ -z "$EXPERIMENT_NAME" ]; then
    EXPERIMENT_NAME="sedd_stage${STAGE}_$(date +%Y%m%d_%H%M%S)"
fi

echo -e "${BLUE}🚀 Launching SEDD Training${NC}"
echo "================================"
echo "Stage: $STAGE"
echo "Data: $DATA_PATH"
echo "Experiment: $EXPERIMENT_NAME"
echo ""

# Check Ray cluster
echo -e "${BLUE}📊 Checking Ray cluster...${NC}"
ray status --address <gpu-host>:10001 || {
    echo -e "${YELLOW}⚠️  Ray cluster not accessible${NC}"
    echo "Make sure Ray is running on <gpu-host>"
    exit 1
}

# Check S3 storage
echo -e "${BLUE}🪣 Checking S3 storage...${NC}"
python3 -c "
import boto3
s3 = boto3.client('s3',
    endpoint_url='http://as6604t-b9cb:9000',
    aws_access_key_id='<MINIO_KEY>',
    aws_secret_access_key='<MINIO_KEY>'
)
buckets = [b['Name'] for b in s3.list_buckets()['Buckets']]
print(f'Available buckets: {buckets}')
" || {
    echo -e "${YELLOW}⚠️  S3 storage not accessible${NC}"
    echo "Make sure MinIO is running on as6604t-b9cb"
    exit 1
}

# Create directories
CHECKPOINT_DIR="./checkpoints/$EXPERIMENT_NAME"
LOG_DIR="./logs/$EXPERIMENT_NAME"
mkdir -p "$CHECKPOINT_DIR" "$LOG_DIR"

# Start TensorBoard if requested
if [ "$USE_TENSORBOARD" = true ]; then
    echo -e "${BLUE}📈 Starting TensorBoard...${NC}"
    tensorboard --logdir="$LOG_DIR" --port=6006 --bind_all &
    TB_PID=$!
    echo "TensorBoard running at http://localhost:6006"
    echo ""
fi

# Start GPU monitoring if requested
if [ "$MONITOR_GPUS" = true ]; then
    echo -e "${BLUE}🎮 Starting GPU monitoring...${NC}"
    cat > "$LOG_DIR/gpu_monitor.py" << 'EOF'
import time
import subprocess
import json
from datetime import datetime

def get_gpu_stats():
    cmd = ['nvidia-smi', '--query-gpu=index,name,temperature.gpu,utilization.gpu,utilization.memory,memory.used,memory.total', '--format=csv,noheader,nounits']
    result = subprocess.run(cmd, capture_output=True, text=True)

    stats = []
    for line in result.stdout.strip().split('\n'):
        parts = line.split(', ')
        stats.append({
            'index': int(parts[0]),
            'name': parts[1],
            'temperature': float(parts[2]),
            'gpu_util': float(parts[3]),
            'mem_util': float(parts[4]),
            'mem_used': float(parts[5]),
            'mem_total': float(parts[6])
        })
    return stats

print("GPU monitoring started. Press Ctrl+C to stop.")
while True:
    stats = get_gpu_stats()
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    print(f"\n[{timestamp}]")
    for gpu in stats:
        print(f"GPU {gpu['index']} ({gpu['name']}): "
              f"Temp={gpu['temperature']}°C, "
              f"Util={gpu['gpu_util']}%, "
              f"Mem={gpu['mem_used']:.0f}/{gpu['mem_total']:.0f}MB ({gpu['mem_util']}%)")

    # Save to file
    with open('gpu_stats.jsonl', 'a') as f:
        f.write(json.dumps({'timestamp': timestamp, 'gpus': stats}) + '\n')

    time.sleep(10)
EOF

    ssh <user>@<gpu-host> "cd /tmp && python3 -u -" < "$LOG_DIR/gpu_monitor.py" > "$LOG_DIR/gpu_stats.log" 2>&1 &
    GPU_MON_PID=$!
    echo "GPU monitoring started (logs: $LOG_DIR/gpu_stats.log)"
    echo ""
fi

# Set up stage-specific parameters
case $STAGE in
    1)
        BATCH_SIZE=64
        MAX_SEQ_LENGTH=1024
        LEARNING_RATE=5e-4
        NUM_EPOCHS=5
        echo "Stage 1: Code warm-up training"
        ;;
    2)
        BATCH_SIZE=128
        MAX_SEQ_LENGTH=2048
        LEARNING_RATE=3e-4
        NUM_EPOCHS=20
        echo "Stage 2: Main training"
        ;;
    3)
        BATCH_SIZE=64
        MAX_SEQ_LENGTH=2048
        LEARNING_RATE=1e-4
        NUM_EPOCHS=5
        echo "Stage 3: Annealing"
        ;;
esac

# Build training command
TRAIN_CMD="python train_simple.py \
    --data-path $DATA_PATH \
    --checkpoint-dir $CHECKPOINT_DIR \
    --experiment-name $EXPERIMENT_NAME \
    --batch-size $BATCH_SIZE \
    --max-seq-length $MAX_SEQ_LENGTH \
    --learning-rate $LEARNING_RATE \
    --num-epochs $NUM_EPOCHS \
    --num-gpus 2 \
    --ray-address <gpu-host>:10001"

if [ "$USE_WANDB" = true ]; then
    TRAIN_CMD="$TRAIN_CMD --use-wandb"
fi

# Create monitoring dashboard
cat > "$LOG_DIR/dashboard.html" << EOF
<!DOCTYPE html>
<html>
<head>
    <title>SEDD Training Dashboard - $EXPERIMENT_NAME</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        .metric { display: inline-block; margin: 10px; padding: 15px; background: #f0f0f0; border-radius: 5px; }
        .metric h3 { margin: 0 0 10px 0; }
        .metric .value { font-size: 24px; font-weight: bold; }
        iframe { border: 1px solid #ccc; margin: 10px 0; }
    </style>
</head>
<body>
    <h1>SEDD Training Dashboard</h1>
    <h2>Experiment: $EXPERIMENT_NAME</h2>

    <div class="metrics">
        <div class="metric">
            <h3>Stage</h3>
            <div class="value">$STAGE</div>
        </div>
        <div class="metric">
            <h3>Batch Size</h3>
            <div class="value">$BATCH_SIZE</div>
        </div>
        <div class="metric">
            <h3>Learning Rate</h3>
            <div class="value">$LEARNING_RATE</div>
        </div>
    </div>

    <h2>Monitoring Links</h2>
    <ul>
        <li><a href="http://<gpu-host>:8265" target="_blank">Ray Dashboard</a></li>
        <li><a href="http://localhost:6006" target="_blank">TensorBoard</a></li>
        <li><a href="http://as6604t-b9cb:9001" target="_blank">MinIO Console</a></li>
        $([ "$USE_WANDB" = true ] && echo '<li><a href="https://wandb.ai" target="_blank">Weights & Biases</a></li>')
    </ul>

    <h2>Live Metrics</h2>
    <iframe src="http://<gpu-host>:8265" width="100%" height="600"></iframe>
</body>
</html>
EOF

echo -e "${GREEN}📊 Monitoring Dashboard${NC}"
echo "Local dashboard: file://$PWD/$LOG_DIR/dashboard.html"
echo ""

# Create cleanup function
cleanup() {
    echo -e "\n${YELLOW}🧹 Cleaning up...${NC}"
    [ -n "$TB_PID" ] && kill $TB_PID 2>/dev/null
    [ -n "$GPU_MON_PID" ] && kill $GPU_MON_PID 2>/dev/null
    exit 0
}

trap cleanup EXIT INT TERM

# Start training
echo -e "${GREEN}🎯 Starting training...${NC}"
echo "Command: $TRAIN_CMD"
echo ""

# Run training
$TRAIN_CMD

echo -e "\n${GREEN}✅ Training complete!${NC}"
echo "Checkpoints saved to: $CHECKPOINT_DIR"
echo "Logs saved to: $LOG_DIR"
