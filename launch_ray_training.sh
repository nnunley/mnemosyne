#!/bin/bash
# Launch SEDD training with Ray orchestration

set -e

# Configuration
CONFIG_FILE="${1:-configs/sedd_7hr_training.yaml}"
LOG_DIR="logs/sedd_ray_$(date +%Y%m%d_%H%M%S)"
RAY_ADDRESS="${RAY_ADDRESS:-auto}"

# Create log directory
mkdir -p "$LOG_DIR"

echo "🚀 Starting Ray-based SEDD training"
echo "📁 Config: $CONFIG_FILE"
echo "📊 Logs: $LOG_DIR"
echo "🌐 Ray address: $RAY_ADDRESS"

# Check if Ray is already running
if ray status &>/dev/null; then
    echo "✅ Ray cluster is already running"
else
    echo "🔄 Starting local Ray cluster..."
    ray start --head --num-cpus=8 --num-gpus=0 --dashboard-host=0.0.0.0
    sleep 5
fi

# Show Ray cluster resources
echo "📊 Ray cluster resources:"
ray status

# Kill any existing training processes
echo "🧹 Cleaning up existing training processes..."
pkill -f train_sedd_ray.py || true
pkill -f train_sedd_enhanced.py || true
sleep 2

# Export environment variables
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

# Launch training
echo "🎯 Launching Ray training..."
nohup python train_sedd_ray.py \
    --config "$CONFIG_FILE" \
    --ray-address "$RAY_ADDRESS" \
    > "$LOG_DIR/training.log" 2>&1 &

TRAINING_PID=$!
echo $TRAINING_PID > "$LOG_DIR/training.pid"

echo "✅ Training started with PID: $TRAINING_PID"
echo "📋 Monitor logs with: tail -f $LOG_DIR/training.log"
echo "📊 Ray dashboard: http://localhost:8265"

# Optional: Start monitoring in background
if [ "$2" = "--monitor" ]; then
    echo "👁️  Starting monitoring..."
    nohup bash -c "
        while kill -0 $TRAINING_PID 2>/dev/null; do
            sleep 300  # Check every 5 minutes
            echo '[$(date)] Training still running (PID: $TRAINING_PID)' >> '$LOG_DIR/monitor.log'
            
            # Check Ray cluster health
            if ! ray status &>/dev/null; then
                echo '[$(date)] ⚠️  Ray cluster not responding!' >> '$LOG_DIR/monitor.log'
                # Optionally restart Ray and training here
            fi
        done
        echo '[$(date)] Training completed or stopped' >> '$LOG_DIR/monitor.log'
    " > "$LOG_DIR/monitor_daemon.log" 2>&1 &
    
    echo "👁️  Monitor daemon started"
fi

echo "🎉 Setup complete!"