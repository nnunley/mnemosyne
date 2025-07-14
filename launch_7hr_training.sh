#!/bin/bash

# Launch 7-hour SEDD training with enhanced metrics

echo "🚀 Launching 7-hour SEDD training run with enhanced metrics"
echo "📊 MLflow tracking at: http://<gpu-host>:30500"
echo "⏰ Start time: $(date)"
echo "⏱️  Expected duration: ~7 hours"

# Create directories
mkdir -p logs/sedd_7hr
mkdir -p checkpoints/sedd_7hr

# Launch training with nohup to run in background
nohup python train_sedd_enhanced.py \
    --config configs/sedd_7hr_training.yaml \
    > logs/sedd_7hr/training_output.log 2>&1 &

# Get PID
PID=$!
echo "🎯 Training started with PID: $PID"

# Save PID for monitoring
echo $PID > logs/sedd_7hr/training.pid

# Create monitoring script
cat > monitor_7hr_training.sh << 'EOF'
#!/bin/bash
PID=$(cat logs/sedd_7hr/training.pid)
echo "📊 Monitoring training PID: $PID"
echo ""

# Check if process is running
if ps -p $PID > /dev/null; then
    echo "✅ Training is running"
    echo ""
    
    # Show recent log entries
    echo "📝 Recent log entries:"
    tail -n 20 logs/sedd_7hr/training_output.log
    
    # Show GPU usage if available
    if command -v nvidia-smi &> /dev/null; then
        echo ""
        echo "🖥️  GPU Status:"
        nvidia-smi --query-gpu=gpu_name,memory.used,memory.total,utilization.gpu --format=csv
    fi
else
    echo "❌ Training is not running"
    echo "Check logs at: logs/sedd_7hr/training_output.log"
fi

echo ""
echo "📊 MLflow UI: http://<gpu-host>:30500"
EOF

chmod +x monitor_7hr_training.sh

echo ""
echo "✅ Training launched successfully!"
echo ""
echo "📌 To monitor training progress:"
echo "   ./monitor_7hr_training.sh"
echo ""
echo "📝 To view full logs:"
echo "   tail -f logs/sedd_7hr/training_output.log"
echo ""
echo "📊 To view metrics in MLflow:"
echo "   http://<gpu-host>:30500"
echo ""
echo "🛑 To stop training:"
echo "   kill $PID"