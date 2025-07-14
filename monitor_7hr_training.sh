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
