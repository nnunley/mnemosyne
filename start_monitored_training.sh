#!/bin/bash

# Start training with automatic monitoring and recovery

echo "🚀 Starting SEDD training with automatic monitoring"
echo "📅 Date: $(date)"
echo "⏰ Will monitor for up to 8 hours or until completion"
echo ""

# Save start time for monitoring
mkdir -p logs/sedd_7hr
date +%s > logs/sedd_7hr/start_time.txt

# Check if 'at' is available
if ! command -v at &> /dev/null; then
    echo "⚠️  Warning: 'at' command not found. Will use background process instead."
    USE_AT=false
else
    # Check if atd is running on macOS
    if [[ "$OSTYPE" == "darwin"* ]]; then
        if ! sudo launchctl list | grep -q com.apple.atrun; then
            echo "📌 Enabling 'at' daemon on macOS..."
            sudo launchctl load -w /System/Library/LaunchDaemons/com.apple.atrun.plist 2>/dev/null
        fi
    fi
    USE_AT=true
fi

# Create log directories
mkdir -p logs/sedd_7hr
mkdir -p checkpoints/sedd_7hr

# Initialize monitor log
echo "[$(date '+%Y-%m-%d %H:%M:%S')] 🚀 Starting monitored training session" > logs/sedd_7hr/monitor.log

# Start the training
echo "📦 Launching training process..."
./launch_7hr_training.sh

# Wait a moment for training to start
sleep 5

# Schedule first monitoring check in 30 minutes
if [ "$USE_AT" = true ]; then
    echo "📅 Scheduling monitoring with 'at' command..."
    echo "./auto_monitor_training.sh" | at now + 30 minutes 2>/dev/null
    
    if [ $? -eq 0 ]; then
        echo "✅ Monitoring scheduled successfully"
        echo ""
        echo "📋 Scheduled jobs:"
        atq
    else
        echo "⚠️  Failed to schedule with 'at'. Starting background monitor..."
        USE_AT=false
    fi
fi

# Fallback: use background process
if [ "$USE_AT" = false ]; then
    echo "🔄 Starting background monitoring process..."
    cat > monitor_daemon.sh << 'EOF'
#!/bin/bash
# Background monitoring daemon

START_TIME=$(cat logs/sedd_7hr/start_time.txt)

while true; do
    # Check if 8 hours have passed
    current_time=$(date +%s)
    elapsed_seconds=$((current_time - START_TIME))
    elapsed_hours=$((elapsed_seconds / 3600))
    
    if [ "$elapsed_hours" -ge 8 ]; then
        echo "[$(date)] Stopping monitor - 8 hours elapsed" >> logs/sedd_7hr/monitor.log
        break
    fi
    
    # Check if training is complete
    if grep -q "Training complete!" logs/sedd_7hr/training_output.log 2>/dev/null; then
        echo "[$(date)] Training completed - stopping monitor" >> logs/sedd_7hr/monitor.log
        break
    fi
    
    # Run monitoring check
    ./auto_monitor_training.sh
    
    # Sleep for 30 minutes
    sleep 1800
done
EOF
    
    chmod +x monitor_daemon.sh
    nohup ./monitor_daemon.sh > logs/sedd_7hr/monitor_daemon.log 2>&1 &
    MONITOR_PID=$!
    echo $MONITOR_PID > logs/sedd_7hr/monitor.pid
    echo "✅ Background monitor started with PID: $MONITOR_PID"
fi

echo ""
echo "📊 Training Status Commands:"
echo "   ./monitor_7hr_training.sh     - Check current status"
echo "   tail -f logs/sedd_7hr/training_output.log - Follow training logs"
echo "   tail -f logs/sedd_7hr/monitor.log - Follow monitor logs"
echo ""
echo "📈 View metrics at: http://<gpu-host>:30500"
echo ""
echo "🛑 To stop everything:"
echo "   kill $(cat logs/sedd_7hr/training.pid 2>/dev/null || echo 'PID_NOT_FOUND')"
if [ "$USE_AT" = false ]; then
    echo "   kill $(cat logs/sedd_7hr/monitor.pid 2>/dev/null || echo 'MONITOR_PID_NOT_FOUND')"
else
    echo "   atrm $(atq | awk '{print $1}') # Cancel scheduled monitoring"
fi
echo ""
echo "✨ Good luck with your training run!"