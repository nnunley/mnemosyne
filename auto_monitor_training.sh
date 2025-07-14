#!/bin/bash

# Auto-monitoring and recovery script for 7-hour training run
# Runs every 30 minutes until completion or 8:00 AM EDT

LOG_DIR="logs/sedd_7hr"
PID_FILE="$LOG_DIR/training.pid"
LOG_FILE="$LOG_DIR/training_output.log"
MONITOR_LOG="$LOG_DIR/monitor.log"
CONFIG_FILE="configs/sedd_7hr_training.yaml"
CHECKPOINT_DIR="checkpoints/sedd_7hr"

# Function to log with timestamp
log_message() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$MONITOR_LOG"
}

# Track start time if not already set
START_TIME_FILE="$LOG_DIR/start_time.txt"
if [ ! -f "$START_TIME_FILE" ]; then
    date +%s > "$START_TIME_FILE"
fi
START_TIME=$(cat "$START_TIME_FILE")

# Function to check if we should continue monitoring
should_continue() {
    # Check if 8 hours have passed
    current_time=$(date +%s)
    elapsed_seconds=$((current_time - START_TIME))
    elapsed_hours=$((elapsed_seconds / 3600))
    
    # If 8 hours have passed, stop monitoring
    if [ "$elapsed_hours" -ge 8 ]; then
        log_message "⏰ 8 hours have elapsed. Stopping monitoring."
        return 1
    fi
    
    # Check if training completed successfully
    if grep -q "Training complete!" "$LOG_FILE" 2>/dev/null; then
        log_message "🎉 Training completed successfully!"
        return 1
    fi
    
    log_message "⏱️  Time elapsed: ${elapsed_hours}h $((elapsed_seconds % 3600 / 60))m"
    return 0
}

# Function to check training health
check_training_health() {
    # Check if PID file exists
    if [ ! -f "$PID_FILE" ]; then
        log_message "❌ PID file not found"
        return 1
    fi
    
    PID=$(cat "$PID_FILE")
    
    # Check if process is running
    if ! ps -p "$PID" > /dev/null 2>&1; then
        log_message "❌ Training process (PID: $PID) is not running"
        return 1
    fi
    
    # Check for recent activity in log (no updates in 10 minutes is concerning)
    if [ -f "$LOG_FILE" ]; then
        last_modified=$(stat -f %m "$LOG_FILE" 2>/dev/null || stat -c %Y "$LOG_FILE" 2>/dev/null)
        current_time=$(date +%s)
        time_diff=$((current_time - last_modified))
        
        if [ "$time_diff" -gt 600 ]; then  # 10 minutes
            log_message "⚠️  Warning: No log updates in $((time_diff / 60)) minutes"
            return 2
        fi
    fi
    
    # Check for common errors in recent logs
    recent_logs=$(tail -n 100 "$LOG_FILE" 2>/dev/null)
    
    # Check for CUDA out of memory
    if echo "$recent_logs" | grep -q "CUDA out of memory"; then
        log_message "❌ CUDA out of memory error detected"
        return 3
    fi
    
    # Check for connection errors
    if echo "$recent_logs" | grep -q -E "(Connection refused|Connection timeout|Ray cluster not found)"; then
        log_message "❌ Connection error detected"
        return 4
    fi
    
    # Check for repeated errors
    error_count=$(echo "$recent_logs" | grep -c -E "(Error|Exception|Traceback)")
    if [ "$error_count" -gt 10 ]; then
        log_message "❌ Multiple errors detected (count: $error_count)"
        return 5
    fi
    
    log_message "✅ Training appears healthy (PID: $PID)"
    return 0
}

# Function to attempt recovery
attempt_recovery() {
    local error_code=$1
    log_message "🔧 Attempting recovery for error code: $error_code"
    
    case $error_code in
        1)  # Process not running
            log_message "🔄 Attempting to restart training..."
            
            # Find latest checkpoint
            latest_checkpoint=$(ls -t "$CHECKPOINT_DIR"/checkpoint_step_*.pt 2>/dev/null | head -1)
            
            if [ -n "$latest_checkpoint" ]; then
                log_message "📂 Found checkpoint: $latest_checkpoint"
                # TODO: Modify train_sedd_enhanced.py to support --resume
                log_message "⚠️  Note: Checkpoint resuming not yet implemented"
            fi
            
            # Restart training
            nohup python train_sedd_enhanced.py \
                --config "$CONFIG_FILE" \
                >> "$LOG_FILE" 2>&1 &
            
            NEW_PID=$!
            echo $NEW_PID > "$PID_FILE"
            log_message "🚀 Restarted training with PID: $NEW_PID"
            ;;
            
        2)  # No recent log activity
            log_message "📊 Checking if training is stuck..."
            # Could add more sophisticated stuck detection
            ;;
            
        3)  # CUDA OOM
            log_message "💾 CUDA out of memory - would need to reduce batch size"
            # For now, just log - would need config modification
            ;;
            
        4)  # Connection error
            log_message "🔌 Connection error - checking services..."
            
            # Check Ray cluster
            kubectl --kubeconfig=~/.kube/k3s-workstation-config get pods -n ray-cluster | grep -v NAME | tee -a "$MONITOR_LOG"
            
            # Check MLflow
            kubectl --kubeconfig=~/.kube/k3s-workstation-config get pods -n mlflow | grep -v NAME | tee -a "$MONITOR_LOG"
            ;;
            
        5)  # Multiple errors
            log_message "📝 Multiple errors detected - check logs for details"
            ;;
    esac
}

# Main monitoring logic
main() {
    log_message "🔍 Starting training monitor check"
    
    # Check if we should continue
    if ! should_continue; then
        log_message "🛑 Monitoring stopped"
        exit 0
    fi
    
    # Check training health
    check_training_health
    health_status=$?
    
    if [ $health_status -ne 0 ]; then
        attempt_recovery $health_status
    fi
    
    # Get current statistics
    if [ -f "$PID_FILE" ]; then
        PID=$(cat "$PID_FILE")
        if ps -p "$PID" > /dev/null 2>&1; then
            # Log current progress
            recent_progress=$(tail -n 5 "$LOG_FILE" 2>/dev/null | grep -E "Step [0-9]+/[0-9]+" | tail -1)
            if [ -n "$recent_progress" ]; then
                log_message "📈 Progress: $recent_progress"
            fi
            
            # Check GPU usage if available
            if command -v nvidia-smi &> /dev/null; then
                gpu_usage=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | head -1)
                log_message "🖥️  GPU: $gpu_usage"
            fi
        fi
    fi
    
    # Schedule next check in 30 minutes
    log_message "⏰ Scheduling next check in 30 minutes"
    echo "$0" | at now + 30 minutes 2>/dev/null || {
        log_message "⚠️  Failed to schedule with 'at'. Using alternative method."
        # Alternative: use a simple sleep loop in background
        (sleep 1800 && "$0") &
    }
}

# Run main function
main