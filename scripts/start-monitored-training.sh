#!/bin/bash
"""
Start Monitored Training
=======================

Starts the 9-hour smoke test training with automated monitoring via Claude Code agent.

This script:
1. Starts the training job
2. Sets up hourly monitoring with Claude agent assistance
3. Enables automatic recovery and intelligent troubleshooting
"""

set -e

# Configuration
TRAINING_SCRIPT="scripts/train-smoke-test.py"
TRAINING_CONFIG="configs/smoke_test_config.yaml"
MONITOR_SCRIPT="scripts/monitor-training-job.sh"
TRAINING_PID_FILE="/tmp/training.pid"
LOG_FILE="/tmp/training-monitor.log"

# Logging function
log_message() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$LOG_FILE"
}

# Check prerequisites
check_prerequisites() {
    log_message "🔍 Checking prerequisites..."

    # Check if training script exists
    if [[ ! -f "$TRAINING_SCRIPT" ]]; then
        log_message "❌ Training script not found: $TRAINING_SCRIPT"
        exit 1
    fi

    # Check if config exists
    if [[ ! -f "$TRAINING_CONFIG" ]]; then
        log_message "❌ Training config not found: $TRAINING_CONFIG"
        exit 1
    fi

    # Check if monitor script exists
    if [[ ! -f "$MONITOR_SCRIPT" ]]; then
        log_message "❌ Monitor script not found: $MONITOR_SCRIPT"
        exit 1
    fi

    # Check if at command is available
    if ! command -v at >/dev/null 2>&1; then
        log_message "⚠️ 'at' command not found - installing..."

        # Try to install on macOS
        if command -v brew >/dev/null 2>&1; then
            brew install at 2>/dev/null || {
                log_message "❌ Failed to install 'at' via brew"
                log_message "ℹ️ Please install manually: brew install at"
                exit 1
            }
        else
            log_message "❌ Please install 'at' command for scheduling"
            exit 1
        fi
    fi

    # Check if atd is running
    if ! pgrep -f atd >/dev/null 2>&1; then
        log_message "🔄 Starting atd daemon..."

        # Try to start atd
        if command -v launchctl >/dev/null 2>&1; then
            # macOS
            sudo launchctl load -w /System/Library/LaunchDaemons/com.apple.atrun.plist 2>/dev/null || {
                log_message "⚠️ Could not start atd automatically"
                log_message "ℹ️ Please run: sudo launchctl load -w /System/Library/LaunchDaemons/com.apple.atrun.plist"
            }
        else
            # Linux
            sudo systemctl start atd 2>/dev/null || {
                log_message "⚠️ Could not start atd automatically"
                log_message "ℹ️ Please run: sudo systemctl start atd"
            }
        fi

        sleep 2
    fi

    # Check Claude CLI availability
    if command -v claude >/dev/null 2>&1; then
        log_message "✅ Claude CLI available for intelligent monitoring"
    elif [[ -n "$CLAUDE_API_KEY" ]]; then
        log_message "✅ Claude API key configured for monitoring"
    else
        log_message "⚠️ Claude agent not configured - monitoring will use basic recovery only"
        log_message "ℹ️ For intelligent monitoring, set CLAUDE_API_KEY environment variable"
    fi

    log_message "✅ Prerequisites checked"
}

# Clean up any existing training
cleanup_existing() {
    log_message "🧹 Cleaning up any existing training..."

    # Kill existing training process
    if [[ -f "$TRAINING_PID_FILE" ]]; then
        old_pid=$(cat "$TRAINING_PID_FILE")
        if ps -p "$old_pid" >/dev/null 2>&1; then
            log_message "🛑 Stopping existing training process (PID: $old_pid)"
            kill -TERM "$old_pid" 2>/dev/null || true
            sleep 5
            kill -KILL "$old_pid" 2>/dev/null || true
        fi
        rm -f "$TRAINING_PID_FILE"
    fi

    # Clear old scheduled monitoring jobs
    at -l 2>/dev/null | while read job_id rest; do
        if at -c "$job_id" 2>/dev/null | grep -q "monitor-training-job.sh"; then
            log_message "🗑️ Removing old monitoring job: $job_id"
            at -d "$job_id" 2>/dev/null || true
        fi
    done

    # Reset recovery counter
    echo "0" > /tmp/recovery_count

    log_message "✅ Cleanup completed"
}

# Start training job
start_training() {
    log_message "🚀 Starting training job..."

    # Create log directories
    mkdir -p /tmp/mnemosyne-logs

    # Start training in background
    nohup python "$TRAINING_SCRIPT" --config "$TRAINING_CONFIG" --mode direct > /tmp/mnemosyne-logs/train.log 2>&1 &
    training_pid=$!

    # Save PID for monitoring
    echo "$training_pid" > "$TRAINING_PID_FILE"

    log_message "✅ Training started with PID: $training_pid"
    log_message "📋 Training logs: /tmp/mnemosyne-logs/train.log"

    # Wait a moment and check if process is still running
    sleep 5
    if ps -p "$training_pid" >/dev/null 2>&1; then
        log_message "✅ Training process is running successfully"
    else
        log_message "❌ Training process failed to start"
        log_message "📋 Check logs: tail -f /tmp/mnemosyne-logs/train.log"
        exit 1
    fi
}

# Setup monitoring
setup_monitoring() {
    log_message "👀 Setting up intelligent monitoring with Claude agent..."

    # Schedule first monitoring check in 5 minutes (to let training stabilize)
    echo "$PWD/$MONITOR_SCRIPT" | at now + 5 minutes 2>/dev/null || {
        log_message "❌ Failed to schedule monitoring"
        exit 1
    }

    log_message "✅ Monitoring scheduled"
    log_message "📊 First check in 5 minutes, then hourly"
    log_message "🤖 Claude agent will provide intelligent troubleshooting"
    log_message "📋 Monitor logs: $LOG_FILE"
}

# Display status
show_status() {
    log_message "📊 Training Status Summary"
    log_message "=========================="

    training_pid=$(cat "$TRAINING_PID_FILE" 2>/dev/null || echo "unknown")
    log_message "🎯 Training PID: $training_pid"
    log_message "📋 Training logs: /tmp/mnemosyne-logs/train.log"
    log_message "👀 Monitor logs: $LOG_FILE"
    log_message "⏰ Duration target: 9 hours"
    log_message "🤖 Intelligent monitoring: $(command -v claude >/dev/null && echo "enabled" || echo "basic")"

    # Show scheduled jobs
    log_message "📅 Scheduled monitoring jobs:"
    at -l 2>/dev/null | grep -q . && at -l | while read job_id rest; do
        log_message "   Job $job_id: $rest"
    done || log_message "   No jobs scheduled"

    log_message ""
    log_message "🔍 To monitor progress:"
    log_message "   tail -f /tmp/mnemosyne-logs/train.log"
    log_message "   tail -f $LOG_FILE"
    log_message ""
    log_message "🛑 To stop training:"
    log_message "   kill \$(cat $TRAINING_PID_FILE)"
    log_message ""
    log_message "📊 To check Ray cluster:"
    log_message "   export KUBECONFIG=~/.kube/config-microk8s"
    log_message "   kubectl get pods -n ray-cluster"
}

# Main function
main() {
    echo "🧪 Monitored Training Startup"
    echo "============================="
    echo "🎯 Starting 9-hour smoke test with Claude agent monitoring"
    echo ""

    # Run startup sequence
    check_prerequisites
    cleanup_existing
    start_training
    setup_monitoring
    show_status

    echo ""
    echo "✅ Monitored training started successfully!"
    echo "🤖 Claude agent will monitor and fix issues automatically"
    echo "📊 Check back in a few hours or monitor the logs"
}

# Handle interruption
trap 'log_message "⚠️ Startup interrupted"; exit 130' INT

# Run main function
main "$@"
