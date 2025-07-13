#!/bin/bash
"""
Training Job Monitor
===================

Monitors the 9-hour smoke test training and applies fixes if needed.
Scheduled to run every hour via `at` command.

Checks:
- Ray cluster health
- Training process status
- GPU memory usage
- Log file health
- Automatic recovery attempts
"""

# Configuration
KUBECONFIG="$HOME/.kube/config-microk8s"
LOG_FILE="/tmp/training-monitor.log"
TRAINING_PID_FILE="/tmp/training.pid"
MONITOR_PID_FILE="/tmp/training-monitor.pid"
MAX_RECOVERY_ATTEMPTS=3
RECOVERY_COUNT_FILE="/tmp/recovery_count"

# Logging function
log_message() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$LOG_FILE"
}

# PID management functions
check_previous_monitor() {
    """Check if previous monitoring instance is still running."""

    if [[ -f "$MONITOR_PID_FILE" ]]; then
        local prev_pid=$(cat "$MONITOR_PID_FILE")
        log_message "🔍 Checking previous monitor instance PID: $prev_pid"

        if ps -p "$prev_pid" > /dev/null 2>&1; then
            # Previous instance still running
            local prev_cmd=$(ps -p "$prev_pid" -o comm= 2>/dev/null)
            log_message "⚠️ Previous monitor still running (PID: $prev_pid, CMD: $prev_cmd)"

            # Check how long it's been running
            local running_minutes=$(ps -p "$prev_pid" -o etime= | awk -F: '{if(NF==3) print $2; else if(NF==2) print $1; else print 0}')
            if [[ $running_minutes -gt 120 ]]; then
                log_message "🚫 Previous instance running too long (${running_minutes}m), killing..."
                kill -TERM "$prev_pid" 2>/dev/null || kill -KILL "$prev_pid" 2>/dev/null
                sleep 2
                rm -f "$MONITOR_PID_FILE"
            else
                log_message "✅ Previous instance healthy, exiting to avoid duplication"
                exit 0
            fi
        else
            # PID file exists but process is dead
            log_message "🧹 Cleaning up stale monitor PID file"
            rm -f "$MONITOR_PID_FILE"
        fi
    fi
}

save_monitor_pid() {
    """Save current monitor process PID."""
    echo $$ > "$MONITOR_PID_FILE"
    log_message "💾 Saved monitor PID: $$ to $MONITOR_PID_FILE"
}

cleanup_monitor_pid() {
    """Cleanup when monitor exits."""
    log_message "🏁 Monitor exiting, cleaning up PID file"
    rm -f "$MONITOR_PID_FILE"
}

# Set up signal handlers for cleanup
trap cleanup_monitor_pid EXIT INT TERM

# Initialize recovery counter
if [[ ! -f "$RECOVERY_COUNT_FILE" ]]; then
    echo "0" > "$RECOVERY_COUNT_FILE"
fi

# Check for previous instance and save current PID
check_previous_monitor
save_monitor_pid

log_message "🔍 Starting training job health check..."

# Check 1: Ray cluster health
check_ray_cluster() {
    log_message "📡 Checking Ray cluster status..."

    export KUBECONFIG="$KUBECONFIG"

    # Check if Ray head is running
    ray_head_status=$(kubectl get pods -n ray-cluster -l component=ray-head --no-headers 2>/dev/null | awk '{print $3}')

    if [[ "$ray_head_status" != "Running" ]]; then
        log_message "❌ Ray head not running: $ray_head_status"
        return 1
    fi

    # Check if Ray worker is running
    ray_worker_status=$(kubectl get pods -n ray-cluster -l component=ray-worker --no-headers 2>/dev/null | awk '{print $3}')

    if [[ "$ray_worker_status" != "Running" ]]; then
        log_message "❌ Ray worker not running: $ray_worker_status"
        return 1
    fi

    log_message "✅ Ray cluster is healthy"
    return 0
}

# Check 2: Training process status
check_training_process() {
    log_message "🎯 Checking training process..."

    if [[ -f "$TRAINING_PID_FILE" ]]; then
        training_pid=$(cat "$TRAINING_PID_FILE")

        if ps -p "$training_pid" > /dev/null 2>&1; then
            log_message "✅ Training process running (PID: $training_pid)"

            # Check if process is consuming resources (not stuck)
            cpu_usage=$(ps -p "$training_pid" -o %cpu --no-headers 2>/dev/null | tr -d ' ')
            if [[ -n "$cpu_usage" ]] && (( $(echo "$cpu_usage > 0.1" | bc -l) )); then
                log_message "✅ Training process active (CPU: $cpu_usage%)"
                return 0
            else
                log_message "⚠️ Training process appears stuck (CPU: $cpu_usage%)"
                return 1
            fi
        else
            log_message "❌ Training process not found (PID: $training_pid)"
            return 1
        fi
    else
        log_message "⚠️ No training PID file found"
        return 1
    fi
}

# Check 3: GPU availability and memory
check_gpu_health() {
    log_message "🖥️ Checking GPU health..."

    if command -v nvidia-smi >/dev/null 2>&1; then
        # Check GPU utilization
        gpu_util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
        gpu_memory=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)

        if [[ -n "$gpu_util" ]]; then
            log_message "📊 GPU utilization: $gpu_util% | Memory: $gpu_memory"

            # Check for concerning patterns
            if (( gpu_util < 5 )); then
                log_message "⚠️ Low GPU utilization - possible training issue"
                return 1
            fi

            log_message "✅ GPU health looks good"
            return 0
        else
            log_message "❌ Cannot read GPU status"
            return 1
        fi
    else
        log_message "ℹ️ nvidia-smi not available (local monitoring)"
        return 0
    fi
}

# Check 4: Log file health
check_training_logs() {
    log_message "📋 Checking training logs..."

    training_log="/tmp/mnemosyne-logs/train.log"

    if [[ -f "$training_log" ]]; then
        # Check if log has been updated recently (within last 10 minutes)
        last_modified=$(stat -f %m "$training_log" 2>/dev/null || stat -c %Y "$training_log" 2>/dev/null)
        current_time=$(date +%s)
        time_diff=$((current_time - last_modified))

        if (( time_diff < 600 )); then
            log_message "✅ Training logs are recent (${time_diff}s ago)"

            # Check for error patterns
            if tail -50 "$training_log" | grep -qi "error\|exception\|failed"; then
                log_message "⚠️ Found errors in recent logs"
                return 1
            fi

            return 0
        else
            log_message "⚠️ Training logs are stale (${time_diff}s old)"
            return 1
        fi
    else
        log_message "⚠️ Training log file not found"
        return 1
    fi
}

# Recovery function
attempt_recovery() {
    local recovery_count=$(cat "$RECOVERY_COUNT_FILE")

    if (( recovery_count >= MAX_RECOVERY_ATTEMPTS )); then
        log_message "❌ Maximum recovery attempts reached ($MAX_RECOVERY_ATTEMPTS). Manual intervention required."
        return 1
    fi

    log_message "🔧 Attempting recovery (attempt $((recovery_count + 1))/$MAX_RECOVERY_ATTEMPTS)..."
    echo $((recovery_count + 1)) > "$RECOVERY_COUNT_FILE"

    # Recovery strategy 1: Restart Ray cluster if unhealthy
    if ! check_ray_cluster; then
        log_message "🔄 Restarting Ray cluster..."

        export KUBECONFIG="$KUBECONFIG"

        # Delete and recreate Ray cluster
        kubectl delete -f /home/user/development/diffusion_model/kustomize/base/ray-cluster-simple.yaml -n ray-cluster 2>/dev/null || true
        sleep 30
        kubectl apply -f /home/user/development/diffusion_model/kustomize/base/ray-cluster-simple.yaml -n ray-cluster

        # Wait for cluster to be ready
        sleep 60

        if check_ray_cluster; then
            log_message "✅ Ray cluster restarted successfully"
        else
            log_message "❌ Ray cluster restart failed"
            return 1
        fi
    fi

    # Recovery strategy 2: Restart training if process is dead/stuck
    if ! check_training_process; then
        log_message "🔄 Restarting training process..."

        # Kill existing process if it exists
        if [[ -f "$TRAINING_PID_FILE" ]]; then
            old_pid=$(cat "$TRAINING_PID_FILE")
            kill -9 "$old_pid" 2>/dev/null || true
            rm -f "$TRAINING_PID_FILE"
        fi

        # Restart training
        cd /home/user/development/diffusion_model
        nohup python scripts/train-smoke-test.py --config configs/smoke_test_config.yaml --mode direct > /tmp/training-restart.log 2>&1 &
        new_pid=$!
        echo "$new_pid" > "$TRAINING_PID_FILE"

        log_message "✅ Training restarted with PID: $new_pid"
        sleep 10

        if check_training_process; then
            log_message "✅ Training process is running"
        else
            log_message "❌ Training restart failed"
            return 1
        fi
    fi

    log_message "✅ Recovery attempt completed"
    return 0
}

# Main health check function
main_health_check() {
    local issues=0

    # Run all health checks
    if ! check_ray_cluster; then
        ((issues++))
    fi

    if ! check_training_process; then
        ((issues++))
    fi

    if ! check_gpu_health; then
        ((issues++))
    fi

    if ! check_training_logs; then
        ((issues++))
    fi

    # Report status
    if (( issues == 0 )); then
        log_message "✅ All systems healthy - no action needed"

        # Reset recovery counter on successful check
        echo "0" > "$RECOVERY_COUNT_FILE"

        # Schedule next check
        schedule_next_check

        return 0
    else
        log_message "⚠️ Found $issues issues - attempting recovery..."

        if attempt_recovery; then
            log_message "✅ Recovery successful"
            schedule_next_check
            return 0
        else
            log_message "❌ Recovery failed - manual intervention required"

            # Send alert (could integrate with Slack, email, etc.)
            send_alert "Training job requires manual intervention"

            return 1
        fi
    fi
}

# Schedule next check
schedule_next_check() {
    # Schedule next check in 1 hour
    echo "/home/user/development/diffusion_model/scripts/monitor-training-job.sh" | at now + 1 hour 2>/dev/null || {
        log_message "⚠️ Failed to schedule next check - atd might not be running"
    }
}

# Call Claude Code agent for intelligent troubleshooting
call_claude_agent() {
    local issue_description="$1"
    local recovery_context="$2"

    log_message "🤖 Calling Claude Code agent for assistance..."

    # Prepare context for Claude
    local claude_prompt="I'm monitoring a 9-hour Mnemosyne diffusion model training job and detected issues that need intelligent troubleshooting.

ISSUE DETECTED: $issue_description

CURRENT STATUS:
$recovery_context

SYSTEM STATE:
- Ray cluster: $(check_ray_cluster && echo "healthy" || echo "unhealthy")
- Training process: $(check_training_process && echo "running" || echo "stopped/stuck")
- GPU health: $(check_gpu_health && echo "good" || echo "issues")
- Log freshness: $(check_training_logs && echo "recent" || echo "stale")

RECOVERY ATTEMPTS: $(cat "$RECOVERY_COUNT_FILE" 2>/dev/null || echo "0")/$MAX_RECOVERY_ATTEMPTS

Please analyze this situation and provide specific commands or steps to resolve the training issues. Focus on:
1. Root cause analysis
2. Specific fix commands
3. Prevention strategies
4. Whether to continue recovery or escalate

The training is running on a Kubernetes cluster with Ray for distributed computing."

    # Call Claude Code CLI
    local claude_response=""
    if command -v claude >/dev/null 2>&1; then
        # Use Claude CLI if available
        claude_response=$(echo "$claude_prompt" | claude --model sonnet-4 2>/dev/null)
    elif command -v curl >/dev/null 2>&1; then
        # Fallback to direct API call if configured
        local claude_api_key="$CLAUDE_API_KEY"
        if [[ -n "$claude_api_key" ]]; then
            claude_response=$(curl -s -X POST https://api.anthropic.com/v1/messages \
                -H "Content-Type: application/json" \
                -H "x-api-key: $claude_api_key" \
                -H "anthropic-version: 2023-06-01" \
                -d "{
                    \"model\": \"claude-3-sonnet-20240229\",
                    \"max_tokens\": 1024,
                    \"messages\": [{
                        \"role\": \"user\",
                        \"content\": \"$claude_prompt\"
                    }]
                }" 2>/dev/null | jq -r '.content[0].text' 2>/dev/null)
        fi
    fi

    if [[ -n "$claude_response" && "$claude_response" != "null" ]]; then
        log_message "🤖 Claude agent response received"
        echo "=== CLAUDE AGENT ANALYSIS ===" >> "$LOG_FILE"
        echo "$claude_response" >> "$LOG_FILE"
        echo "=================================" >> "$LOG_FILE"

        # Parse Claude's response for actionable commands
        parse_claude_recommendations "$claude_response"
    else
        log_message "⚠️ Could not reach Claude agent - proceeding with standard recovery"
        echo "Failed to contact Claude agent at $(date)" >> "$LOG_FILE"
    fi
}

# Parse and execute Claude's recommendations
parse_claude_recommendations() {
    local claude_response="$1"

    log_message "🔍 Parsing Claude's recommendations..."

    # Look for specific command patterns in Claude's response
    # This is a simple parser - could be enhanced with more sophisticated NLP

    # Extract commands between ```bash and ``` blocks
    local commands=$(echo "$claude_response" | sed -n '/```bash/,/```/p' | sed '1d;$d' 2>/dev/null)

    if [[ -n "$commands" ]]; then
        log_message "🛠️ Found executable commands from Claude:"
        echo "$commands" | while IFS= read -r cmd; do
            if [[ -n "$cmd" && ! "$cmd" =~ ^[[:space:]]*# ]]; then
                log_message "⚡ Executing: $cmd"

                # Execute command with safety checks
                if [[ "$cmd" =~ ^(kubectl|python|ray|docker) ]]; then
                    eval "$cmd" 2>&1 | tee -a "$LOG_FILE"
                else
                    log_message "⚠️ Skipping potentially unsafe command: $cmd"
                fi
            fi
        done
    fi

    # Check for escalation recommendation
    if echo "$claude_response" | grep -qi "escalate\|manual\|human\|intervention"; then
        log_message "🚨 Claude recommends human intervention"
        return 1
    fi

    return 0
}

# Enhanced send alert function with Claude integration
send_alert() {
    local message="$1"

    log_message "🚨 ALERT: $message"

    # Gather comprehensive context for Claude
    local system_context="
Ray Cluster Status: $(kubectl get pods -n ray-cluster --no-headers 2>/dev/null || echo "kubectl unavailable")
Recent Training Logs: $(tail -20 /tmp/mnemosyne-logs/train.log 2>/dev/null || echo "No training logs")
System Resources: $(top -l 1 -n 0 | head -10 2>/dev/null || echo "Resource info unavailable")
Disk Space: $(df -h /tmp 2>/dev/null || echo "Disk info unavailable")
"

    # Call Claude agent for intelligent analysis
    call_claude_agent "$message" "$system_context"

    # Log prominently
    echo "=== TRAINING JOB ALERT ===" >> "$LOG_FILE"
    echo "$message" >> "$LOG_FILE"
    echo "Time: $(date)" >> "$LOG_FILE"
    echo "Context: $system_context" >> "$LOG_FILE"
    echo "=========================" >> "$LOG_FILE"
}

# Progress report function
generate_progress_report() {
    log_message "📊 Generating progress report..."

    # Check training metrics from MLflow/Aim
    if command -v curl >/dev/null 2>&1; then
        # Try to get MLflow metrics
        mlflow_status=$(curl -s http://<gpu-host>:30500/api/2.0/mlflow/experiments/list 2>/dev/null | grep -o '"experiment_id"' | wc -l || echo "0")
        log_message "📈 MLflow experiments: $mlflow_status"
    fi

    # Check disk space
    disk_usage=$(df -h /tmp | tail -1 | awk '{print $5}')
    log_message "💾 Disk usage: $disk_usage"

    # Check uptime
    uptime_info=$(uptime | awk -F'up ' '{print $2}' | awk -F',' '{print $1}')
    log_message "⏰ System uptime: $uptime_info"
}

# Main execution
main() {
    log_message "🚀 Training monitor started"

    # Generate progress report
    generate_progress_report

    # Run main health check
    main_health_check

    local exit_code=$?

    log_message "🏁 Training monitor completed (exit code: $exit_code)"

    return $exit_code
}

# Run main function
main "$@"
