#!/bin/bash
"""
Smart Training Monitor with PID Management
==========================================

An intelligent monitoring script that:
1. Checks if previous instance is running
2. Saves PID to prevent duplicates
3. Monitors Ray cluster and training progress
4. Calls Claude Code agent for intelligent fixes
5. Schedules itself with `at` command
"""

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="/tmp/mnemosyne-training-monitor.pid"
LOG_FILE="/tmp/mnemosyne-training-monitor.log"
CLAUDE_AGENT_LOG="/tmp/claude-agent-calls.log"
PROJECT_DIR="/home/user/development/diffusion_model"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log_message() {
    local timestamp=$(date '+%Y-%m-%d %H:%M:%S')
    echo -e "${timestamp} $1" | tee -a "$LOG_FILE"
}

check_previous_instance() {
    """Check if previous monitoring instance is still running."""

    if [[ -f "$PID_FILE" ]]; then
        local prev_pid=$(cat "$PID_FILE")
        log_message "${BLUE}🔍 Checking previous instance PID: $prev_pid${NC}"

        if ps -p "$prev_pid" > /dev/null 2>&1; then
            # Previous instance still running
            local prev_cmd=$(ps -p "$prev_pid" -o comm= 2>/dev/null)
            log_message "${YELLOW}⚠️ Previous monitor still running (PID: $prev_pid, CMD: $prev_cmd)${NC}"

            # Check how long it's been running
            local start_time=$(ps -p "$prev_pid" -o lstart= 2>/dev/null)
            log_message "${BLUE}   Started: $start_time${NC}"

            # If it's been running more than 2 hours, kill it
            local running_hours=$(ps -p "$prev_pid" -o etime= | awk -F: '{if(NF==3) print $1; else print 0}')
            if [[ $running_hours -gt 2 ]]; then
                log_message "${RED}🚫 Previous instance running too long, killing...${NC}"
                kill -TERM "$prev_pid" 2>/dev/null || kill -KILL "$prev_pid" 2>/dev/null
                sleep 2
                rm -f "$PID_FILE"
            else
                log_message "${GREEN}✅ Previous instance healthy, exiting${NC}"
                exit 0
            fi
        else
            # PID file exists but process is dead
            log_message "${YELLOW}🧹 Cleaning up stale PID file${NC}"
            rm -f "$PID_FILE"
        fi
    fi
}

save_current_pid() {
    """Save current process PID."""
    echo $$ > "$PID_FILE"
    log_message "${GREEN}💾 Saved current PID: $$ to $PID_FILE${NC}"
}

cleanup_on_exit() {
    """Cleanup when script exits."""
    log_message "${BLUE}🏁 Monitor exiting, cleaning up PID file${NC}"
    rm -f "$PID_FILE"
}

check_ray_cluster() {
    """Check Ray cluster health."""
    log_message "${BLUE}🎯 Checking Ray cluster...${NC}"

    local ray_status=$(curl -s "http://<gpu-host>:30265/api/cluster_status" | jq -r '.result' 2>/dev/null || echo "false")

    if [[ "$ray_status" == "true" ]]; then
        log_message "${GREEN}✅ Ray cluster healthy${NC}"
        return 0
    else
        log_message "${RED}❌ Ray cluster unhealthy${NC}"
        return 1
    fi
}

check_training_progress() {
    """Check training job progress."""
    log_message "${BLUE}🚀 Checking training progress...${NC}"

    # Check if training pods are running
    export KUBECONFIG=~/.kube/config-microk8s
    local running_pods=$(kubectl get pods -n ray-cluster --field-selector=status.phase=Running | grep mnemosyne | wc -l)

    if [[ $running_pods -gt 0 ]]; then
        log_message "${GREEN}✅ Training job running ($running_pods pods)${NC}"

        # Check recent logs for progress
        local latest_pod=$(kubectl get pods -n ray-cluster | grep mnemosyne | grep Running | head -1 | awk '{print $1}')
        if [[ -n "$latest_pod" ]]; then
            local recent_log=$(kubectl logs -n ray-cluster "$latest_pod" --tail=1 2>/dev/null || echo "No logs available")
            log_message "${BLUE}📋 Latest: ${recent_log:0:100}...${NC}"
        fi

        return 0
    else
        log_message "${YELLOW}⚠️ No training pods running${NC}"
        return 1
    fi
}

check_mlflow() {
    """Check MLflow server."""
    local mlflow_status=$(curl -s "http://<gpu-host>:30500/api/2.0/mlflow/experiments/list" -o /dev/null -w "%{http_code}" 2>/dev/null || echo "000")

    if [[ "$mlflow_status" == "200" ]]; then
        log_message "${GREEN}✅ MLflow server ready${NC}"
        return 0
    else
        log_message "${YELLOW}⏳ MLflow server starting (HTTP $mlflow_status)${NC}"
        return 1
    fi
}

check_system_resources() {
    """Check system resources and disk space."""
    log_message "${BLUE}💻 Checking system resources...${NC}"

    # Check disk space for Ray temp directory
    local ray_disk_usage=$(df /tmp | tail -1 | awk '{print $5}' | sed 's/%//')
    if [[ $ray_disk_usage -gt 90 ]]; then
        log_message "${RED}🚨 High disk usage: $ray_disk_usage%${NC}"
        return 1
    else
        log_message "${GREEN}✅ Disk usage OK: $ray_disk_usage%${NC}"
    fi

    # Check memory usage
    local memory_usage=$(free | grep Mem | awk '{printf "%.0f", $3/$2 * 100.0}')
    if [[ $memory_usage -gt 90 ]]; then
        log_message "${YELLOW}⚠️ High memory usage: $memory_usage%${NC}"
    else
        log_message "${GREEN}✅ Memory usage OK: $memory_usage%${NC}"
    fi

    return 0
}

call_claude_agent() {
    """Call Claude Code agent for intelligent troubleshooting."""
    local issue_description="$1"
    local recovery_context="$2"

    log_message "${BLUE}🤖 Calling Claude Code agent for issue: $issue_description${NC}"

    local claude_prompt="AUTOMATED MONITORING ALERT

Issue: $issue_description
Context: $recovery_context
Time: $(date)
Project: Mnemosyne Diffusion Model Training

Please analyze this issue and provide specific kubectl/bash commands to resolve it.
Focus on:
1. Quick diagnosis commands to understand the problem
2. Immediate fix commands
3. Prevention steps

Keep response concise and actionable. Provide only the essential commands needed."

    # Save the prompt for Claude
    local claude_request_file="/tmp/claude-request-$(date +%s).txt"
    echo "$claude_prompt" > "$claude_request_file"

    log_message "${BLUE}🤖 Claude request saved to: $claude_request_file${NC}"
    echo "$(date '+%Y-%m-%d %H:%M:%S') - Issue: $issue_description" >> "$CLAUDE_AGENT_LOG"

    # For now, just log the request. In future, could integrate with Claude API
    log_message "${YELLOW}📝 Claude agent would be called with: $claude_request_file${NC}"

    return 0
}

perform_health_check() {
    """Perform comprehensive health check."""
    log_message "${BLUE}🏥 Performing health check...${NC}"

    local issues=()

    # Check Ray cluster
    if ! check_ray_cluster; then
        issues+=("Ray cluster unhealthy")
    fi

    # Check training progress
    if ! check_training_progress; then
        issues+=("Training not progressing")
    fi

    # Check MLflow
    check_mlflow # Non-critical, don't add to issues

    # Check system resources
    if ! check_system_resources; then
        issues+=("System resource issues")
    fi

    # Handle issues
    if [[ ${#issues[@]} -gt 0 ]]; then
        local issue_summary=$(IFS=", "; echo "${issues[*]}")
        log_message "${RED}🚨 Issues detected: $issue_summary${NC}"

        # Call Claude agent for help
        call_claude_agent "$issue_summary" "Ray cluster monitoring detected multiple issues requiring intervention"

        return 1
    else
        log_message "${GREEN}✅ All systems healthy${NC}"
        return 0
    fi
}

schedule_next_check() {
    """Schedule next monitoring check."""
    local next_check_time="now + 1 hour"

    log_message "${BLUE}⏰ Scheduling next check for: $next_check_time${NC}"

    # Schedule using at command
    echo "$0" | at "$next_check_time" 2>/dev/null

    if [[ $? -eq 0 ]]; then
        log_message "${GREEN}✅ Next check scheduled successfully${NC}"
    else
        log_message "${RED}❌ Failed to schedule next check${NC}"
    fi
}

main() {
    """Main monitoring function."""

    log_message "${GREEN}🚀 Starting Mnemosyne training monitor${NC}"
    log_message "${BLUE}📍 Working directory: $PROJECT_DIR${NC}"

    # Set up signal handlers
    trap cleanup_on_exit EXIT INT TERM

    # Check for previous instance
    check_previous_instance

    # Save current PID
    save_current_pid

    # Change to project directory
    cd "$PROJECT_DIR" || {
        log_message "${RED}❌ Could not change to project directory: $PROJECT_DIR${NC}"
        exit 1
    }

    # Perform health check
    perform_health_check
    local health_status=$?

    # Run progress checker
    log_message "${BLUE}📊 Running detailed progress check...${NC}"
    python /tmp/check-cluster-progress.py >> "$LOG_FILE" 2>&1

    # Schedule next check
    schedule_next_check

    # Final status
    if [[ $health_status -eq 0 ]]; then
        log_message "${GREEN}🎯 Monitoring cycle completed successfully${NC}"
    else
        log_message "${YELLOW}⚠️ Monitoring detected issues requiring attention${NC}"
    fi

    log_message "${BLUE}📝 Monitor logs: $LOG_FILE${NC}"
    log_message "${BLUE}🤖 Claude calls: $CLAUDE_AGENT_LOG${NC}"
}

# Run main function
main "$@"
