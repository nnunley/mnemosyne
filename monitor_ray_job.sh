#!/bin/bash
# Monitor Ray job status and logs

set -e

JOB_ID="${1:-raysubmit_LAbz1hyJRc8FY7VC}"
RAY_ADDRESS="${RAY_ADDRESS:-http://<gpu-host>:31265}"

echo "🔍 Monitoring Ray job: $JOB_ID"
echo "📡 Ray dashboard: $RAY_ADDRESS"
echo ""

# Function to check job status
check_status() {
    ray job status "$JOB_ID" 2>/dev/null | grep -E "Status for job|Status message" || true
}

# Function to get recent logs
get_logs() {
    ray job logs "$JOB_ID" 2>/dev/null | tail -50 || true
}

# Monitor loop
while true; do
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Job Status:"
    check_status
    
    echo ""
    echo "Recent logs:"
    get_logs
    
    # Check if job is complete
    status=$(ray job status "$JOB_ID" 2>/dev/null || true)
    if echo "$status" | grep -E "SUCCEEDED|FAILED|STOPPED" > /dev/null; then
        echo ""
        echo "Job completed with status:"
        echo "$status"
        break
    fi
    
    # Wait before next check
    sleep 30
done

echo ""
echo "✅ Monitoring complete"