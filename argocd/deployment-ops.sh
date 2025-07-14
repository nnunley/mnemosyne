#!/bin/bash
# ArgoCD Deployment Operations for SEDD Training
set -e

export KUBECONFIG=~/.kube/k3s-workstation-config
ARGOCD_NAMESPACE="argocd"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log_info() { echo -e "${BLUE}[INFO]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }
log_success() { echo -e "${GREEN}[SUCCESS]${NC} $1"; }

# Function to get application status
get_app_status() {
    local app_name=$1
    kubectl get application $app_name -n $ARGOCD_NAMESPACE -o jsonpath='{.status.sync.status}' 2>/dev/null || echo "Unknown"
}

# Function to get application health
get_app_health() {
    local app_name=$1
    kubectl get application $app_name -n $ARGOCD_NAMESPACE -o jsonpath='{.status.health.status}' 2>/dev/null || echo "Unknown"
}

# Function to list application history
list_app_history() {
    local app_name=$1
    log_info "Deployment history for $app_name:"
    kubectl get application $app_name -n $ARGOCD_NAMESPACE -o jsonpath='{.status.history[*].revision}' | tr ' ' '\n' | nl
}

# Function to rollback application
rollback_app() {
    local app_name=$1
    local target_revision=$2

    log_info "Rolling back $app_name to revision $target_revision..."

    # Perform rollback using ArgoCD CLI or kubectl patch
    kubectl patch application $app_name -n $ARGOCD_NAMESPACE --type merge --patch "{
        \"spec\": {
            \"source\": {
                \"targetRevision\": \"$target_revision\"
            }
        }
    }"

    log_success "Rollback initiated for $app_name to revision $target_revision"
}

# Function to sync application
sync_app() {
    local app_name=$1
    log_info "Syncing application $app_name..."

    kubectl patch application $app_name -n $ARGOCD_NAMESPACE --type merge --patch '{
        "operation": {
            "sync": {
                "syncStrategy": {
                    "apply": {
                        "force": true
                    }
                }
            }
        }
    }'

    log_success "Sync initiated for $app_name"
}

# Function to show deployment status
show_status() {
    log_info "=== SEDD Training Infrastructure Status ==="
    echo ""

    local apps=("ray-cluster-gpu" "sedd-training-jobs" "sedd-monitoring")

    for app in "${apps[@]}"; do
        if kubectl get application $app -n $ARGOCD_NAMESPACE &>/dev/null; then
            local status=$(get_app_status $app)
            local health=$(get_app_health $app)
            printf "%-20s | Status: %-10s | Health: %-10s\n" "$app" "$status" "$health"
        else
            printf "%-20s | Status: %-10s | Health: %-10s\n" "$app" "NotFound" "N/A"
        fi
    done

    echo ""
    log_info "Ray Cluster Pods:"
    kubectl get pods -n ray-cluster 2>/dev/null || log_warn "No Ray cluster namespace found"

    echo ""
    log_info "Training Jobs:"
    kubectl get jobs -n default -l app=sedd-training 2>/dev/null || log_warn "No training jobs found"
}

# Function to deploy Ray cluster
deploy_ray() {
    log_info "Deploying Ray cluster with GPU support..."

    # Apply the tracking configuration
    kubectl apply -f argocd/ray-deployment-tracking.yaml

    # Sync the Ray cluster application
    sync_app "ray-cluster-gpu"

    log_success "Ray cluster deployment initiated"
    log_info "Monitor status with: ./argocd/deployment-ops.sh status"
}

# Function to create deployment snapshot
create_snapshot() {
    local snapshot_name=${1:-"snapshot-$(date +%Y%m%d-%H%M%S)"}

    log_info "Creating deployment snapshot: $snapshot_name"

    # Create snapshot directory
    mkdir -p "argocd/snapshots/$snapshot_name"

    # Save application states
    for app in ray-cluster-gpu sedd-training-jobs sedd-monitoring; do
        if kubectl get application $app -n $ARGOCD_NAMESPACE &>/dev/null; then
            kubectl get application $app -n $ARGOCD_NAMESPACE -o yaml > "argocd/snapshots/$snapshot_name/$app.yaml"
        fi
    done

    # Save current git commit
    git rev-parse HEAD > "argocd/snapshots/$snapshot_name/git-commit.txt"

    # Save cluster state
    kubectl get pods --all-namespaces -o wide > "argocd/snapshots/$snapshot_name/cluster-pods.txt"
    kubectl get nodes -o wide > "argocd/snapshots/$snapshot_name/cluster-nodes.txt"

    log_success "Snapshot created at argocd/snapshots/$snapshot_name"
}

# Function to restore from snapshot
restore_snapshot() {
    local snapshot_name=$1

    if [[ -z "$snapshot_name" ]]; then
        log_error "Please specify snapshot name"
        log_info "Available snapshots:"
        ls -la argocd/snapshots/ 2>/dev/null || log_warn "No snapshots found"
        return 1
    fi

    if [[ ! -d "argocd/snapshots/$snapshot_name" ]]; then
        log_error "Snapshot $snapshot_name not found"
        return 1
    fi

    log_info "Restoring from snapshot: $snapshot_name"

    # Get git commit from snapshot
    local git_commit=$(cat "argocd/snapshots/$snapshot_name/git-commit.txt" 2>/dev/null || echo "main")

    # Restore applications
    for app_file in argocd/snapshots/$snapshot_name/*.yaml; do
        if [[ -f "$app_file" ]]; then
            log_info "Restoring $(basename $app_file .yaml)..."
            kubectl apply -f "$app_file"
        fi
    done

    # Update target revision to snapshot commit
    for app in ray-cluster-gpu sedd-training-jobs sedd-monitoring; do
        if kubectl get application $app -n $ARGOCD_NAMESPACE &>/dev/null; then
            rollback_app $app $git_commit
        fi
    done

    log_success "Restore from snapshot $snapshot_name completed"
}

# Main command handling
case "${1:-status}" in
    "status")
        show_status
        ;;
    "deploy-ray")
        deploy_ray
        ;;
    "sync")
        if [[ -z "$2" ]]; then
            log_error "Please specify application name"
            exit 1
        fi
        sync_app "$2"
        ;;
    "rollback")
        if [[ -z "$2" || -z "$3" ]]; then
            log_error "Usage: $0 rollback <app-name> <revision>"
            exit 1
        fi
        rollback_app "$2" "$3"
        ;;
    "history")
        if [[ -z "$2" ]]; then
            log_error "Please specify application name"
            exit 1
        fi
        list_app_history "$2"
        ;;
    "snapshot")
        create_snapshot "$2"
        ;;
    "restore")
        restore_snapshot "$2"
        ;;
    "help")
        echo "ArgoCD Deployment Operations for SEDD Training"
        echo ""
        echo "Usage: $0 <command> [args]"
        echo ""
        echo "Commands:"
        echo "  status                    - Show deployment status"
        echo "  deploy-ray               - Deploy Ray cluster"
        echo "  sync <app-name>          - Sync application"
        echo "  rollback <app> <rev>     - Rollback to revision"
        echo "  history <app-name>       - Show deployment history"
        echo "  snapshot [name]          - Create deployment snapshot"
        echo "  restore <snapshot>       - Restore from snapshot"
        echo "  help                     - Show this help"
        echo ""
        echo "Examples:"
        echo "  $0 status"
        echo "  $0 deploy-ray"
        echo "  $0 rollback ray-cluster-gpu abc123"
        echo "  $0 snapshot before-gpu-update"
        echo "  $0 restore before-gpu-update"
        ;;
    *)
        log_error "Unknown command: $1"
        log_info "Use '$0 help' for usage information"
        exit 1
        ;;
esac
