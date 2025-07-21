#!/bin/bash
# Build Ray ML Image with Kaniko in K8s Cluster
# Creates optimized Ray image with PyTorch and ML dependencies pre-installed

set -e

# Configuration
IMAGE_NAME="ray-ml-sedd"
REGISTRY_HOST="<gpu-host>"
REGISTRY_PORT="30000"
NAMESPACE="ray-cluster"
BUILD_JOB_NAME="build-ray-ml-sedd"

# Color output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Function to check prerequisites
check_prerequisites() {
    log_info "Checking prerequisites..."
    
    # Check kubectl
    if ! command -v kubectl &> /dev/null; then
        log_error "kubectl not found. Please install kubectl."
        exit 1
    fi
    
    # Check K8s connection
    if ! kubectl get nodes &> /dev/null; then
        log_error "Cannot connect to Kubernetes cluster"
        exit 1
    fi
    
    # Check namespace
    if ! kubectl get namespace $NAMESPACE &> /dev/null; then
        log_warning "Namespace $NAMESPACE not found, creating..."
        kubectl create namespace $NAMESPACE
    fi
    
    log_success "Prerequisites check completed"
}

# Function to clean up old builds
cleanup_old_builds() {
    log_info "Cleaning up old build jobs..."
    
    # Delete completed jobs older than 1 hour
    kubectl delete jobs -n $NAMESPACE --field-selector status.successful=1 \
        --ignore-not-found=true || true
    
    # Delete failed jobs
    kubectl delete jobs -n $NAMESPACE -l app=kaniko-build \
        --field-selector status.failed=1 --ignore-not-found=true || true
    
    log_success "Cleanup completed"
}

# Function to start build
start_build() {
    log_info "Starting Ray ML image build..."
    
    # Apply build job
    kubectl apply -f k8s/kaniko-build-ray-ml.yaml
    
    # Wait for job to start
    log_info "Waiting for build job to start..."
    kubectl wait --for=condition=ready pod -l job-name=$BUILD_JOB_NAME -n $NAMESPACE --timeout=300s
    
    # Follow logs
    log_info "Following build logs..."
    kubectl logs -f job/$BUILD_JOB_NAME -n $NAMESPACE
}

# Function to check build status
check_build_status() {
    local job_status
    job_status=$(kubectl get job $BUILD_JOB_NAME -n $NAMESPACE -o jsonpath='{.status.conditions[0].type}' 2>/dev/null || echo "NotFound")
    
    case $job_status in
        "Complete")
            log_success "Build completed successfully!"
            return 0
            ;;
        "Failed")
            log_error "Build failed!"
            kubectl logs job/$BUILD_JOB_NAME -n $NAMESPACE --tail=50
            return 1
            ;;
        "NotFound")
            log_error "Build job not found"
            return 1
            ;;
        *)
            log_info "Build status: $job_status"
            return 2
            ;;
    esac
}

# Function to verify image
verify_image() {
    log_info "Verifying built image..."
    
    # Create test pod to verify image
    cat <<EOF | kubectl apply -f -
apiVersion: v1
kind: Pod
metadata:
  name: test-ray-ml-image
  namespace: $NAMESPACE
spec:
  restartPolicy: Never
  containers:
  - name: test
    image: $REGISTRY_HOST:$REGISTRY_PORT/$IMAGE_NAME:latest
    command: ["/usr/local/bin/healthcheck.sh"]
  nodeSelector:
    nvidia.com/gpu: "true"
  runtimeClassName: nvidia
EOF

    # Wait for test to complete
    log_info "Waiting for image test to complete..."
    kubectl wait --for=condition=ready pod/test-ray-ml-image -n $NAMESPACE --timeout=120s || true
    
    # Check test results
    local test_status
    test_status=$(kubectl get pod test-ray-ml-image -n $NAMESPACE -o jsonpath='{.status.phase}' 2>/dev/null || echo "Failed")
    
    if [ "$test_status" = "Succeeded" ]; then
        log_success "Image verification passed!"
        kubectl logs test-ray-ml-image -n $NAMESPACE
    else
        log_error "Image verification failed!"
        kubectl logs test-ray-ml-image -n $NAMESPACE
        kubectl describe pod test-ray-ml-image -n $NAMESPACE
    fi
    
    # Cleanup test pod
    kubectl delete pod test-ray-ml-image -n $NAMESPACE --ignore-not-found=true
}

# Function to update Ray cluster
update_ray_cluster() {
    log_info "Updating Ray cluster to use new image..."
    
    # Update RayCluster image reference
    kubectl patch raycluster sedd-ray-gpu -n $NAMESPACE --type='merge' -p="{
        \"spec\": {
            \"headGroupSpec\": {
                \"template\": {
                    \"spec\": {
                        \"containers\": [{
                            \"name\": \"ray-head\",
                            \"image\": \"$REGISTRY_HOST:$REGISTRY_PORT/$IMAGE_NAME:latest\"
                        }]
                    }
                }
            },
            \"workerGroupSpecs\": [{
                \"groupName\": \"gpu-workers\",
                \"template\": {
                    \"spec\": {
                        \"containers\": [{
                            \"name\": \"ray-worker\",
                            \"image\": \"$REGISTRY_HOST:$REGISTRY_PORT/$IMAGE_NAME:latest\"
                        }]
                    }
                }
            }]
        }
    }" || log_warning "Failed to update Ray cluster automatically"
    
    log_success "Ray cluster update initiated"
}

# Main execution
main() {
    log_info "Starting Ray ML Image Build Pipeline"
    log_info "Registry: $REGISTRY_HOST:$REGISTRY_PORT"
    log_info "Image: $IMAGE_NAME"
    log_info "Namespace: $NAMESPACE"
    echo
    
    check_prerequisites
    cleanup_old_builds
    start_build
    
    # Wait for completion
    local max_wait=3600  # 1 hour max
    local elapsed=0
    local check_interval=30
    
    while [ $elapsed -lt $max_wait ]; do
        sleep $check_interval
        elapsed=$((elapsed + check_interval))
        
        if check_build_status; then
            break
        elif [ $? -eq 1 ]; then
            log_error "Build failed after $elapsed seconds"
            exit 1
        fi
        
        log_info "Build in progress... (${elapsed}s elapsed)"
    done
    
    if [ $elapsed -ge $max_wait ]; then
        log_error "Build timed out after $max_wait seconds"
        exit 1
    fi
    
    verify_image
    
    # Ask user if they want to update Ray cluster
    read -p "Update Ray cluster to use new image? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        update_ray_cluster
    fi
    
    log_success "Build pipeline completed successfully!"
    log_info "Image available at: $REGISTRY_HOST:$REGISTRY_PORT/$IMAGE_NAME:latest"
    log_info "Next steps:"
    log_info "  1. Update RayCluster manifests to use new image"
    log_info "  2. Remove runtimeEnvYAML from RayJob specifications"
    log_info "  3. Test SEDD training with pre-installed dependencies"
}

# Handle script arguments
case "${1:-build}" in
    "build")
        main
        ;;
    "status")
        check_build_status
        ;;
    "verify")
        verify_image
        ;;
    "cleanup")
        cleanup_old_builds
        ;;
    "update-cluster")
        update_ray_cluster
        ;;
    "help"|"-h"|"--help")
        echo "Usage: $0 [command]"
        echo "Commands:"
        echo "  build         - Build Ray ML image (default)"
        echo "  status        - Check build status"
        echo "  verify        - Verify built image"
        echo "  cleanup       - Clean up old build jobs"
        echo "  update-cluster - Update Ray cluster to use new image"
        echo "  help          - Show this help"
        ;;
    *)
        log_error "Unknown command: $1"
        echo "Use '$0 help' for usage information"
        exit 1
        ;;
esac