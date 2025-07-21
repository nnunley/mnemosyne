#!/bin/bash
# Quick Deployment Script for Ray ML Stack
# Builds custom image and deploys SEDD training environment

set -e

# Color output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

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

# Configuration
NAMESPACE="ray-cluster"

# Function to show usage
usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --build-image     Build custom Ray ML image"
    echo "  --deploy-cluster  Deploy Ray cluster with custom image"
    echo "  --run-training    Submit SEDD training job"
    echo "  --full-stack      Build, deploy, and run everything (default)"
    echo "  --status          Show status of all components"
    echo "  --cleanup         Clean up all resources"
    echo "  --help            Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0                          # Full deployment"
    echo "  $0 --build-image            # Just build image"
    echo "  $0 --deploy-cluster         # Just deploy cluster"
    echo "  $0 --run-training           # Just run training"
    echo "  $0 --status                 # Check status"
}

# Function to build image
build_image() {
    log_info "Building custom Ray ML image..."
    ./scripts/build-ray-ml-image.sh build
}

# Function to deploy cluster
deploy_cluster() {
    log_info "Deploying Ray cluster with custom image..."
    
    # Apply GPU-enabled Ray cluster
    kubectl apply -f k8s/raycluster-gpu.yaml
    
    # Wait for cluster to be ready
    log_info "Waiting for Ray cluster to be ready..."
    kubectl wait --for=condition=ready pod -l ray.io/cluster=sedd-ray-gpu -n $NAMESPACE --timeout=300s
    
    # Show cluster status
    kubectl get raycluster -n $NAMESPACE
    kubectl get pods -n $NAMESPACE -l ray.io/cluster=sedd-ray-gpu
    
    log_success "Ray cluster deployed successfully!"
}

# Function to run training
run_training() {
    log_info "Submitting SEDD training job..."
    
    # Submit RayJob
    kubectl apply -f k8s/sedd-stage1-rayjob.yaml
    
    # Show job status
    kubectl get rayjobs -n $NAMESPACE
    
    log_info "Training job submitted. Monitor with:"
    log_info "  kubectl get rayjobs -n $NAMESPACE"
    log_info "  kubectl logs -f job/sedd-stage1-training -n $NAMESPACE"
    log_info "  MLflow: http://<gpu-host>:30500"
}

# Function to show status
show_status() {
    log_info "Checking Ray ML Stack status..."
    echo ""
    
    log_info "Ray Clusters:"
    kubectl get raycluster -n $NAMESPACE || log_warning "No Ray clusters found"
    echo ""
    
    log_info "Ray Jobs:"
    kubectl get rayjobs -n $NAMESPACE || log_warning "No Ray jobs found"
    echo ""
    
    log_info "Pods:"
    kubectl get pods -n $NAMESPACE -l ray.io/cluster=sedd-ray-gpu || log_warning "No Ray pods found"
    echo ""
    
    log_info "Build Jobs:"
    kubectl get jobs -n $NAMESPACE -l app=kaniko-build || log_warning "No build jobs found"
    echo ""
    
    log_info "Monitoring URLs:"
    log_info "  Ray Dashboard: http://<gpu-host>:31021"
    log_info "  MLflow: http://<gpu-host>:30500"
    log_info "  Grafana: http://<gpu-host>:30301"
}

# Function to cleanup
cleanup_all() {
    log_warning "Cleaning up all Ray ML Stack resources..."
    
    # Delete Ray jobs
    kubectl delete rayjobs -n $NAMESPACE --all --ignore-not-found=true
    
    # Delete Ray clusters
    kubectl delete raycluster -n $NAMESPACE --all --ignore-not-found=true
    
    # Delete build jobs
    kubectl delete jobs -n $NAMESPACE -l app=kaniko-build --ignore-not-found=true
    
    # Delete test pods
    kubectl delete pods -n $NAMESPACE -l app=test --ignore-not-found=true
    
    log_success "Cleanup completed"
}

# Function for full stack deployment
full_stack() {
    log_info "Starting full Ray ML Stack deployment..."
    echo ""
    
    build_image
    echo ""
    
    deploy_cluster
    echo ""
    
    run_training
    echo ""
    
    log_success "Full stack deployment completed!"
    show_status
}

# Main execution
case "${1:-full-stack}" in
    "--build-image")
        build_image
        ;;
    "--deploy-cluster")
        deploy_cluster
        ;;
    "--run-training")
        run_training
        ;;
    "--full-stack"|"")
        full_stack
        ;;
    "--status")
        show_status
        ;;
    "--cleanup")
        cleanup_all
        ;;
    "--help"|"-h")
        usage
        ;;
    *)
        log_error "Unknown option: $1"
        usage
        exit 1
        ;;
esac