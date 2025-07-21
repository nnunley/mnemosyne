#!/bin/bash
# Script to manage HuggingFace token secret in Kubernetes

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
KUBECONFIG=${KUBECONFIG:-~/.kube/k3s-workstation-config}
SECRET_NAME=huggingface-credentials
NAMESPACE=ray-cluster

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${GREEN}🔐 HuggingFace Token Secret Management${NC}"
echo "======================================"

case "$1" in
    generate)
        echo -e "${YELLOW}Generating secret from .env file...${NC}"

        # Check if .env exists
        if [ ! -f "$PROJECT_ROOT/.env" ]; then
            echo -e "${RED}❌ .env file not found!${NC}"
            echo "   Please copy .env.example to .env and update with your values."
            exit 1
        fi

        # Run the render script
        cd "$PROJECT_ROOT"
        python scripts/render-k8s-configs.py

        echo -e "${GREEN}✅ Secret YAML generated at k8s/generated/hf-token-secret.yaml${NC}"
        ;;

    apply)
        echo -e "${YELLOW}Applying secret to cluster...${NC}"

        # Check if generated file exists
        if [ ! -f "$PROJECT_ROOT/k8s/generated/hf-token-secret.yaml" ]; then
            echo -e "${RED}❌ Generated secret not found!${NC}"
            echo "   Run '$0 generate' first."
            exit 1
        fi

        kubectl --kubeconfig=$KUBECONFIG apply -f "$PROJECT_ROOT/k8s/generated/hf-token-secret.yaml"
        echo -e "${GREEN}✅ Secret applied to cluster!${NC}"
        ;;

    create)
        # Backward compatibility - generate and apply
        echo -e "${YELLOW}Generating and applying secret...${NC}"
        $0 generate
        $0 apply
        ;;

    delete)
        echo -e "${YELLOW}Deleting secret...${NC}"
        kubectl --kubeconfig=$KUBECONFIG delete secret $SECRET_NAME \
            --namespace=$NAMESPACE \
            --ignore-not-found=true
        echo -e "${GREEN}✅ Secret deleted!${NC}"
        ;;

    verify)
        echo -e "${YELLOW}Verifying secret...${NC}"
        if kubectl --kubeconfig=$KUBECONFIG get secret $SECRET_NAME \
            --namespace=$NAMESPACE &> /dev/null; then
            echo -e "${GREEN}✅ Secret exists${NC}"

            # Show first 10 chars of token
            TOKEN=$(kubectl --kubeconfig=$KUBECONFIG get secret $SECRET_NAME \
                --namespace=$NAMESPACE \
                -o jsonpath='{.data.HF_TOKEN}' | base64 -d)
            echo -e "Token (first 10 chars): ${TOKEN:0:10}..."
        else
            echo -e "${RED}❌ Secret not found${NC}"
            exit 1
        fi
        ;;

    patch-raycluster)
        echo -e "${YELLOW}Patching RayCluster to use secret...${NC}"

        # Create patch to add secret to head and worker pods
        cat > /tmp/raycluster-patch.yaml << 'EOF'
spec:
  headGroupSpec:
    template:
      spec:
        containers:
        - name: ray-head
          envFrom:
          - secretRef:
              name: huggingface-credentials
  workerGroupSpecs:
  - template:
      spec:
        containers:
        - name: ray-worker
          envFrom:
          - secretRef:
              name: huggingface-credentials
EOF

        kubectl --kubeconfig=$KUBECONFIG patch raycluster sedd-ray-cluster-deps \
            --namespace=$NAMESPACE \
            --patch "$(cat /tmp/raycluster-patch.yaml)" \
            --type=merge

        echo -e "${GREEN}✅ RayCluster patched!${NC}"
        rm -f /tmp/raycluster-patch.yaml
        ;;

    *)
        echo "Usage: $0 {create|delete|verify|patch-raycluster}"
        echo ""
        echo "Examples:"
        echo "  $0 create <HF_TOKEN>"
        echo "  $0 verify"
        echo "  $0 patch-raycluster"
        echo "  $0 delete"
        exit 1
        ;;
esac
