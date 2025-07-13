#!/usr/bin/env bash
# Configure containerd to use insecure registry

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🔧 Configuring containerd for insecure registry"
echo "=============================================="
echo ""
echo "📋 Registry: ${REGISTRY_URL}"
echo ""

ssh "${LINUX_SSH}" << 'EOF'
# Create containerd config directory
sudo mkdir -p /etc/containerd

# Create or update containerd config
cat << 'CONTAINERD_CONFIG' | sudo tee /etc/containerd/config.toml
version = 2

[plugins]
  [plugins."io.containerd.grpc.v1.cri"]
    [plugins."io.containerd.grpc.v1.cri".registry]
      [plugins."io.containerd.grpc.v1.cri".registry.mirrors]
        [plugins."io.containerd.grpc.v1.cri".registry.mirrors."<gpu-host>:32000"]
          endpoint = ["http://<gpu-host>:32000"]
      [plugins."io.containerd.grpc.v1.cri".registry.configs]
        [plugins."io.containerd.grpc.v1.cri".registry.configs."<gpu-host>:32000".tls]
          insecure_skip_verify = true
        [plugins."io.containerd.grpc.v1.cri".registry.configs."<gpu-host>:32000".plain_http]
          plain_http = true
CONTAINERD_CONFIG

# For MicroK8s, we need to configure the snap
sudo mkdir -p /var/snap/microk8s/current/args/cni-network
sudo mkdir -p /var/snap/microk8s/current/args/containerd-template.toml.d

# Create MicroK8s-specific config
cat << 'MICROK8S_CONFIG' | sudo tee /var/snap/microk8s/current/args/containerd-template.toml.d/insecure-registry.toml
[plugins."io.containerd.grpc.v1.cri".registry.mirrors."<gpu-host>:32000"]
  endpoint = ["http://<gpu-host>:32000"]
[plugins."io.containerd.grpc.v1.cri".registry.configs."<gpu-host>:32000".tls]
  insecure_skip_verify = true
[plugins."io.containerd.grpc.v1.cri".registry.configs."<gpu-host>:32000".plain_http]
  plain_http = true
MICROK8S_CONFIG

echo "✅ Containerd configuration updated"
echo "🔄 Restarting MicroK8s..."
sudo microk8s stop
sudo microk8s start

echo "⏳ Waiting for MicroK8s to be ready..."
microk8s status --wait-ready

echo "✅ MicroK8s restarted and ready"
EOF

echo ""
echo "✅ Containerd configured for insecure registry!"
echo ""
echo "🚀 Now you can deploy images from: ${REGISTRY_URL}"
