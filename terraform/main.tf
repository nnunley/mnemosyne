terraform {
  required_providers {
    kubernetes = {
      source  = "hashicorp/kubernetes"
      version = "~> 2.24"
    }
    helm = {
      source  = "hashicorp/helm"
      version = "~> 2.12"
    }
  }
  required_version = ">= 1.0"
}

# Configure providers
provider "kubernetes" {
  config_path = "~/.kube/microk8s-config"
}

provider "helm" {
  kubernetes {
    config_path = "~/.kube/microk8s-config"
  }
}

# Variables
variable "environment" {
  description = "Environment (dev/staging/prod)"
  type        = string
  default     = "dev"
}

variable "ray_replicas" {
  description = "Number of Ray worker replicas"
  type        = number
  default     = 1
}

variable "gpu_enabled" {
  description = "Enable GPU support"
  type        = bool
  default     = true
}

# Create namespace
resource "kubernetes_namespace" "ray_cluster" {
  metadata {
    name = "ray-cluster-${var.environment}"
    labels = {
      environment = var.environment
      app         = "ray-cluster"
    }
  }
}

# Deploy Ray cluster using Helm
resource "helm_release" "ray_cluster" {
  name       = "ray-cluster"
  namespace  = kubernetes_namespace.ray_cluster.metadata[0].name
  chart      = "./helm/ray-cluster"

  values = [
    yamlencode({
      environment = var.environment
      ray = {
        worker = {
          replicas = var.ray_replicas
          gpu = {
            enabled = var.gpu_enabled
          }
        }
      }
    })
  ]

  depends_on = [kubernetes_namespace.ray_cluster]
}

# Outputs
output "ray_dashboard_url" {
  value = "http://<gpu-host>:30265"
}

output "ray_client_address" {
  value = "ray://<gpu-host>:30001"
}

output "namespace" {
  value = kubernetes_namespace.ray_cluster.metadata[0].name
}
