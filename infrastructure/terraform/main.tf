terraform {
  required_version = ">= 1.0"

  required_providers {
    kubernetes = {
      source  = "hashicorp/kubernetes"
      version = "~> 2.23"
    }
    helm = {
      source  = "hashicorp/helm"
      version = "~> 2.11"
    }
  }

  backend "kubernetes" {
    secret_suffix    = "state"
    load_config_file = true
    namespace        = "terraform"
  }
}

provider "kubernetes" {
  config_path = "~/.kube/microk8s-config"
}

provider "helm" {
  kubernetes {
    config_path = "~/.kube/microk8s-config"
  }
}
