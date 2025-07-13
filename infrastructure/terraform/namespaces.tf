resource "kubernetes_namespace" "ray_cluster" {
  metadata {
    name = "ray-cluster"
    labels = {
      name        = "ray-cluster"
      environment = var.environment
      managed_by  = "terraform"
    }
  }
}

resource "kubernetes_namespace" "monitoring" {
  metadata {
    name = "monitoring"
    labels = {
      name        = "monitoring"
      environment = var.environment
      managed_by  = "terraform"
    }
  }
}

resource "kubernetes_namespace" "storage" {
  metadata {
    name = "storage"
    labels = {
      name        = "storage"
      environment = var.environment
      managed_by  = "terraform"
    }
  }
}

resource "kubernetes_namespace" "builds" {
  metadata {
    name = "builds"
    labels = {
      name        = "builds"
      environment = var.environment
      managed_by  = "terraform"
    }
  }
}
