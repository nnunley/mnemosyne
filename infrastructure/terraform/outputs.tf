output "cluster_endpoints" {
  description = "Cluster service endpoints"
  value = {
    aim_ui          = "http://${var.linux_host}:30480"
    aim_tracking    = "aim://${var.linux_host}:30580"
    mlflow_ui       = "http://${var.linux_host}:30500"
    grafana         = "http://${var.linux_host}:30300"
    ray_dashboard   = "http://${var.linux_host}:30265"
    seaweedfs_s3    = "http://${var.linux_host}:30933"
  }
}

output "internal_endpoints" {
  description = "Internal Kubernetes service endpoints"
  value = {
    aim_tracking     = "aim://aim-server.monitoring.svc.cluster.local:53800"
    mlflow_tracking  = "http://mlflow-server.monitoring.svc.cluster.local:5000"
    seaweedfs_s3     = "http://seaweedfs-s3.storage.svc.cluster.local:8333"
    redis            = "redis://redis.storage.svc.cluster.local:6379"
  }
}

output "namespaces" {
  description = "Created namespaces"
  value = {
    ray_cluster = kubernetes_namespace.ray_cluster.metadata[0].name
    monitoring  = kubernetes_namespace.monitoring.metadata[0].name
    storage     = kubernetes_namespace.storage.metadata[0].name
    builds      = kubernetes_namespace.builds.metadata[0].name
  }
}
