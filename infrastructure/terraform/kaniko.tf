# Kaniko Builder Service Account
resource "kubernetes_service_account" "kaniko_builder" {
  metadata {
    name      = "kaniko-builder"
    namespace = kubernetes_namespace.builds.metadata[0].name
    labels = {
      app       = "kaniko"
      component = "builder"
    }
  }
}

# Kaniko Builder Role
resource "kubernetes_role" "kaniko_builder" {
  metadata {
    name      = "kaniko-builder"
    namespace = kubernetes_namespace.builds.metadata[0].name
  }

  rule {
    api_groups = [""]
    resources  = ["configmaps"]
    verbs      = ["get", "list", "watch"]
  }

  rule {
    api_groups = [""]
    resources  = ["secrets"]
    verbs      = ["get", "list"]
  }
}

# Kaniko Builder RoleBinding
resource "kubernetes_role_binding" "kaniko_builder" {
  metadata {
    name      = "kaniko-builder"
    namespace = kubernetes_namespace.builds.metadata[0].name
  }

  role_ref {
    api_group = "rbac.authorization.k8s.io"
    kind      = "Role"
    name      = kubernetes_role.kaniko_builder.metadata[0].name
  }

  subject {
    kind      = "ServiceAccount"
    name      = kubernetes_service_account.kaniko_builder.metadata[0].name
    namespace = kubernetes_namespace.builds.metadata[0].name
  }
}

# Kaniko Build ConfigMap
resource "kubernetes_config_map" "kaniko_build_config" {
  metadata {
    name      = "kaniko-build-config"
    namespace = kubernetes_namespace.builds.metadata[0].name
  }

  data = {
    REGISTRY   = var.registry_url
    CACHE_REPO = "${var.registry_url}/kaniko-cache"
    GIT_REPO   = var.git_repo
    GIT_BRANCH = var.git_branch
  }
}

# Kaniko CronJob for scheduled builds
resource "kubernetes_cron_job" "scheduled_build" {
  metadata {
    name      = "scheduled-image-build"
    namespace = kubernetes_namespace.builds.metadata[0].name
  }

  spec {
    schedule                      = "0 2 * * *" # Daily at 2 AM
    successful_jobs_history_limit = 3
    failed_jobs_history_limit     = 3

    job_template {
      metadata {
        labels = {
          app  = "kaniko-builder"
          type = "scheduled"
        }
      }

      spec {
        backoff_limit = 2

        template {
          metadata {
            labels = {
              app  = "kaniko-builder"
              type = "scheduled"
            }
          }

          spec {
            service_account_name = kubernetes_service_account.kaniko_builder.metadata[0].name
            restart_policy       = "Never"

            container {
              name  = "kaniko"
              image = "gcr.io/kaniko-project/executor:latest"

              args = [
                "--context=git://${var.git_repo}#refs/heads/${var.git_branch}",
                "--dockerfile=docker/Dockerfile.ray-worker",
                "--destination=${var.registry_url}/sedd-ray-worker:latest",
                "--destination=${var.registry_url}/sedd-ray-worker:$(date +%Y%m%d)",
                "--cache=true",
                "--cache-repo=${var.registry_url}/kaniko-cache",
                "--insecure",
                "--skip-tls-verify",
                "--push-retry=3"
              ]

              env_from {
                config_map_ref {
                  name = kubernetes_config_map.kaniko_build_config.metadata[0].name
                }
              }

              resources {
                requests = {
                  memory = "1Gi"
                  cpu    = "1000m"
                }
                limits = {
                  memory = "4Gi"
                  cpu    = "2000m"
                }
              }
            }
          }
        }
      }
    }
  }
}
