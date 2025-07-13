# Aim Deployment
resource "kubernetes_deployment" "aim_server" {
  metadata {
    name      = "aim-server"
    namespace = kubernetes_namespace.monitoring.metadata[0].name
    labels = {
      app       = "aim-server"
      component = "monitoring"
    }
  }

  spec {
    replicas = 1

    selector {
      match_labels = {
        app = "aim-server"
      }
    }

    template {
      metadata {
        labels = {
          app       = "aim-server"
          component = "monitoring"
        }
      }

      spec {
        container {
          name  = "aim"
          image = "aimstack/aim:latest"

          port {
            container_port = 43800
            name          = "aim-ui"
          }

          port {
            container_port = 53800
            name          = "aim-tracking"
          }

          env {
            name  = "AIM_UI_BASE_PATH"
            value = "/"
          }

          env {
            name  = "AIM_LOG_LEVEL"
            value = "INFO"
          }

          command = ["aim", "server", "--host", "0.0.0.0", "--port", "43800", "--repo", "/opt/aim"]

          volume_mount {
            name       = "aim-data"
            mount_path = "/opt/aim"
          }

          resources {
            requests = {
              memory = "512Mi"
              cpu    = "500m"
            }
            limits = {
              memory = "2Gi"
              cpu    = "2000m"
            }
          }
        }

        volume {
          name = "aim-data"
          empty_dir {
            size_limit = "10Gi"
          }
        }
      }
    }
  }
}

resource "kubernetes_service" "aim_server" {
  metadata {
    name      = "aim-server"
    namespace = kubernetes_namespace.monitoring.metadata[0].name
  }

  spec {
    type = "NodePort"

    port {
      name        = "aim-ui"
      port        = 43800
      target_port = 43800
      node_port   = 30480
    }

    port {
      name        = "aim-tracking"
      port        = 53800
      target_port = 53800
      node_port   = 30580
    }

    selector = {
      app = "aim-server"
    }
  }
}

# MLflow Deployment
resource "kubernetes_deployment" "mlflow_server" {
  metadata {
    name      = "mlflow-server"
    namespace = kubernetes_namespace.monitoring.metadata[0].name
    labels = {
      app       = "mlflow-server"
      component = "monitoring"
    }
  }

  spec {
    replicas = 1

    selector {
      match_labels = {
        app = "mlflow-server"
      }
    }

    template {
      metadata {
        labels = {
          app       = "mlflow-server"
          component = "monitoring"
        }
      }

      spec {
        container {
          name  = "mlflow"
          image = "python:3.11-slim"

          port {
            container_port = 5000
            name          = "mlflow"
          }

          env {
            name  = "MLFLOW_S3_ENDPOINT_URL"
            value = "http://seaweedfs-s3.storage.svc.cluster.local:8333"
          }

          env {
            name  = "AWS_ACCESS_KEY_ID"
            value = "any"
          }

          env {
            name  = "AWS_SECRET_ACCESS_KEY"
            value = "any"
          }

          env {
            name  = "MLFLOW_BACKEND_STORE_URI"
            value = "sqlite:///mlflow/mlflow.db"
          }

          env {
            name  = "MLFLOW_DEFAULT_ARTIFACT_ROOT"
            value = "s3://mlflow-artifacts/"
          }

          command = ["/bin/bash", "-c"]
          args = [<<-EOT
            pip install mlflow[extras] boto3
            mkdir -p /mlflow
            # Create S3 bucket if needed
            python -c "
            import boto3
            from botocore.client import Config
            s3 = boto3.client('s3',
                endpoint_url='http://seaweedfs-s3.storage.svc.cluster.local:8333',
                aws_access_key_id='any',
                aws_secret_access_key='any',
                config=Config(signature_version='s3v4')
            )
            try:
                s3.create_bucket(Bucket='mlflow-artifacts')
                print('Created mlflow-artifacts bucket')
            except:
                print('Bucket already exists')
            "
            # Start MLflow server
            mlflow server \
              --backend-store-uri $MLFLOW_BACKEND_STORE_URI \
              --default-artifact-root $MLFLOW_DEFAULT_ARTIFACT_ROOT \
              --host 0.0.0.0 \
              --port 5000
          EOT
          ]

          volume_mount {
            name       = "mlflow-data"
            mount_path = "/mlflow"
          }

          resources {
            requests = {
              memory = "512Mi"
              cpu    = "500m"
            }
            limits = {
              memory = "2Gi"
              cpu    = "1000m"
            }
          }
        }

        volume {
          name = "mlflow-data"
          empty_dir {}
        }
      }
    }
  }
}

resource "kubernetes_service" "mlflow_server" {
  metadata {
    name      = "mlflow-server"
    namespace = kubernetes_namespace.monitoring.metadata[0].name
  }

  spec {
    type = "NodePort"

    port {
      name        = "mlflow"
      port        = 5000
      target_port = 5000
      node_port   = 30500
    }

    selector = {
      app = "mlflow-server"
    }
  }
}
