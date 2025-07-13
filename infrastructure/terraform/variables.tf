variable "environment" {
  description = "Environment name"
  type        = string
  default     = "production"
}

variable "registry_url" {
  description = "Container registry URL"
  type        = string
  default     = "localhost:32000"
}

variable "git_repo" {
  description = "Git repository for source code"
  type        = string
  default     = "github.com/user/diffusion-model"
}

variable "git_branch" {
  description = "Git branch to build from"
  type        = string
  default     = "main"
}

variable "linux_host" {
  description = "Linux workstation host IP"
  type        = string
  default     = "<gpu-host>"
}

variable "ray_image" {
  description = "Ray worker Docker image"
  type        = string
  default     = "localhost:32000/sedd-ray-worker:latest"
}

variable "monitoring_retention_days" {
  description = "Days to retain monitoring data"
  type        = number
  default     = 30
}
