# TEMPLATE, NOT APPLIED. Minimal GCP footprint for the replay demo:
# Artifact Registry repo + Cloud Run service (scale to zero, 1 instance max) + budget alert.
# A GCP budget only alerts; the hard spend caps live in the app (see src/arena/web/limits.py).
#
#   terraform init && terraform plan -var project_id=<id> -var billing_account=<id>
# Do not `apply` without the owner's written approval of the monthly cap.

terraform {
  required_version = ">= 1.6"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
  }
}

variable "project_id" { type = string }
variable "region" {
  type    = string
  default = "us-central1"
}
variable "billing_account" { type = string }
variable "image_tag" {
  type    = string
  default = "0.1.0"
}
variable "monthly_budget_usd" {
  type    = number
  default = 5
}

provider "google" {
  project = var.project_id
  region  = var.region
}

resource "google_artifact_registry_repository" "arena" {
  repository_id = "agent-arena"
  format        = "DOCKER"
  location      = var.region
}

resource "google_service_account" "demo" {
  account_id   = "agent-arena-demo"
  display_name = "Agent Arena demo (replay, no roles)"
}

resource "google_cloud_run_v2_service" "arena" {
  name     = "agent-arena"
  location = var.region

  template {
    service_account = google_service_account.demo.email
    scaling {
      min_instance_count = 0
      max_instance_count = 1
    }
    containers {
      image = "${var.region}-docker.pkg.dev/${var.project_id}/agent-arena/agent-arena:${var.image_tag}"
      ports {
        container_port = 8080
      }
      env {
        name  = "ARENA_MODE"
        value = "replay"
      }
      env {
        name  = "ARENA_KILL"
        value = "1"
      }
      resources {
        limits = {
          cpu    = "1"
          memory = "512Mi"
        }
      }
    }
  }
}

resource "google_cloud_run_v2_service_iam_member" "public" {
  name     = google_cloud_run_v2_service.arena.name
  location = var.region
  role     = "roles/run.invoker"
  member   = "allUsers"
}

resource "google_billing_budget" "arena" {
  billing_account = var.billing_account
  display_name    = "agent-arena demo"
  amount {
    specified_amount {
      currency_code = "USD"
      units         = tostring(var.monthly_budget_usd)
    }
  }
  threshold_rules {
    threshold_percent = 0.5
  }
  threshold_rules {
    threshold_percent = 0.9
  }
}

output "url" {
  value = google_cloud_run_v2_service.arena.uri
}
