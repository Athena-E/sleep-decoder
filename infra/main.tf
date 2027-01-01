terraform {
  required_version = ">= 1.8"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

variable "account_id" {
  type = string
}

provider "aws" {
  region              = "us-east-1"
  allowed_account_ids = [var.account_id]
  default_tags {
    tags = { Project = "sleep-decoder" }
  }
}

locals {
  project     = "sleep-decoder"
  bucket      = "${local.project}-${var.account_id}-us-east-1"
  role_prefix = "arn:aws:iam::${var.account_id}:role/${local.project}"
}

resource "aws_s3_bucket" "research" {
  bucket        = local.bucket
  force_destroy = false
}

resource "aws_s3_bucket_public_access_block" "research" {
  bucket                  = aws_s3_bucket.research.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_ecr_repository" "worker" {
  name                 = local.project
  image_tag_mutability = "IMMUTABLE"
  force_delete         = false
}

resource "aws_cloudwatch_log_group" "jobs" {
  name              = "/aws/batch/sleep-decoder"
  retention_in_days = 14
}

data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "public" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
  filter {
    name   = "default-for-az"
    values = ["true"]
  }
  filter {
    name   = "map-public-ip-on-launch"
    values = ["true"]
  }
}

resource "aws_security_group" "worker" {
  name        = local.project
  description = "Outbound TLS only for Sleep Decoder jobs"
  vpc_id      = data.aws_vpc.default.id
  egress {
    protocol    = "tcp"
    from_port   = 443
    to_port     = 443
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_batch_compute_environment" "cpu" {
  name = "sleep-decoder-cpu"
  type = "MANAGED"
  compute_resources {
    type               = "FARGATE_SPOT"
    max_vcpus          = 4
    subnets            = data.aws_subnets.public.ids
    security_group_ids = [aws_security_group.worker.id]
  }
}

resource "aws_batch_job_queue" "cpu" {
  name     = "sleep-decoder-cpu"
  state    = "ENABLED"
  priority = 1
  compute_environment_order {
    order               = 1
    compute_environment = aws_batch_compute_environment.cpu.arn
  }
}

variable "image_tag" {
  type    = string
  default = "pilot-v1"
}

resource "aws_batch_job_definition" "pilot" {
  name                  = "sleep-decoder-pilot"
  type                  = "container"
  platform_capabilities = ["FARGATE"]
  timeout {
    attempt_duration_seconds = 3600
  }
  container_properties = jsonencode({
    image                = "${aws_ecr_repository.worker.repository_url}:${var.image_tag}"
    executionRoleArn     = "${local.role_prefix}-execution"
    jobRoleArn           = "${local.role_prefix}-job"
    command              = ["spectral"]
    environment          = [{ name = "RESEARCH_BUCKET", value = aws_s3_bucket.research.id }]
    networkConfiguration = { assignPublicIp = "ENABLED" }
    resourceRequirements = [
      { type = "VCPU", value = "2" },
      { type = "MEMORY", value = "8192" }
    ]
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.jobs.name
        awslogs-region        = "us-east-1"
        awslogs-stream-prefix = "pilot"
      }
    }
  })
}

output "bucket" {
  value = aws_s3_bucket.research.id
}
output "repository" {
  value = aws_ecr_repository.worker.repository_url
}
output "job_definition" {
  value = aws_batch_job_definition.pilot.arn
}
