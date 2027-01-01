mock_provider "aws" {
  mock_data "aws_vpc" {
    defaults = { id = "vpc-0123456789abcdef0" }
  }
  mock_data "aws_subnets" {
    defaults = { ids = ["subnet-0123456789abcdef0"] }
  }
}

variables {
  account_id = "123456789012"
}

run "pilot_limits" {
  command = plan
  assert {
    condition     = aws_batch_compute_environment.cpu.compute_resources[0].max_vcpus == 4 && aws_batch_compute_environment.cpu.compute_resources[0].type == "FARGATE_SPOT"
    error_message = "Pilot requires Spot and a four-vCPU ceiling."
  }
  assert {
    condition     = aws_batch_job_definition.pilot.timeout[0].attempt_duration_seconds == 3600
    error_message = "Each attempt must time out after one hour."
  }
  assert {
    condition     = aws_s3_bucket_public_access_block.research.block_public_acls && aws_s3_bucket_public_access_block.research.block_public_policy && aws_s3_bucket_public_access_block.research.ignore_public_acls && aws_s3_bucket_public_access_block.research.restrict_public_buckets
    error_message = "Research bucket must block public access."
  }
}
