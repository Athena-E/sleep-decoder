# CPU pilot on AWS Batch

The stack targets us-east-1 in the selected standalone AWS account. It uses the default VPC with public IPv4 subnets, no inbound security group rules and outbound HTTPS. The account's default VPC must have working internet routes. Jobs use Fargate Spot with two vCPUs, 8 GiB and a one-hour timeout. The environment allows four vCPUs. The account budget sends alerts only. Storage, logs, networking and jobs can incur charges.

## Access and deployment

The bootstrap policies in policies.py render to .tools/policies when run from the project root with an account ID and default VPC ID. The operator has no authority to edit IAM policies. The task execution role pulls the image and writes logs. The job role reads cached pilot inputs and writes results. Both trust ECS tasks only within this account and region. Sign into the sleep-decoder profile as the operator with MFA and verify the ARN before deploying. Use a private local Terraform state directory and retain the state. The budget and IAM bootstrap are managed separately.

```bash
export AWS_PROFILE=sleep-decoder AWS_REGION=us-east-1
aws sts get-caller-identity
export TF_VAR_account_id=$(aws sts get-caller-identity --query Account --output text)
.tools/terraform -chdir=infra init
.tools/terraform -chdir=infra plan -out=pilot.tfplan
.tools/terraform -chdir=infra apply pilot.tfplan
```

## Publish an immutable worker image

Run these commands from the project root. A new image requires a new tag and corresponding Terraform image_tag. The Docker context excludes research data, model weights, local profiles and Terraform state.

```bash
repo=$(.tools/terraform -chdir=infra output -raw repository)
docker build -t "$repo:pilot-v1" .
aws ecr get-login-password | docker login --username AWS --password-stdin "${repo%%/*}"
docker push "$repo:pilot-v1"
docker logout "${repo%%/*}"
```

## Reproduce a fold rotation

```bash
python infra/pilot.py upload spectral
python infra/pilot.py submit spectral
```

The uploader uses the six local NPZ files, never raw PSG or checkpoints. Replace spectral with random or sleepgpt for the other cached representations. Submitting starts a billable job. Follow the job ID in AWS Batch and the /aws/batch/sleep-decoder log group. Outputs are under runs/JOB_ID/ in the research bucket. The last file uploaded is complete.json with input hashes. A failed job may have partial outputs. Retain pilot/v1 inputs unchanged during runs. A GPU environment, tracking server and raw data uploads are outside this CPU pilot stack.

After submission, run `python infra/check_run.py JOB_ID` from the project root. It waits for completion, checks input hashes, downloads the JSON reports into runs/aws and compares all 24 macro-F1 values with the local pilot. Use `python infra/report.py JOB_ID ...` to compare by downstream model. The optional submission flag `--avx2` sets ATEN_CPU_CAPABILITY, MKL_ENABLE_INSTRUCTIONS and ONEDNN_MAX_CPU_ISA on the worker. This controls CPU kernel selection for reproducibility checks.

The submission helper defaults to AVX2 for random and SleepGPT features and native CPU settings for spectral features, matching the verified runs. Use `--no-avx2` to test native CPU behavior. The direct AWS console job definition does not apply these overrides. See [pilot verification](../AWS_PILOT.md).
