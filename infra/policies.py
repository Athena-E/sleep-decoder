"""Render project policies. This module makes no AWS calls."""
import json
import re
import sys
from pathlib import Path


def allow(actions, resources="*", **kwargs):
    return dict(Effect="Allow", Action=actions.split(), Resource=resources, **kwargs)


def documents(account, vpc):
    if not re.fullmatch(r"vpc-[a-f0-9]+", vpc):
        raise ValueError("Expected a VPC ID")
    if not re.fullmatch(r"[0-9]{12}", account):
        raise ValueError("Expected a 12-digit account ID")
    region = "us-east-1"
    project = "sleep-decoder"
    bucket = f"arn:aws:s3:::{project}-{account}-{region}"
    iam = f"arn:aws:iam::{account}"
    batch = f"arn:aws:batch:{region}:{account}"
    ec2 = f"arn:aws:ec2:{region}:{account}"
    repo = f"arn:aws:ecr:{region}:{account}:repository/{project}"
    logs = f"arn:aws:logs:{region}:{account}:log-group:/aws/batch/{project}"
    trust = allow("sts:AssumeRole", Principal={"Service": "ecs-tasks.amazonaws.com"},
                  Condition={"StringEquals": {"aws:SourceAccount": account},
                             "ArnLike": {"aws:SourceArn": f"arn:aws:ecs:{region}:{account}:*"}})
    del trust["Resource"]
    pull = "ecr:BatchCheckLayerAvailability ecr:GetDownloadUrlForLayer ecr:BatchGetImage"
    return {
        "trust": [trust],
        "execution": [allow("ecr:GetAuthorizationToken"), allow(pull, repo),
                      allow("logs:CreateLogStream logs:PutLogEvents", logs + ":*")],
        "job": [allow("s3:GetObject", [bucket + "/pilot/v1/*", bucket + "/runs/edf78-v1/*"]),
                allow("s3:PutObject s3:AbortMultipartUpload", bucket + "/runs/*")],
        "operator": [
            allow("s3:CreateBucket s3:GetBucket* s3:ListBucket s3:GetEncryptionConfiguration "
                  "s3:GetLifecycleConfiguration s3:GetAccelerateConfiguration s3:GetReplicationConfiguration "
                  "s3:GetIntelligentTieringConfiguration s3:PutBucketTagging s3:PutBucketPublicAccessBlock",
                  bucket),
            allow("s3:PutObject s3:AbortMultipartUpload", bucket + "/pilot/v1/*"),
            allow("s3:GetObject", [bucket + "/pilot/v1/*", bucket + "/runs/*"]),
            allow("ecr:GetAuthorizationToken ec2:DescribeVpcs ec2:DescribeVpcAttribute ec2:DescribeSubnets "
                  "ec2:DescribeSecurityGroups ec2:DescribeSecurityGroupRules ec2:DescribeNetworkInterfaces "
                  "batch:DescribeComputeEnvironments batch:DescribeJobQueues batch:DescribeJobDefinitions "
                  "batch:DescribeJobs logs:DescribeLogGroups servicequotas:GetServiceQuota"),
            allow(pull + " ecr:CreateRepository ecr:DescribeRepositories ecr:DescribeImages "
                  "ecr:ListTagsForResource ecr:TagResource ecr:InitiateLayerUpload ecr:UploadLayerPart "
                  "ecr:CompleteLayerUpload ecr:PutImage", repo),
            allow("logs:CreateLogGroup logs:PutRetentionPolicy logs:ListTagsForResource logs:TagResource "
                  "logs:TagLogGroup logs:GetLogEvents logs:DescribeLogStreams", [logs, logs + ":*"]),
            allow("ec2:CreateSecurityGroup", ec2 + ":vpc/" + vpc),
            allow("ec2:CreateSecurityGroup", ec2 + ":security-group/*",
                  Condition={"StringEquals": {"aws:RequestTag/Project": project}}),
            allow("ec2:CreateTags", ec2 + ":security-group/*",
                  Condition={"StringEquals": {"ec2:CreateAction": "CreateSecurityGroup"}}),
            allow("ec2:AuthorizeSecurityGroupEgress ec2:RevokeSecurityGroupEgress", ec2 + ":security-group/*",
                  Condition={"StringEquals": {"aws:ResourceTag/Project": project}}),
            allow("batch:ListJobs", Condition={"StringEquals": {"aws:RequestedRegion": region}}),
            allow("batch:CreateComputeEnvironment batch:CreateJobQueue batch:RegisterJobDefinition "
                  "batch:TagResource batch:ListTagsForResource batch:SubmitJob",
                  [batch + ":" + kind + "/sleep-decoder-*" for kind in
                   ("compute-environment", "job-queue", "job-definition")] + [batch + ":job/*"]),
            allow("iam:PassRole", [iam + ":role/sleep-decoder-" + role for role in ("execution", "job")],
                  Condition={"StringEquals": {"iam:PassedToService": "ecs-tasks.amazonaws.com"}}),
            allow("iam:CreateServiceLinkedRole", iam + ":role/aws-service-role/batch.amazonaws.com/AWSServiceRoleForBatch",
                  Condition={"StringEquals": {"iam:AWSServiceName": "batch.amazonaws.com"}})
        ]
    }


if __name__ == "__main__":
    out = Path(".tools/policies")
    out.mkdir(parents=True, exist_ok=True)
    for name, rules in documents(sys.argv[1], sys.argv[2]).items():
        (out / f"{name}.json").write_text(json.dumps(dict(Version="2012-10-17", Statement=rules), indent=2))
