#!/usr/bin/env bash
set -euo pipefail
tag=${1:?pass immutable study tag}
repo=$(.tools/terraform -chdir=infra output -raw repository)
registry=${repo%%/*}
export DOCKER_CONFIG=$(mktemp -d)
trap 'docker logout "$registry" >/dev/null' EXIT
docker build -f Dockerfile.study -t "$repo:$tag" .
docker run --rm --network none "$repo:$tag" --help
aws ecr get-login-password | docker login --username AWS --password-stdin "$registry"
docker push "$repo:$tag"
python infra/study.py "$tag" register
