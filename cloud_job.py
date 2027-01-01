"""Replay the six subject folds from prepared pilot embeddings on AWS Batch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("encoder", choices=["spectral", "random", "sleepgpt"])
    parser.add_argument("--local", action="store_true", help="Use mounted inputs and outputs")
    args = parser.parse_args()
    cache = Path(f"data/{args.encoder}-30")
    out = Path("runs", args.encoder)
    if not args.local:
        import boto3
        s3 = boto3.client("s3")
        bucket = os.environ["RESEARCH_BUCKET"]
        run = os.environ["AWS_BATCH_JOB_ID"]
        cache.mkdir(parents=True, exist_ok=True)
        prefix = f"pilot/v1/{cache.name}"
        manifest = json.loads(s3.get_object(Bucket=bucket, Key=f"{prefix}/manifest.json")["Body"].read())
        for i in range(6):
            name = f"SC40{i}1.npz"
            path = cache / name
            s3.download_file(bucket, f"{prefix}/{name}", str(path))
            if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[name]:
                raise ValueError(f"Invalid cached input {name}")
    subprocess.run([sys.executable, "experiment.py", "--rotate", "--cache", str(cache),
                    "--out", str(out)], check=True)
    if not args.local:
        for path in sorted(out.rglob("*")):
            if path.is_file():
                s3.upload_file(str(path), bucket, f"runs/{run}/{path.relative_to(out)}")
        s3.put_object(Bucket=bucket, Key=f"runs/{run}/complete.json",
                      Body=json.dumps(dict(encoder=args.encoder, inputs=manifest)).encode())


if __name__ == "__main__":
    main()
