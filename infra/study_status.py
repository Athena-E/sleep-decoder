"""Check AWS Batch study jobs and fetch the final paired estimates when ready."""
from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess

from pilot import aws


def main():
    parser = ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Collect completed reports locally")
    args = parser.parse_args()
    directory = Path("runs/edf78")
    ledger = [json.loads(line) for line in (directory/"jobs.jsonl").read_text().splitlines()]
    job_ids = [job["jobId"] for job in ledger]
    jobs = {}
    for i in range(0, len(job_ids), 100):
        batch = json.loads(aws("batch", "describe-jobs", "--jobs", *job_ids[i:i+100]))
        jobs.update({j["jobId"]: j for j in batch["jobs"]})
    for record in ledger:
        job = jobs.get(record["jobId"], {})
        detail = job.get("arrayProperties", {}).get("statusSummary", {})
        counts = " ".join(f"{k}={v}" for k, v in detail.items() if v)
        print(record["jobName"], record["jobId"], job.get("status","EXPIRED"), counts)
        if job.get("status") == "FAILED":
            print(job.get("statusReason"), job.get("container", {}).get("reason"))
    bucket = subprocess.check_output([".tools/terraform", "-chdir=infra", "output",
                                      "-raw", "bucket"], text=True).strip()
    prefix = "runs/edf78-v1/"
    listing = json.loads(aws("s3api", "list-objects-v2", "--bucket", bucket, "--prefix", prefix,
                             "--query", "Contents[].Key"))
    keys = [key[len(prefix):] for key in listing]
    for kind, total in [("features",153), ("fits",200)]:
        for feature in ("spectral","random","sleepgpt"):
            count = sum(k.startswith(f"{kind}/{feature}/") and k.endswith(".json") for k in keys)
            print(kind, feature, count, "/", total)
    if args.download:
        aws("s3","sync", f"s3://{bucket}/{prefix}", str(directory/"results"),
            "--exclude", "*", "--include", "*.json", "--no-progress")
    if "summary.json" in keys:
        data = aws("s3","cp", f"s3://{bucket}/{prefix}summary.json", "-")
        (directory / "summary.json").write_text(data)
        print(json.loads(data)["all"]["small"])


if __name__ == "__main__":
    main()
