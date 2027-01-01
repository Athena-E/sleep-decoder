"""Verify a completed cloud rotation against its local pilot baseline."""
import argparse
import json
import hashlib
from pathlib import Path
import subprocess
import time
from uuid import UUID

from pilot import aws


def scores(rows):
    return {(r["subject"], r["model"]): r["macro_f1"] for r in rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job_id", type=UUID)
    args = parser.parse_args()
    job_id = str(args.job_id)
    last = None
    while True:
        job, = json.loads(aws("batch", "describe-jobs", "--jobs", job_id))["jobs"]
        status = job["status"]
        if status != last:
            print(status, job.get("statusReason", ""), flush=True)
            last = status
        if status == "SUCCEEDED":
            break
        if status == "FAILED":
            raise SystemExit(job["container"].get("reason", "See CloudWatch logs"))
        time.sleep(20)
    bucket = subprocess.check_output([".tools/terraform", "-chdir=infra", "output", "-raw", "bucket"], text=True).strip()
    folder = Path("runs", "aws", job_id)
    folder.mkdir(parents=True, exist_ok=True)
    aws("s3", "cp", "--recursive", "--no-progress", "--exclude", "*", "--include", "*.json",
        f"s3://{bucket}/runs/{job_id}/", str(folder))
    manifest = json.loads((folder / "complete.json").read_text())
    name = manifest["encoder"]
    if name not in ["spectral", "random", "sleepgpt"]:
        raise ValueError(name)
    for i in range(6):
        file = f"SC40{i}1.npz"
        digest = hashlib.sha256(Path("data", f"{name}-30", file).read_bytes()).hexdigest()
        if digest != manifest["inputs"][file]:
            raise ValueError(file)
    local = Path("runs", "pilot" if name == "spectral" else name)
    a, b = [scores(json.loads((d / "subjects.json").read_text())) for d in (local, folder)]
    if len(a) != 24 or a.keys() != b.keys():
        raise ValueError("Mismatched fold or head counts")
    print(name, "max absolute macro-F1 difference", max(abs(a[k] - b[k]) for k in a))


if __name__ == "__main__":
    main()
