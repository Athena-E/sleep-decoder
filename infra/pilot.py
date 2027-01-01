"""Upload verified inputs or submit one pilot job using a non-root AWS CLI session."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import tempfile


def aws(*args):
    return subprocess.check_output(["aws", *args, "--region", "us-east-1", "--output", "json"], text=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["upload", "submit"])
    parser.add_argument("encoder", choices=["spectral", "sleepgpt", "random"])
    parser.add_argument("--avx2", action=argparse.BooleanOptionalAction, help="Match the pilot workstation CPU instruction set")
    args = parser.parse_args()
    identity = json.loads(aws("sts", "get-caller-identity"))
    if identity["Arn"].endswith(":root"):
        parser.error("Use a project profile for pilot jobs")
    outputs = json.loads(subprocess.check_output([".tools/terraform", "-chdir=infra", "output", "-json"]))
    bucket = outputs["bucket"]["value"]
    if bucket != f"sleep-decoder-{identity['Account']}-us-east-1":
        parser.error("Account does not match project state")
    folder = Path(f"data/{args.encoder}-30")
    prefix = f"s3://{bucket}/pilot/v1/{folder.name}"
    if args.action == "upload":
        paths = [folder / f"SC40{i}1.npz" for i in range(6)]
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        for path in paths:
            aws("s3", "cp", str(path), f"{prefix}/{path.name}", "--no-progress")
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp, "manifest.json")
            manifest.write_text(json.dumps(hashes))
            aws("s3", "cp", str(manifest), f"{prefix}/manifest.json")
        print(prefix)
    else:
        overrides = {"command": [args.encoder]}
        if args.avx2 is True or (args.avx2 is None and args.encoder != "spectral"):
            overrides["environment"] = [
                {"name": "ATEN_CPU_CAPABILITY", "value": "avx2"},
                {"name": "MKL_ENABLE_INSTRUCTIONS", "value": "AVX2"},
                {"name": "ONEDNN_MAX_CPU_ISA", "value": "AVX2"},
            ]
        print(aws("batch", "submit-job", "--job-name", f"sleep-decoder-{args.encoder}",
                  "--job-queue", "sleep-decoder-cpu",
                  "--job-definition", outputs["job_definition"]["value"],
                  "--container-overrides", json.dumps(overrides)))


if __name__ == "__main__":
    main()
