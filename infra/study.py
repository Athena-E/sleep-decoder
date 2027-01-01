"""Register an immutable study worker or submit a bounded Batch stage."""
import argparse
import json
from pathlib import Path
import subprocess
from pilot import aws

FLAGS = {"ATEN_CPU_CAPABILITY":"avx2", "MKL_ENABLE_INSTRUCTIONS":"AVX2",
         "ONEDNN_MAX_CPU_ISA":"AVX2", "OPENBLAS_NUM_THREADS":"1"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("stage", choices=["register", "spectral", "weights", "neural", "train", "report"])
    p.add_argument("--feature", choices=["spectral", "random", "sleepgpt"])
    p.add_argument("--index", type=int)
    p.add_argument("--offset", type=int, choices=(0, 1), default=0)
    p.add_argument("--after", nargs="+")
    args = p.parse_args()
    identity = json.loads(aws("sts", "get-caller-identity"))
    outputs = json.loads(subprocess.check_output([".tools/terraform","-chdir=infra","output","-json"]))
    if identity["Arn"].endswith(":root") or not outputs["repository"]["value"].startswith(identity["Account"]+"."):
        p.error("Use the project operator profile")
    folder = Path("runs/edf78")
    folder.mkdir(exist_ok=True, parents=True)
    definition = folder / f"{args.tag}.json"
    if args.stage == "register":
        job = json.loads(aws("batch", "describe-job-definitions", "--job-definitions",
                             outputs["job_definition"]["value"]))["jobDefinitions"][0]
        # Keep the pilot roles, log configuration and private repository.
        config = {k: job["containerProperties"][k] for k in
                  ("executionRoleArn","jobRoleArn","environment","networkConfiguration",
                   "resourceRequirements","logConfiguration")}
        config["image"] = outputs["repository"]["value"] + ":" + args.tag
        config["logConfiguration"]["options"]["awslogs-stream-prefix"] = "edf78"
        data = aws("batch","register-job-definition","--job-definition-name","sleep-decoder-edf78",
                   "--type","container","--platform-capabilities","FARGATE",
                   "--timeout",'{"attemptDurationSeconds":3600}',"--container-properties",json.dumps(config))
        definition.write_text(data)
        print(data)
        return
    command = [args.stage]
    extra = []
    if args.stage == "train":
        if not args.feature:
            p.error("Choose --feature")
        command += ["--feature", args.feature]
    if args.index is not None:
        command += ["--index", str(args.index)]
    elif args.stage in ("train", "neural"):
        command += ["--offset", str(args.offset)]
        size = 200 if args.stage == "train" else 153
        extra += ["--array-properties", f"size={size-args.offset}"]
    if args.after:
        extra += ["--depends-on", json.dumps([dict(jobId=j) for j in args.after])]
    overrides = dict(command=command, environment=[dict(name=k,value=v) for k,v in FLAGS.items()])
    retry = dict(attempts=2)
    data = json.loads(aws("batch","submit-job","--job-name","sleep-decoder-edf78-"+args.stage+
                          ("-"+args.feature if args.feature else ""),"--job-queue","sleep-decoder-cpu",
                          "--job-definition",json.loads(definition.read_text())["jobDefinitionArn"],
                          "--retry-strategy",json.dumps(retry),"--container-overrides",json.dumps(overrides),*extra))
    with (folder / "jobs.jsonl").open("a") as f:
        print(json.dumps(dict(**data, **vars(args))),file=f)
    print(data["jobId"],flush=True)


if __name__ == "__main__":
    main()
