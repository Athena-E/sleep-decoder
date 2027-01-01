"""Sleep-EDF Sleep Cassette study. A night is never split across participants."""
import argparse
from collections import defaultdict
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from prepare import encode, read_night, spectral

PREFIX = "runs/edf78-v1"
SEEDS = (42, 123, 456, 789, 1024)
HEADS = ("small", "independent", "gru", "linear")
FEATURES = ("spectral", "random", "sleepgpt")
CHECKPOINT = "a30c53422eaea0bdcd6a1064505bc4ab27a4e4c5bbb6f47ba602e2e10021ed83"


def manifest():
    pairs = defaultdict(list)
    for line in Path("cassette.sha256").read_text().splitlines():
        name = Path(line.split()[1]).name
        pairs[name[:6]].append(line)
    if len(pairs) != 153 or len({n[:5] for n in pairs}) != 78:
        raise ValueError("Expected 153 recordings from 78 participants")
    for name, lines in pairs.items():
        if len(lines) != 2 or not all(sum(s.endswith(k) for s in lines) == 1
                                      for k in ("-PSG.edf", "-Hypnogram.edf")):
            raise ValueError(name)
    return dict(sorted(pairs.items()))


def folds():
    people = sorted({n[:5] for n in manifest()})
    rng = np.random.default_rng(20270101)
    groups = [sorted(g.tolist()) for g in np.array_split(rng.permutation(people), 10)]
    return [dict(test=g, validation=groups[(i+1) % 10],
                 train=sorted(set(people) - set(g) - set(groups[(i+1) % 10])))
            for i, g in enumerate(groups)]


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


class Store:
    def __init__(self):
        import boto3
        self.client = boto3.client("s3")
        self.bucket = os.environ["RESEARCH_BUCKET"]

    def upload(self, path, key):
        self.client.upload_file(str(path), self.bucket, f"{PREFIX}/{key}")

    def download(self, key, path, expected):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.client.download_file(self.bucket, f"{PREFIX}/{key}", str(path))
        if digest(path) != expected:
            raise ValueError(f"Checksum mismatch for {key}")

    def write(self, key, obj):
        self.client.put_object(Bucket=self.bucket, Key=f"{PREFIX}/{key}",
                               Body=json.dumps(obj, allow_nan=False).encode())

    def read(self, key):
        return json.loads(self.client.get_object(Bucket=self.bucket, Key=f"{PREFIX}/{key}")["Body"].read())


def stage_weights(store):
    from fetch_sleepgpt import DEST
    subprocess.run([sys.executable, "fetch_sleepgpt.py"], check=True)
    if digest(DEST) != CHECKPOINT:
        raise ValueError("Unexpected SleepGPT weights")
    store.upload(DEST, "checkpoint/sleepgpt.ckpt")


def acquire(name, lines):
    import fetch
    fetch.BASE = "https://physionet-open.s3.amazonaws.com/sleep-edfx/1.0.0/"
    for line in lines:
        for attempt in range(4):
            try:
                fetch.fetch(line)
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    psg, = Path("data/sleep-cassette").glob(name + "*-PSG.edf")
    return read_night(psg)


def extract(store, name, raw, labels, kind, encoder):
    start = time.monotonic()
    x, y = encode(raw, labels, 30, encoder)
    if (y >= 0).sum() == 0 or x.shape[1] != (18 if kind == "spectral" else 1536):
        raise ValueError(name)
    path = Path(name + ".npz")
    np.savez(path, x=x, y=y, stride=30, encoder=kind)
    key = f"features/{kind}/{name}"
    store.upload(path, key + ".npz")
    info = dict(name=name, encoder=kind, sha256=digest(path), epochs=len(y),
                counts=np.bincount(y[y >= 0], minlength=5).tolist(), seconds=time.monotonic()-start)
    store.write(key + ".json", info)
    print(info, flush=True)


def prepare_all(store):
    errors = {}
    for name, lines in manifest().items():
        try:
            raw, labels = acquire(name, lines)
            extract(store, name, raw, labels, "spectral", spectral)
        except Exception as exc:
            errors[name] = repr(exc)
            print(name, repr(exc), flush=True)
            if len(errors) >= 5:
                break
    store.write("audit.json", dict(errors=errors, folds=folds()))
    if errors:
        raise ValueError(errors)


def neural(store, index):
    import torch
    from sleepgpt import Encoder
    from fetch_sleepgpt import DEST
    torch.set_num_threads(2)
    name, lines = list(manifest().items())[index]
    raw, labels = acquire(name, lines)
    for kind in ("random", "sleepgpt"):
        if kind == "sleepgpt":
            store.download("checkpoint/sleepgpt.ckpt", DEST, CHECKPOINT)
        extract(store, name, raw, labels, kind, Encoder(kind, batch=32))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["weights", "spectral", "neural", "train", "report"])
    parser.add_argument("--index", type=int, default=int(os.environ.get("AWS_BATCH_JOB_ARRAY_INDEX", 0)))
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--feature", choices=FEATURES)
    args = parser.parse_args()
    args.index += args.offset
    store = Store()
    if args.stage == "weights":
        stage_weights(store)
    elif args.stage == "spectral":
        prepare_all(store)
    elif args.stage == "neural":
        neural(store, args.index)
    else:
        from study_train import fit, report
        if args.stage == "train":
            fit(store, args.feature, args.index)
        else:
            report(store)


if __name__ == "__main__":
    main()
