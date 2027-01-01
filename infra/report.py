"""Summarize a verified set of AWS pilot outputs, preserving each run ID."""
import argparse
import json
from pathlib import Path
from statistics import mean
from uuid import UUID


def read(folder):
    rows = json.loads((folder / "subjects.json").read_text())
    return {(r["subject"], r["model"]): r["macro_f1"] for r in rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("jobs", type=UUID, nargs="+")
    args = parser.parse_args()
    print("# AWS Batch pilot verification\n")
    print("All jobs used the same verified local input caches and the same CPU image. "
          "Each row compares six held-out subjects. The last column reports the largest "
          "absolute difference for a single subject. Scores are macro-F1.\n")
    for job in args.jobs:
        folder = Path("runs/aws", str(job))
        name = json.loads((folder / "complete.json").read_text())["encoder"]
        local = Path("runs", "pilot" if name == "spectral" else name)
        a, b = read(local), read(folder)
        if len(a) != 24 or a.keys() != b.keys():
            raise ValueError("Incomplete or mismatched experiment")
        print(f"## {name} · {job}\n")
        print("| Model | Local | AWS | Exact matches | Max difference |")
        print("|---|---:|---:|---:|---:|")
        for m in ("small", "independent", "linear", "gru"):
            keys = [k for k in a if k[1] == m]
            delta = [abs(a[k] - b[k]) for k in keys]
            print(f"| {m} | {mean(a[k] for k in keys):.4f} | {mean(b[k] for k in keys):.4f} "
                  f"| {delta.count(0)}/6 | {max(delta):.6f} |")
        print()


if __name__ == "__main__":
    main()
