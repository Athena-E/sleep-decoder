"""Produce a subject-balanced Markdown summary from the six pilot folds."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiment import SPLIT
from prepare import STAGES


def summarize(folder):
    reports = {}
    for subject in sum(SPLIT.values(), []):
        report = json.loads((folder / subject / "metrics.json").read_text())
        if report["split"]["test"] != [subject]:
            raise ValueError(f"Incorrect test subject for {subject}")
        reports[subject] = report["results"]
    models = list(next(iter(reports.values())))
    print("# Sleep-EDF pilot\n")
    print("Each of six participants contributes one test night and has equal weight. "
          "Each fold uses four other people for training and one for validation. "
          "All models share the same 30-second representation within a run.\n")
    print("| Model | Macro-F1 | Accuracy | NLL | Scaled NLL | Brier | Scaled Brier | ECE | Scaled ECE |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for model in models:
        row = [model]
        for metric in ("macro_f1", "accuracy", "nll", "brier", "ece"):
            for kind in (["test"] if metric in ("macro_f1", "accuracy") else ["test", "calibrated"]):
                values = [r[model][kind][metric] for r in reports.values()]
                row.append(f"{np.mean(values):.3f}")
        print("| " + " | ".join(row) + " |")
    print("\n## Macro-F1 by held-out subject\n")
    print("| Subject | Scored epochs | Wake fraction | " + " | ".join(models) + " |")
    print("|---|" + "---:|"*(2+len(models)))
    for subject, r in reports.items():
        test = r[models[0]]["test"]
        n = test["n"]
        wake = sum(test["confusion"][0]) / n
        scores = [f"{r[m]['test']['macro_f1']:.3f}" for m in models]
        print(f"| {subject} | {n} | {wake:.1%} | " + " | ".join(scores) + " |")
    print("\n## Mean F1 by stage\n")
    print("| Model | " + " | ".join(STAGES) + " |")
    print("|---|" + "---:|"*len(STAGES))
    for m in models:
        values = [np.mean([r[m]["test"]["per_stage_f1"][s] for r in reports.values()])
                  for s in STAGES]
        print("| " + m + " | " + " | ".join(f"{v:.3f}" for v in values) + " |")
    print("\nThe independent control uses the small transformer's architecture with each "
          "token processed alone. Scaled metrics use a validation-fitted temperature. "
          "This pilot uses one seed and overlapping training sets. It does not establish "
          "population performance, pretraining benefits or second-level timing accuracy.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    summarize(parser.parse_args().folder)
