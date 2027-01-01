"""Paired comparison of results from the six fixed Sleep Cassette folds."""
import json
from pathlib import Path

import numpy as np

from experiment import SPLIT
from prepare import STAGES

FOLDERS = {"spectral": "pilot", "random": "random", "sleepgpt": "sleepgpt"}
MODELS = ("linear", "gru", "independent", "small")


def paired():
    rows = {}
    for subject in sum(SPLIT.values(), []):
        rows[subject] = {}
        for name, folder in FOLDERS.items():
            with np.load(f"data/{name}-30/{subject}1.npz") as data:
                labels = data["y"]
            report = json.loads(Path("runs", folder, subject, "metrics.json").read_text())
            settings = report["settings"]
            protocol = (report["split"], report["nights"], report["stages"], report["stride"],
                        *(settings[k] for k in ("seed", "epochs", "batch", "seconds")))
            if name == "spectral":
                expected, targets = protocol, labels
            if (report.get("encoder", "spectral") != name or protocol != expected
                    or report["split"]["test"] != [subject] or not np.array_equal(targets, labels)):
                raise ValueError(f"Unmatched fold for {subject} / {name}")
            for model in MODELS:
                result = report["results"][model]
                counts = np.array(result["test"]["confusion"]).sum(1)
                np.testing.assert_array_equal(counts, np.bincount(labels[labels >= 0], minlength=5))
                if name == "sleepgpt" and result["parameters"] != rows[subject]["random"][model]["parameters"]:
                    raise ValueError("Random control has a different head size")
            rows[subject][name] = report["results"]
    return rows


def table(headers, rows):
    print("| " + " | ".join(headers) + " |")
    print("|---|" + "---:|"*(len(headers)-1))
    for row in rows:
        print("| " + " | ".join(row) + " |")
    print()


def summarize(rows):
    def values(name, model="small", metric="macro_f1", kind="test"):
        return np.array([r[name][model][kind][metric] for r in rows.values()])

    print("# Frozen SleepGPT on Sleep-EDF\n")
    print("Each row in the first table averages six held-out subjects equally. "
          "The same 30-second windows and splits are used throughout. "
          "The random control freezes a newly initialized copy of the encoder.\n")
    print("## Mean macro-F1 by temporal model\n")
    table(["Head", "Spectral", "Random", "SleepGPT", "Δ vs random", "Δ vs spectral"],
          ([model, *(f"{values(k, model).mean():.4f}" for k in FOLDERS),
            *(f"{(values('sleepgpt', model)-values(k, model)).mean():+.4f}"
              for k in ("random", "spectral"))] for model in MODELS))
    print("## Causal transformer by participant\n")
    features, random, pretrained = (values(k) for k in FOLDERS)
    table(["Subject", "Spectral", "Random", "SleepGPT", "Δ vs random", "Δ vs spectral"],
          ([s, f"{a:.4f}", f"{b:.4f}", f"{c:.4f}", f"{c-b:+.4f}", f"{c-a:+.4f}"]
           for s, a, b, c in zip(rows, features, random, pretrained)))
    delta = pretrained - features
    largest = int(np.argmax(delta))
    print(f"SleepGPT beat random weights on {sum(pretrained > random)} of six subjects "
          f"and spectral features on {sum(delta > 0)} of six. The largest gain over spectral "
          f"features occurred on {list(rows)[largest]}. Excluding that subject as a post-hoc "
          f"sensitivity check changes the mean difference to {np.delete(delta, largest).mean():+.4f}. "
          "The primary estimate includes all six.\n")
    print("## Causal transformer by stage\n")
    table(["Representation", *STAGES],
          ([k, *(f"{np.mean([r[k]['small']['test']['per_stage_f1'][s] for r in rows.values()]):.4f}"
                 for s in STAGES)] for k in FOLDERS))
    print("## Causal transformer probability scores\n")
    table(["Representation", "Accuracy", "NLL", "Scaled NLL", "Brier", "Scaled Brier", "ECE", "Scaled ECE"],
          ([k, f"{values(k, metric='accuracy').mean():.4f}",
            *(f"{values(k, metric=m, kind=t).mean():.4f}" for m in ("nll", "brier", "ece")
              for t in ("test", "calibrated"))] for k in FOLDERS))
    print("Lower NLL, Brier and ECE are better. Scaled scores use a temperature fitted on each "
          "fold's single validation subject. The independent head processes each window alone. "
          "The small head is the causal transformer.\n")
    print("The paired random comparison measures the benefit of these frozen weights under this "
          "pooling and training protocol. Changing from spectral to neural features also changes input "
          "width and head size. One encoder initialization, one training seed and six participants "
          "with overlapping training folds make this exploratory. Pretraining overlap has not been "
          "ruled out at recording level. No sub-epoch timing or forecasting is tested.")


if __name__ == "__main__":
    summarize(paired())
