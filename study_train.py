"""Train one model per array child, then bootstrap paired out-of-fold results."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from experiment import load, metrics, predict, train
from models import build
from study import FEATURES, HEADS, SEEDS, folds, manifest


class Blocks:
    """Gather only the current minibatch. Materializing all duplicated windows exceeds 8 GiB."""
    def __init__(self, tensors, ranges, width, padding):
        self.tensors, self.ranges = tensors, ranges
        self.width, self.padding = width, padding

    def __len__(self):
        return len(self.ranges)

    def __getitem__(self, indices):
        sample = self.tensors[0]
        result = sample.new_full((len(indices), self.width, *sample.shape[1:]), self.padding)
        for row, i in enumerate(indices.tolist()):
            n, start, first, end = self.ranges[i]
            result[row, :end-start] = self.tensors[n][start:end]
            if result.ndim == 2:
                result[row, :first-start] = -1
        return result


def lazy_chunks(nights, mean, std, context):
    step = max(1, context // 2)
    ranges = []
    features, labels = [], []
    for n, (x, y) in enumerate(nights):
        features.append((x-mean)/std)
        labels.append(y)
        for i in range(0, len(y), step):
            start, end = max(0, i+step-context), min(i+step, len(y))
            if (y[i:end] >= 0).any():
                ranges.append((n, start, i, end))
    return Blocks(features, ranges, context, 0.), Blocks(labels, ranges, context, -1)


def spec(index):
    if not 0 <= index < len(HEADS)*len(SEEDS)*10:
        raise ValueError(index)
    group, fold = divmod(index, 10)
    head, seed = divmod(group, len(SEEDS))
    return HEADS[head], SEEDS[seed], fold


def fit(store, feature, index):
    torch.set_num_threads(2)
    start = time.monotonic()
    model, seed, fold = spec(index)
    split = folds()[fold]
    folder = Path("data", f"{feature}-30")
    out = Path("output")
    out.mkdir(exist_ok=True)

    def get(name):
        key = f"features/{feature}/{name}"
        meta = store.read(key+".json")
        if meta["name"] != name or meta["encoder"] != feature:
            raise ValueError(key)
        store.download(key+".npz", folder / (name+".npz"), meta["sha256"])
        return name, meta["sha256"]

    with ThreadPoolExecutor(6) as pool:
        hashes = dict(pool.map(get, manifest()))
    batches, stride, mean, std, names, encoder = load(folder, split)
    if stride != 30 or encoder != feature or set(names) != set(hashes):
        raise ValueError("Unexpected cache")
    args = SimpleNamespace(device="cpu", epochs=15, batch=32, seconds=600, seed=seed)
    print("Loaded", feature, model, seed, fold, time.monotonic()-start, flush=True)
    result = train(model, batches, args, 20, mean, std, out, encoder, make_chunks=lazy_chunks)
    checkpoint = out / f"{model}.pt"
    state = torch.load(checkpoint, weights_only=True)
    net = build(model, len(mean), 20)
    net.load_state_dict(state["weights"])
    test_names = [n for n in names if n[:5] in split["test"]]
    by_subject = {}
    for person in split["test"]:
        nights = [night for name, night in zip(test_names, batches["test"], strict=True)
                  if name[:5] == person]
        logits, labels = predict(net, nights, "cpu", args.batch, 20, mean, std)
        by_subject[person] = dict(raw=metrics(logits, labels),
                                  calibrated=metrics(logits/state["temperature"], labels))
    key = f"fits/{feature}/{index:03d}"
    store.upload(checkpoint, key+".pt")
    store.write(key+".json", dict(model=model, seed=seed, fold=fold, split=split,
                                 feature=feature, inputs=hashes, subjects=by_subject,
                                 settings=vars(args), result=result, seconds=time.monotonic()-start))
    print(key, result["test"]["macro_f1"], time.monotonic()-start, flush=True)


def interval(values):
    values = np.asarray(values, dtype=float)
    sample = np.random.default_rng(20270101).choice(values, (10000, len(values)))
    return dict(mean=float(values.mean()), ci95=np.quantile(sample.mean(1), [.025, .975]).tolist(),
                n=len(values), positive=int((values > 0).sum()))


def summarize(rows):
    scores = {}
    controls = {}
    for row in rows:
        feature, model, seed, fold = (row[k] for k in ("feature", "model", "seed", "fold"))
        if row["split"] != folds()[fold] or set(row["subjects"]) != set(row["split"]["test"]):
            raise ValueError("Incorrect held-out participants")
        if controls.setdefault(feature, row["inputs"]) != row["inputs"]:
            raise ValueError("Mixed feature versions")
        for person, score in row["subjects"].items():
            key = feature, model, seed, person
            if key in scores:
                raise ValueError("Duplicate observation")
            scores[key] = score
    people = sorted({n[:5] for n in manifest()})
    averages = {}
    for feature in FEATURES:
        for model in HEADS:
            for person in people:
                observations = [scores[feature, model, s, person] for s in SEEDS]
                averages[feature, model, person] = np.mean([r["raw"]["macro_f1"] for r in observations])
    output = {}
    for group, subjects in [("all", people), ("outside_pilot", people[6:])]:
        results = {}
        for model in HEADS:
            by_feature = {f: np.array([averages[f, model, p] for p in subjects]) for f in FEATURES}
            results[model] = {f: interval(v) for f, v in by_feature.items()}
            for control in ("random", "spectral"):
                results[model]["sleepgpt_minus_"+control] = interval(by_feature["sleepgpt"]-by_feature[control])
        results["sleepgpt_history_gain"] = interval([
            averages["sleepgpt", "small", p]-averages["sleepgpt", "independent", p] for p in subjects])
        output[group] = results
    return output


def report(store):
    with ThreadPoolExecutor(6) as pool:
        keys = [f"fits/{feature}/{i:03d}.json" for feature in FEATURES for i in range(200)]
        summary = summarize(pool.map(store.read, keys))
    store.write("summary.json", summary)
    print(summary["all"]["small"])
