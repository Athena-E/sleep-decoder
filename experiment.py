"""Compare temporal heads on identical, cached representations."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models import build
from prepare import STAGES

SPLIT = {"train": ["SC400", "SC401", "SC402", "SC403"],
         "validation": ["SC404"], "test": ["SC405"]}


def load(folder, split):
    subjects = sum(split.values(), [])
    if len(set(subjects)) != len(subjects):
        raise ValueError("Each subject must occur in exactly one split")
    nights = {}
    stride = None
    encoders = set()
    for subject in subjects:
        paths = sorted(folder.glob(subject + "?.npz"))
        if not paths:
            raise FileNotFoundError(f"No cache for {subject} in {folder}")
        for path in paths:
            with np.load(path) as data:
                x = torch.from_numpy(data["x"]).float()
                y = torch.from_numpy(data["y"]).long()
                step = int(data["stride"])
                encoders.add(str(data["encoder"]) if "encoder" in data else "spectral")
                if len(encoders) != 1:
                    raise ValueError("Cannot mix representations across nights")
            if step <= 0 or 30 % step or stride not in (None, step):
                raise ValueError("Inconsistent stride")
            stride = step
            if (x.ndim != 2 or y.shape != (len(x),) or not x.isfinite().all()
                    or y.min() < -1 or y.max() > 4 or not (y >= 0).any()
                    or ((y >= 0).nonzero() % (30//step)).any()):
                raise ValueError(f"Invalid cache {path}")
            nights[path.stem] = x, y
    grouped = {key: [v for night, v in nights.items() if night[:5] in ids]
               for key, ids in split.items()}
    std, mean = torch.std_mean(torch.cat([x for x, _ in grouped["train"]]), dim=0,
                               correction=0)
    return grouped, stride, mean, std.clamp_min(1e-5), list(nights), encoders.pop()


def chunks(nights, mean, std, context):
    # Reuse the previous half-block for warm-up. Score each endpoint exactly once.
    step = max(context // 2, 1)
    xs, ys = [], []
    for x, y in nights:
        x = (x - mean) / std
        for i in range(0, len(y), step):
            start, end = max(0, i + step - context), min(i + step, len(y))
            if not (y[i:end] >= 0).any():
                continue
            label = y[start:end].clone()
            label[:i-start] = -1
            xs.append(x[start:end])
            ys.append(label)
    return (nn.utils.rnn.pad_sequence(xs, batch_first=True),
            nn.utils.rnn.pad_sequence(ys, batch_first=True, padding_value=-1))


def metrics(logits, y):
    p = logits.softmax(-1)
    conf, pred = p.max(-1)
    hit = (pred == y).float()
    matrix = torch.bincount(y*5 + pred, minlength=25).reshape(5, 5)
    f1 = 2*matrix.diag() / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    bins = (conf * 10).long().clamp_max(9)
    ece = sum((hit - conf)[bins == i].sum().abs() for i in range(10)) / len(y)
    return dict(n=len(y), accuracy=hit.mean().item(), macro_f1=f1.mean().item(),
                per_stage_f1=dict(zip(STAGES, f1.tolist())), confusion=matrix.tolist(),
                nll=F.cross_entropy(logits, y).item(), ece=ece.item(),
                brier=(p - F.one_hot(y, 5)).square().sum(1).mean().item())


@torch.no_grad()
def predict(model, nights, device, size, context, mean, std):
    """Exactly match streaming replay, including a shorter prefix at night start."""
    model.eval()
    logits, labels = [], []
    for raw, y in nights:
        x = (raw - mean) / std
        prefix = model(x[None, :context].to(device))[0].cpu()
        valid = y[:context] >= 0
        logits.append(prefix[valid])
        labels.append(y[:context][valid])
        if len(x) <= context:
            continue
        windows = x.unfold(0, context, 1).transpose(1, 2)
        ends = torch.where(y[context:] >= 0)[0] + context
        for idx in ends.split(size):
            if len(idx):
                batch = windows[idx-context+1].to(device)
                logits.append(model(batch)[:, -1].cpu())
                labels.append(y[idx])
    return torch.cat(logits), torch.cat(labels)


def train(name, batches, args, context, mean, std, out, encoder, make_chunks=chunks):
    torch.manual_seed(args.seed)
    model = build(name, len(mean), context).to(args.device)
    lr = {"linear": .03, "gru": .003, "independent": .001, "small": .001, "full": .0001}[name]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    x, y = make_chunks(batches["train"], mean, std, context)
    def evaluate(split):
        return predict(model, batches[split], args.device, args.batch, context, mean, std)

    best = -1.
    history = []
    for epoch in range(1, args.epochs+1):
        model.train()
        for idx in torch.randperm(len(x)).split(args.batch):
            z = model(x[idx].to(args.device))
            loss = F.cross_entropy(z.flatten(0, 1), y[idx].flatten().to(args.device),
                                   ignore_index=-1)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        logits, labels = evaluate("validation")
        score = metrics(logits, labels)
        history.append(score["macro_f1"])
        if score["macro_f1"] > best:
            best = score["macro_f1"]
            best_epoch = epoch
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(weights)
    val, target = evaluate("validation")
    grid = torch.arange(5, 31)/10
    temp = float(min(grid, key=lambda t: F.cross_entropy(val / t, target).item()))
    torch.save(dict(model=name, encoder=encoder, context=context, mean=mean, std=std, weights=weights,
                    temperature=temp, stride=args.seconds // context), out / f"{name}.pt")
    test, truth = evaluate("test")
    return dict(parameters=sum(t.numel() for t in model.parameters()), lr=lr,
                best_epoch=best_epoch, validation_macro_f1=history, temperature=temp,
                test=metrics(test, truth), calibrated=metrics(test/temp, truth))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="data/spectral-30")
    parser.add_argument("--out", default="runs/pilot")
    parser.add_argument("--models", nargs="+", choices=["linear", "gru", "independent", "small", "full"],
                        default=["linear", "gru", "independent", "small"])
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rotate", action="store_true", help="Test each pilot subject once")
    args = parser.parse_args()
    torch.set_num_threads(2)
    out = Path(args.out)
    if not args.rotate:
        run(args, out, SPLIT)
        return
    ids = sum(SPLIT.values(), [])
    rows = []
    for i in range(len(ids)):
        order = ids[i:] + ids[:i]
        split = dict(train=order[:-2], validation=order[-2:-1], test=order[-1:])
        results = run(args, out / order[-1], split)
        for name, r in results.items():
            rows.append(dict(subject=order[-1], model=name, macro_f1=r["test"]["macro_f1"],
                             accuracy=r["test"]["accuracy"], nll=r["test"]["nll"],
                             calibrated_nll=r["calibrated"]["nll"]))
    (out / "subjects.json").write_text(json.dumps(rows, indent=2) + "\n")


def run(args, out, split):
    grouped, stride, mean, std, nights, encoder = load(Path(args.cache), split)
    if encoder != "spectral" and args.out == "runs/pilot":
        raise ValueError("Choose a separate --out for non-spectral features")
    if args.seconds % stride or min(args.seconds, args.epochs, args.batch) <= 0:
        raise ValueError("Use positive settings with context divisible by stride")
    context = args.seconds // stride
    out.mkdir(exist_ok=True, parents=True)
    results = {}
    report = dict(encoder=encoder, settings=vars(args), stride=stride, split=split, nights=nights,
                  stages=STAGES, results=results, torch=torch.__version__)
    for name in args.models:
        results[name] = train(name, grouped, args, context, mean, std, out, encoder)
        print(name, results[name]["test"], flush=True)
        (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")

    return results


if __name__ == "__main__":
    main()
