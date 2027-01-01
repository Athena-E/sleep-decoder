"""Sleep Cassette recordings -> one cache per night with sparse endpoint targets."""
import argparse
from pathlib import Path

import edfio
import numpy as np

CHANNELS = ("EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal")
STAGES = ("W", "N1", "N2", "N3", "REM")
CODES = {"W": 0, "1": 1, "2": 2, "3": 3, "4": 3, "R": 4}
BANDS = (0.5, 4, 8, 12, 16, 30, 45)


def targets(annotations, epochs):
    labels = np.full(epochs, -1, dtype=np.int64)
    for a in annotations:
        if not a.text.startswith("Sleep stage "):
            continue
        code = a.text.removeprefix("Sleep stage ")
        if code == "?":
            continue
        if a.onset % 30 or a.duration is None or a.duration % 30:
            raise ValueError(f"Off-grid annotation {a}")
        start, stop = int(a.onset / 30), int((a.onset + a.duration) / 30)
        if start < 0 or np.any(labels[start:stop] >= 0):
            raise ValueError(f"Invalid annotation {a}")
        labels[start:stop] = CODES[code]
    return labels


def spectral(windows):
    # Average periodograms from 15 two-second segments within each trailing window.
    x = windows.reshape(len(windows), len(CHANNELS), 15, 200)
    x = (x - x.mean(-1, keepdims=True)) * np.hanning(200).astype("f")
    power = (abs(np.fft.rfft(x)) ** 2).mean(axis=2)
    bands = [power[..., int(a*2):int(b*2)].sum(-1)
             for a, b in zip(BANDS, BANDS[1:])]
    return np.log(np.stack(bands, axis=-1) + 1e-8).reshape(len(x), -1)


def encode(signal, labels, stride, encoder=spectral):
    """Encoder must map independent [batch, 3, 3000] windows to [batch, d]."""
    if stride <= 0 or 30 % stride or signal.shape != (3, len(labels)*3000):
        raise ValueError("Expected aligned 100 Hz data and a stride dividing 30")
    windows = np.lib.stride_tricks.sliding_window_view(signal, 3000, axis=1)
    windows = windows[:, ::stride*100].transpose(1, 0, 2)
    features = np.concatenate([encoder(windows[i:i+256])
                               for i in range(0, len(windows), 256)]).astype("f")
    if features.ndim != 2 or len(features) != len(windows) or not np.isfinite(features).all():
        raise ValueError("Invalid encoder output")
    y = np.full(len(features), -1, dtype=np.int64)
    y[::30//stride] = labels
    return features, y


def read_night(path):
    hyp, = path.parent.glob(path.name[:6] + "*-Hypnogram.edf")
    psg = edfio.read_edf(path)
    scores = edfio.read_edf(hyp)
    if psg.starttime != scores.starttime or psg.startdate != scores.startdate:
        raise ValueError("Recording and annotations have different origins")
    signals = [psg.get_signal(c) for c in CHANNELS]
    if any(s.sampling_frequency != 100 or s.physical_dimension != "uV" for s in signals):
        raise ValueError("Expected 100 Hz channels in microvolts")
    raw = np.stack([s.data.astype("f") for s in signals])
    return raw, targets(scores.annotations, raw.shape[1] // 3000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stride", type=int, default=30)
    parser.add_argument("--encoder", choices=["sleepgpt", "random", "spectral"], default="spectral")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    encoder = spectral
    if args.encoder != "spectral":
        import torch
        from sleepgpt import Encoder
        torch.set_num_threads(args.threads)
        encoder = Encoder(args.encoder, args.device, args.batch)
    out = Path(f"data/{args.encoder}-{args.stride}")
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(Path("data/sleep-cassette").glob("SC4*-PSG.edf"))
    if not paths:
        parser.error("Run fetch.py first")
    for path in paths:
        x, y = encode(*read_night(path), args.stride, encoder)
        print(path.name, x.shape, np.bincount(y[y >= 0]), flush=True)
        np.savez(out / (path.name[:6] + ".npz"), x=x, y=y, stride=args.stride, encoder=args.encoder)
