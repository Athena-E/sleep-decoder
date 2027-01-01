"""Replay a recording in order and emit calibrated probabilities as CSV."""
import argparse
import csv
from collections import deque
from pathlib import Path
import sys

import numpy as np
import torch

from models import build
from prepare import read_night, spectral, STAGES


class Stream:
    """A fresh stream per recording. Input is exactly one second of 100 Hz data."""

    def __init__(self, checkpoint, encoder=None):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if encoder is None:
            name = state.get("encoder", "spectral")
            if name == "spectral":
                encoder = spectral
            else:
                from sleepgpt import Encoder
                encoder = Encoder(name)
        self.encoder = encoder
        self.mean, self.std = state["mean"], state["std"]
        self.model = build(state["model"], len(self.mean), state["context"])
        self.model.load_state_dict(state["weights"])
        self.model.eval()
        self.temperature = state["temperature"]
        self.stride = state["stride"]
        self.samples = deque(maxlen=30)
        self.tokens = deque(maxlen=state["context"])
        self.seconds = 0

    @torch.inference_mode()
    def push(self, second):
        if second.shape != (3, 100) or not np.isfinite(second).all():
            raise ValueError("Expected one finite second of EEG/EEG/EOG")
        self.samples.append(second.copy())
        self.seconds += 1
        if self.seconds < 30 or (self.seconds-30) % self.stride:
            return None
        window = np.concatenate(self.samples, axis=1)[None]
        token = torch.as_tensor(self.encoder(window)[0], dtype=torch.float32)
        self.tokens.append((token - self.mean) / self.std)
        z = self.model(torch.stack(list(self.tokens))[None])[0, -1]
        return (z / self.temperature).softmax(-1).tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--seconds", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    stream = Stream(args.checkpoint)
    raw, _ = read_night(args.recording)
    writer = csv.writer(sys.stdout)
    writer.writerow(["end_second", *STAGES])
    for second in raw.reshape(3, -1, 100).transpose(1, 0, 2)[:args.seconds]:
        p = stream.push(second)
        if p is not None:
            writer.writerow([stream.seconds, *p])
