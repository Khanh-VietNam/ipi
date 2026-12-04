"""S02 final-exit DSCNN pilot on GSC v2 (12 classes).

Run from the repository root: python -m train.train_multiexit
The existing S01 GSCDataset is not modified.
"""

import argparse
import json
import math
import random
import subprocess
import time
from collections import Counter
from pathlib import Path

import torch
import torchaudio
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from data.gsc import GSCDataset
from models.backbones import DSCNN

KEYWORDS = (
    "yes", "no", "up", "down", "left", "right",
    "on", "off", "stop", "go",
)
LABELS = KEYWORDS + ("_unknown_", "_silence_")
# Reserve this recording for future validation, as in TFDS.
VALIDATION_NOISE = "running_tap.wav"


class GSC12Train(Dataset):
    """Training-only adapter: ten keywords, unknown, and silence."""

    def __init__(self, base):
        if base.split != "train":
            raise ValueError("GSC12Train requires the official train split")

        self.base = base
        self.labels = LABELS
        self.records = []
        self.noise = {}

        for i, (path, old_label) in enumerate(base.samples):
            word = base.labels[old_label]
            label = LABELS.index(word) if word in KEYWORDS else 10
            self.records.append({
                "source_index": i,
                "file": Path(path).relative_to(base.root).as_posix(),
                "label": label,
                "start_sample": None,
            })

        # Real background recordings, not artificial MFCC tensors.
        # Use one-second windows with 0.5-second overlap.
        sample_rate = base.SAMPLE_RATE
        window = base.target_length
        for path in sorted((base.root / "_background_noise_").glob("*.wav")):
            if path.name == VALIDATION_NOISE:
                continue

            audio, sr = torchaudio.load(str(path))
            audio = audio.mean(dim=0, keepdim=True)
            if sr != sample_rate:
                audio = torchaudio.functional.resample(audio, sr, sample_rate)

            name = path.relative_to(base.root).as_posix()
            self.noise[name] = audio

            for start in range(0, audio.shape[-1] - window + 1, window // 2):
                self.records.append({
                    "source_index": None,
                    "file": name,
                    "label": 11,
                    "start_sample": start,
                })

        if set(r["label"] for r in self.records) != set(range(len(LABELS))):
            raise ValueError("Training data must contain all 12 GSC classes")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        source = record["source_index"]
        if source is not None:
            features, _ = self.base[source]
        else:
            start = record["start_sample"]
            end = start + self.base.target_length
            audio = self.noise[record["file"]][:, start:end]
            features = self.base._to_mfcc(audio, self.base.SAMPLE_RATE)
        return features, record["label"]
