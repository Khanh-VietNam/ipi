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


def select_subset(dataset, fraction, seed):
    """Stratified sample, without replacement, from the 12-class pool."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")

    groups = [[] for _ in LABELS]
    for i, record in enumerate(dataset.records):
        groups[record["label"]].append(i)

    target = int(len(dataset) * fraction)
    quotas = [len(g) * fraction for g in groups]
    counts = [math.floor(q) for q in quotas]
    order = sorted(range(len(groups)), key=lambda i: quotas[i] - counts[i], reverse=True)
    for i in order[:target - sum(counts)]:
        counts[i] += 1

    if min(counts) < 1:
        raise ValueError("Subset too small to include all 12 classes")

    rng = random.Random(seed)
    indices = sorted(i for group, n in zip(groups, counts) for i in rng.sample(group, n))
    return Subset(dataset, indices), indices


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="./data/gsc_data")
    parser.add_argument("--output-dir", default="./runs/s02_pilot")
    parser.add_argument("--fraction", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--num-blocks", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if not 0 < args.fraction <= 1:
        parser.error("fraction must be in (0, 1]")
    if min(args.epochs, args.batch_size, args.channels, args.num_blocks) <= 0:
        parser.error("epochs, batch-size, channels and num-blocks must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr must be positive and finite")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")
    return args


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    return torch.device(requested)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    loss_sum = correct = total = 0
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()

    for features, labels in loader:
        features, labels = features.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(features)
        loss = criterion(logits, labels)
        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        total += labels.numel()
        loss_sum += loss.item() * labels.numel()
        correct += (logits.argmax(1) == labels).sum().item()

    synchronize(device)
    elapsed = time.perf_counter() - start
    if total == 0:
        raise RuntimeError("No training samples processed")
    peak = torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None
    return {
        "train_loss": loss_sum / total,
        "train_accuracy": correct / total,
        "epoch_time_s": elapsed,
        "peak_vram_mib": peak,
        "samples_processed": total,
    }


@torch.no_grad()
def benchmark_inference(model, features, device, repeats=10):
    model.eval()
    features = features.to(device)
    model(features)  # Warm-up, not timed.
    synchronize(device)
    start = time.perf_counter()
    for _ in range(repeats):
        model(features)
    synchronize(device)
    return {
        "inference_time_per_batch_ms": (time.perf_counter() - start) * 1000 / repeats,
        "inference_batch_size": features.shape[0],
        "inference_repeats": repeats,
    }


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())

    base = GSCDataset(split="train", root=args.data_root)
    dataset = GSC12Train(base)
    subset, indices = select_subset(dataset, args.fraction, args.seed)
    selected = [dataset.records[i] for i in indices]
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, generator=torch.Generator().manual_seed(args.seed))

    model = DSCNN(num_classes=len(LABELS), channels=args.channels,
                  num_blocks=args.num_blocks).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)

    def class_counts(records):
        counts = Counter(r["label"] for r in records)
        return {label: counts[i] for i, label in enumerate(LABELS)}

    metadata = {
        "config": vars(args),
        "git_hash": git_hash,
        "git_dirty_before_run": git_dirty,
        "torch_version": str(torch.__version__),
        "torchaudio_version": str(torchaudio.__version__),
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "dataset_split": "train",
        "label_protocol": "10_keywords_plus_unknown_and_background_silence",
        "labels": list(LABELS),
        "num_classes": len(LABELS),
        "original_train_speech_size": len(base),
        "full_12_class_train_size": len(dataset),
        "subset_size": len(subset),
        "actual_fraction": len(subset) / len(dataset),
        "full_class_counts": class_counts(dataset.records),
        "subset_class_counts": class_counts(selected),
        "silence_window_samples": base.target_length,
        "silence_stride_samples": base.target_length // 2,
        "silence_sample_rate": base.SAMPLE_RATE,
        "reserved_validation_noise": VALIDATION_NOISE,
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "trace_split": None,  # No energy traces in the training pilot.
    }
    write_json(output / "config.json", metadata)
    write_json(output / "train_subset.json", {
        "seed": args.seed, "split": "train", "indices": indices, "samples": selected,
    })
    print(json.dumps(metadata, indent=2), flush=True)

    with (output / "metrics.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, args.epochs + 1):
            metrics = train_one_epoch(model, loader, optimizer, criterion, device)
            metrics["epoch"] = epoch
            line = json.dumps(metrics)
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)

    # Fixed batch from the recorded subset; exclude data loading from timing.
    size = min(args.batch_size, len(subset))
    features = torch.stack([subset[i][0] for i in range(size)])
    inference = benchmark_inference(model, features, device)
    inference["subset_indices"] = indices[:size]
    write_json(output / "inference.json", inference)
    torch.save({"model_state_dict": model.state_dict(), "metadata": metadata,
                "optimizer_state_dict": optimizer.state_dict(), "epochs": args.epochs},
               output / "checkpoint.pt")
    print(json.dumps(inference, indent=2), flush=True)
    print(f"Pilot logs saved to: {output}")


if __name__ == "__main__":
    main()
