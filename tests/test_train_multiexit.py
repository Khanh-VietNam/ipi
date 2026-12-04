"""S02 integration tests using a tiny synthetic GSC-style WAV dataset."""

import json
import math
import sys
import wave

import pytest
import torch

from data.gsc import GSCDataset
from train import train_multiexit as training


def write_wav(path, seconds=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Synthetic PCM audio, not a real GSC recording.
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x01\x00" * (16000 * seconds))


@pytest.fixture(scope="module")
def gsc_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("gsc_fixture")
    for word in (*training.KEYWORDS, "cat", "dog"):
        for i in range(20):
            write_wav(root / word / f"train_{i}.wav")

    write_wav(root / "yes/validation.wav")
    write_wav(root / "yes/testing.wav")
    (root / "validation_list.txt").write_text("yes/validation.wav\n")
    (root / "testing_list.txt").write_text("yes/testing.wav\n")
    write_wav(root / "_background_noise_/train_noise.wav", seconds=10)
    write_wav(root / "_background_noise_/running_tap.wav", seconds=2)
    return root


@pytest.fixture(scope="module")
def dataset(gsc_root):
    return training.GSC12Train(GSCDataset(split="train", root=gsc_root))


def test_label_mapping_and_split(dataset):
    assert len(dataset.labels) == 12
    assert set(r["label"] for r in dataset.records) == set(range(12))
    for record in dataset.records:
        word = record["file"].split("/")[0]
        assert record["file"] not in {"yes/validation.wav", "yes/testing.wav"}
        if word in training.KEYWORDS:
            assert dataset.labels[record["label"]] == word
        elif word == "_background_noise_":
            assert dataset.labels[record["label"]] == "_silence_"
            assert "running_tap.wav" not in record["file"]
        else:
            assert dataset.labels[record["label"]] == "_unknown_"


def test_speech_unknown_and_silence_features(dataset):
    for label in (0, 10, 11):
        index = next(i for i, r in enumerate(dataset.records) if r["label"] == label)
        features, target = dataset[index]
        assert features.shape == (49, 10)
        assert torch.isfinite(features).all()
        assert target == label


def test_subset_size_and_reproducibility(dataset):
    subset, indices = training.select_subset(dataset, 0.1, 42)
    _, repeated = training.select_subset(dataset, 0.1, 42)
    _, different = training.select_subset(dataset, 0.1, 43)
    assert len(subset) == int(0.1 * len(dataset))
    assert len(set(indices)) == len(indices)
    assert indices == repeated
    assert indices != different
    assert {dataset.records[i]["label"] for i in indices} == set(range(12))


def test_reject_non_training_split(gsc_root):
    base = GSCDataset(split="validation", root=gsc_root)
    with pytest.raises(ValueError, match="train split"):
        training.GSC12Train(base)


def test_pilot_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_multiexit"])
    args = training.parse_args()
    assert args.fraction == 0.1
    assert args.epochs == 5


def test_training_smoke_and_logs(gsc_root, tmp_path, monkeypatch):
    output = tmp_path / "pilot"
    monkeypatch.setattr(sys, "argv", [
        "train_multiexit", "--data-root", str(gsc_root),
        "--output-dir", str(output), "--device", "cpu",
        "--fraction", "0.1", "--epochs", "1", "--seed", "42",
        "--channels", "8", "--num-blocks", "1", "--batch-size", "8",
    ])
    training.main()

    config = json.loads((output / "config.json").read_text())
    subset = json.loads((output / "train_subset.json").read_text())
    metrics = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    inference = json.loads((output / "inference.json").read_text())

    assert config["num_classes"] == 12
    assert config["dataset_split"] == "train"
    assert config["config"]["seed"] == subset["seed"] == 42
    assert config["git_hash"]
    assert config["subset_size"] == len(subset["samples"])
    assert len(metrics) == 1
    assert metrics[0]["epoch"] == 1
    assert metrics[0]["samples_processed"] == config["subset_size"]
    assert math.isfinite(metrics[0]["train_loss"])
    assert 0 <= metrics[0]["train_accuracy"] <= 1
    assert metrics[0]["epoch_time_s"] > 0
    assert metrics[0]["peak_vram_mib"] is None  # CPU only
    assert inference["inference_time_per_batch_ms"] > 0
    assert (output / "checkpoint.pt").stat().st_size > 0
