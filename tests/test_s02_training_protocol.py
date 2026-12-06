"""Unit tests for the S02 training protocol."""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train.train_multiexit import (
    GSC12Dataset,
    KEYWORDS,
    LABELS,
    select_subset,
    evaluate,
    train_one_epoch,
)


def make_pool(silence=30):
    counts = [80] * 10 + [200, silence]
    records = [
        {"label": label}
        for label, count in enumerate(counts)
        for _ in range(count)
    ]
    return SimpleNamespace(records=records)


def test_sampling_class_balance():
    dataset = make_pool()
    subset, indices = select_subset(dataset, 0.1, 42)

    counts = Counter(
        dataset.records[i]["label"] for i in indices
    )

    assert len(subset) == 100
    assert all(counts[i] == 8 for i in range(10))
    assert counts[10] == 10
    assert counts[11] == 10
    assert len(indices) == len(set(indices))


def test_sampling_reproducibility():
    dataset = make_pool()

    _, a = select_subset(dataset, 0.1, 42)
    _, b = select_subset(dataset, 0.1, 42)
    _, c = select_subset(dataset, 0.1, 43)

    assert a == b
    assert a != c


def test_silence_availability_cap():
    dataset = make_pool(silence=3)
    subset, indices = select_subset(dataset, 0.1, 42)

    counts = Counter(
        dataset.records[i]["label"] for i in indices
    )

    assert counts[10] == 10
    assert counts[11] == 3
    assert len(subset) == 93


@pytest.mark.parametrize(
    "split, expected",
    [
        (
            "train",
            {
                "doing_the_dishes.wav",
                "dude_miaowing.wav",
                "pink_noise.wav",
                "white_noise.wav",
            },
        ),
        ("validation", {"running_tap.wav"}),
        ("test", {"exercise_bike.wav"}),
    ],
)
def test_background_noise_split(tmp_path, monkeypatch, split, expected):
    names = {
        "doing_the_dishes.wav",
        "dude_miaowing.wav",
        "pink_noise.wav",
        "white_noise.wav",
        "running_tap.wav",
        "exercise_bike.wav",
    }

    folder = tmp_path / "_background_noise_"
    folder.mkdir()

    for name in names:
        (folder / name).touch()

    monkeypatch.setattr(
        "train.train_multiexit.torchaudio.load",
        lambda path: (torch.zeros(1, 12), 4),
    )

    labels = list(KEYWORDS) + ["other"]

    base = SimpleNamespace(
        split=split,
        root=tmp_path,
        labels=labels,
        SAMPLE_RATE=4,
        target_length=4,
        samples=[
            (str(tmp_path / word / "sample.wav"), i)
            for i, word in enumerate(labels)
        ],
    )

    dataset = GSC12Dataset(base)

    actual = {
        name.split("/")[-1]
        for name in dataset.noise
    }

    assert actual == expected

    noise_records = [
        r for r in dataset.records if r["label"] == 11
    ]

    assert len(noise_records) == 5 * len(expected)


def test_evaluation_metrics():
    labels = torch.tensor(list(range(12)) + [0])
    predictions = torch.tensor(list(range(12)) + [1])

    logits = torch.nn.functional.one_hot(
        predictions, num_classes=12
    ).float() * 10

    loader = DataLoader(
        TensorDataset(logits, labels),
        batch_size=4,
        shuffle=False,
    )

    result = evaluate(
        nn.Identity(),
        loader,
        nn.CrossEntropyLoss(),
        torch.device("cpu"),
    )

    assert result["accuracy"] == pytest.approx(12 / 13)
    assert result["balanced_accuracy"] == pytest.approx(11.5 / 12)
    assert result["per_class_recall"][LABELS[0]] == pytest.approx(0.5)
    assert result["confusion_matrix"][0][1] == 1
    assert result["samples_processed"] == 13


def test_training_timing_breakdown():
    torch.manual_seed(42)

    features = torch.randn(24, 10)
    labels = torch.arange(24) % 12

    loader = DataLoader(
        TensorDataset(features, labels),
        batch_size=6,
        shuffle=False,
    )

    model = nn.Linear(10, 12)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    metrics = train_one_epoch(
        model,
        loader,
        optimizer,
        nn.CrossEntropyLoss(),
        torch.device("cpu"),
    )

    keys = [
        "data_loading_time_s",
        "device_transfer_time_s",
        "compute_time_s",
        "other_time_s",
    ]

    for key in keys:
        assert metrics[key] >= 0

    assert sum(metrics[k] for k in keys) == pytest.approx(
        metrics["epoch_time_s"], abs=1e-6
    )

    assert metrics["samples_processed"] == 24
    assert 0 <= metrics["train_accuracy"] <= 1
    assert metrics["train_loss"] > 0
    assert metrics["training_samples_per_second"] > 0
    assert metrics["peak_vram_mib"] is None
