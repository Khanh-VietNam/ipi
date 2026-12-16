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

    validation_files = []
    testing_files = []

    for word in (*training.KEYWORDS, "cat", "dog"):
        val_file = f"{word}/validation.wav"
        test_file = f"{word}/testing.wav"

        write_wav(root / val_file)
        write_wav(root / test_file)

        validation_files.append(val_file)
        testing_files.append(test_file)

    (root / "validation_list.txt").write_text(
        "\n".join(validation_files) + "\n",
        encoding="utf-8",
    )
    (root / "testing_list.txt").write_text(
        "\n".join(testing_files) + "\n",
        encoding="utf-8",
    )

    write_wav(root / "_background_noise_/train_noise.wav", seconds=10)
    write_wav(root / "_background_noise_/running_tap.wav", seconds=2)
    write_wav(root / "_background_noise_/exercise_bike.wav", seconds=2)
    return root


@pytest.fixture(scope="module")
def dataset(gsc_root):
    return training.GSC12Dataset(GSCDataset(split="train", root=gsc_root))


def test_label_mapping_and_split(dataset):
    assert len(dataset.labels) == 12
    assert set(r["label"] for r in dataset.records) == set(range(12))
    for record in dataset.records:
        word = record["file"].split("/")[0]
        assert not record["file"].endswith(("/validation.wav", "/testing.wav"))
        if word in training.KEYWORDS:
            assert dataset.labels[record["label"]] == word
        elif word == "_background_noise_":
            assert dataset.labels[record["label"]] == "_silence_"
            assert "running_tap.wav" not in record["file"]
            assert "exercise_bike.wav" not in record["file"]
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
    counts = [
        sum(dataset.records[i]["label"] == label for i in indices)
        for label in range(12)
    ]

    assert counts == [2] * 12
    assert len(subset) == 24
    assert len(set(indices)) == len(indices)
    assert indices == repeated
    assert indices != different
    assert {dataset.records[i]["label"] for i in indices} == set(range(12))


@pytest.mark.parametrize(
    "split, speech_name, noise_name",
    [
        ("validation", "validation.wav", "running_tap.wav"),
        ("test", "testing.wav", "exercise_bike.wav"),
    ],
)
def test_held_out_split(gsc_root, split, speech_name, noise_name):
    base = GSCDataset(split=split, root=gsc_root)
    dataset = training.GSC12Dataset(base)

    assert set(r["label"] for r in dataset.records) == set(range(12))

    for record in dataset.records:
        if record["source_index"] is None:
            assert record["file"].endswith("/" + noise_name)
        else:
            assert record["file"].endswith("/" + speech_name)


def test_reject_incomplete_split(gsc_root):
    base = GSCDataset(split="validation", root=gsc_root)

    base.samples = [
        (path, label)
        for path, label in base.samples
        if base.labels[label] != "yes"
    ]

    with pytest.raises(ValueError, match="all 12 GSC classes"):
        training.GSC12Dataset(base)


def test_pilot_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_multiexit"])
    args = training.parse_args()
    assert args.fraction == 0.1
    assert args.epochs == 5


@pytest.mark.parametrize("use_cache", [False, True])
def test_training_smoke_and_logs(gsc_root, tmp_path, monkeypatch, use_cache):
    output = tmp_path / "pilot"
    monkeypatch.setattr(sys, "argv", [
        "train_multiexit", "--data-root", str(gsc_root),
        "--output-dir", str(output), "--device", "cpu",
        "--fraction", "0.1", "--epochs", "1", "--seed", "42",
        "--channels", "8", "--num-blocks", "1", "--batch-size", "8",
    ])
    if use_cache:
        sys.argv.extend([
            "--mfcc-cache-dir", str(tmp_path / "cache")
        ])

    training.main()

    config = json.loads((output / "config.json").read_text())
    subset = json.loads((output / "train_subset.json").read_text())
    metrics = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    inference = json.loads((output / "inference.json").read_text())

    assert config["mfcc_cache"] is use_cache

    if use_cache:
        details = config["mfcc_cache_details"]
        assert set(details) == {"train", "validation", "test"}
        assert all(
            item["cache_bytes"] > 0 for item in details.values()
        )

    assert config["num_classes"] == 12
    assert config["dataset_split"] == "official_train_validation_test"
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


    validation = json.loads(
        (output / "validation_subset.json").read_text()
    )
    testing = json.loads(
        (output / "test_subset.json").read_text()
    )
    test_metrics = json.loads(
        (output / "test_metrics.json").read_text()
    )

    assert validation["seed"] == 43
    assert testing["seed"] == 44
    assert validation["split"] == "validation"
    assert testing["split"] == "test"

    manifests = [subset, validation, testing]
    file_sets = [
        {r["file"] for r in manifest["samples"]}
        for manifest in manifests
    ]

    assert not file_sets[0] & file_sets[1]
    assert not file_sets[0] & file_sets[2]
    assert not file_sets[1] & file_sets[2]

    assert 0 <= metrics[0]["val_accuracy"] <= 1
    assert 0 <= metrics[0]["val_balanced_accuracy"] <= 1
    assert metrics[0]["data_loading_time_s"] >= 0
    assert metrics[0]["compute_time_s"] >= 0

    assert 0 <= test_metrics["accuracy"] <= 1
    assert 0 <= test_metrics["balanced_accuracy"] <= 1
    assert test_metrics["samples_processed"] == len(testing["samples"])

    assert len(test_metrics["confusion_matrix"]) == 12
    assert sum(
        sum(row) for row in test_metrics["confusion_matrix"]
    ) == len(testing["samples"])


@pytest.mark.parametrize("split", ["train", "validation", "test"])
def test_mfcc_cache_matches_direct_features(
    gsc_root, tmp_path, monkeypatch, split
):
    from train.mfcc_cache import prepare_mfcc_cache

    base = GSCDataset(split=split, root=gsc_root)
    dataset = training.GSC12Dataset(base)
    fraction = 0.1 if split == "train" else 1.0

    subset, indices = training.select_subset(
        dataset, fraction, 42
    )
    records = [dataset.records[i] for i in indices]

    cached, first = prepare_mfcc_cache(
        subset, records, base, tmp_path
    )

    assert first["cache_hit"] is False
    assert first["cache_bytes"] > 0
    assert len(cached) == len(subset)

    for i in range(len(subset)):
        direct, label = subset[i]
        feature, cached_label = cached[i]

        assert cached_label == label
        assert torch.equal(feature, direct)

    def fail_if_recomputed(self, index):
        raise AssertionError("MFCC was recomputed on cache hit")

    monkeypatch.setattr(
        training.GSC12Dataset,
        "__getitem__",
        fail_if_recomputed,
    )

    reused, second = prepare_mfcc_cache(
        subset, records, base, tmp_path
    )

    assert second["cache_hit"] is True
    assert second["build_time_s"] == 0
    assert second["cache_key"] == first["cache_key"]

    for i in range(len(cached)):
        assert torch.equal(reused[i][0], cached[i][0])
        assert reused[i][1] == cached[i][1]


def test_mfcc_cache_rejects_corrupted_file(gsc_root, tmp_path):
    from train.mfcc_cache import prepare_mfcc_cache

    base = GSCDataset(split="train", root=gsc_root)
    dataset = training.GSC12Dataset(base)
    subset, indices = training.select_subset(dataset, 0.1, 42)
    records = [dataset.records[i] for i in indices]

    cached, info = prepare_mfcc_cache(
        subset, records, base, tmp_path
    )
    del cached

    path = (
        tmp_path / "train"
        / info["cache_key"] / "features.npy"
    )

    with path.open("r+b") as stream:
        stream.seek(-1, 2)
        byte = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes([byte[0] ^ 1]))

    with pytest.raises(ValueError, match="checksum"):
        prepare_mfcc_cache(
            subset, records, base, tmp_path
        )
