"""Persistent, split-specific MFCC cache for S02."""

import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio
from torch.utils.data import Dataset


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest_json(value):
    data = json.dumps(
        value, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


class CachedMFCCDataset(Dataset):
    """Read cached features through read-only memory mapping."""

    def __init__(self, directory):
        directory = Path(directory)
        self.features = np.load(
            directory / "features.npy",
            mmap_mode="r", allow_pickle=False,
        )
        self.labels = np.load(
            directory / "labels.npy",
            mmap_mode="r", allow_pickle=False,
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        features = torch.from_numpy(
            self.features[index].copy()
        )
        return features, int(self.labels[index])


def prepare_mfcc_cache(subset, records, base, cache_root):
    """Build once, then validate and reuse immutable cache files."""

    start = time.perf_counter()
    if len(subset) != len(records) or not records:
        raise ValueError("Invalid cache subset")

    root = Path(base.root)
    repository = Path(__file__).resolve().parents[1]

    source_hashes = {
        name: sha256_file(repository / name)
        for name in (
            "data/gsc.py",
            "train/train_multiexit.py",
            "train/mfcc_cache.py",
        )
    }

    files = sorted({r["file"] for r in records})
    audio_hashes = {
        name: sha256_file(root / name)
        for name in files
    }

    identity = {
        "schema_version": 1,
        "split": base.split,
        "sample_rate": base.SAMPLE_RATE,
        "target_length": base.target_length,
        "records_sha256": digest_json(records),
        "audio_sha256": digest_json(audio_hashes),
        "source_sha256": source_hashes,
        "torch_version": str(torch.__version__),
        "torchaudio_version": str(torchaudio.__version__),
        "numpy_version": np.__version__,
    }

    key = digest_json(identity)
    parent = Path(cache_root) / base.split
    parent.mkdir(parents=True, exist_ok=True)
    directory = parent / key

    cache_hit = directory.exists()
    build_time = 0.0

    expected_labels = np.asarray(
        [r["label"] for r in records],
        dtype=np.int64,
    )

    if not cache_hit:
        build_start = time.perf_counter()

        features = []
        labels = []

        with torch.no_grad():
            for i in range(len(subset)):
                feature, label = subset[i]

                if label != records[i]["label"]:
                    raise ValueError("Cache label mismatch")

                if feature.dtype != torch.float32:
                    raise ValueError("Unexpected MFCC dtype")

                if not torch.isfinite(feature).all():
                    raise ValueError("Non-finite MFCC features")

                features.append(feature.detach().cpu())
                labels.append(label)

        array = torch.stack(features).numpy()
        labels = np.asarray(labels, dtype=np.int64)

        with tempfile.TemporaryDirectory(dir=parent) as temp:
            payload = Path(temp) / "payload"
            payload.mkdir()

            np.save(payload / "features.npy", array)
            np.save(payload / "labels.npy", labels)

            checksums = {
                name: sha256_file(payload / name)
                for name in ("features.npy", "labels.npy")
            }

            manifest = {
                "cache_key": key,
                "identity": identity,
                "samples": len(records),
                "feature_shape": list(array.shape),
                "feature_dtype": str(array.dtype),
                "checksums": checksums,
            }

            (payload / "manifest.json").write_text(
                json.dumps(manifest, indent=2) + "\n",
                encoding="utf-8",
            )

            payload.rename(directory)

        build_time = time.perf_counter() - build_start

    manifest = json.loads(
        (directory / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    if (
        manifest["cache_key"] != key
        or manifest["identity"] != identity
        or manifest["samples"] != len(records)
    ):
        raise ValueError("Cache identity mismatch")

    for name in ("features.npy", "labels.npy"):
        if sha256_file(directory / name) != manifest["checksums"][name]:
            raise ValueError("Cache checksum mismatch: " + name)

    cached = CachedMFCCDataset(directory)

    if (
        len(cached) != len(subset)
        or cached.features.shape[0] != len(subset)
        or cached.features.dtype != np.float32
        or list(cached.features.shape) != manifest["feature_shape"]
        or cached.labels.dtype != np.int64
        or not np.array_equal(cached.labels, expected_labels)
    ):
        raise ValueError("Invalid cached arrays")

    info = {
        "split": base.split,
        "cache_key": key,
        "cache_hit": cache_hit,
        "samples": len(cached),
        "feature_shape": list(cached.features.shape),
        "build_time_s": build_time,
        "prepare_time_s": time.perf_counter() - start,
        "cache_bytes": sum(
            (directory / name).stat().st_size
            for name in ("features.npy", "labels.npy")
        ),
        "checksums": manifest["checksums"],
        "storage": "numpy_npy_memory_mapped",
    }

    return cached, info
