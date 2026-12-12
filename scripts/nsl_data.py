"""Shared manifests and input pipeline for both NSL model baselines."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler


EXPECTED_COUNTS = {"train": 37_800, "validation": 8_100, "test": 8_100}
IMAGE_SIZE = (256, 256)
BATCH_SIZE = 32
SEED = 42


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_shared_manifests(
    repository_root: Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    dataset_root = repository_root / "dataset" / "NSL" / "NSL"
    split_root = repository_root / "outputs" / "corrected_shared_splits"
    verification_path = split_root / "verification.json"
    if not verification_path.is_file():
        raise FileNotFoundError(
            f"Missing {verification_path}; run scripts/prepare_duplicate_aware_splits.py first."
        )
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    if verification.get("schema_version") != 2:
        raise ValueError("Shared split verification is not the corrected schema.")
    audit_path = split_root / "image_duplicate_audit.json"
    if not audit_path.is_file():
        raise FileNotFoundError(f"Missing duplicate-aware audit: {audit_path}")
    if _sha256(audit_path) != verification["image_duplicate_audit_sha256"]:
        raise ValueError(f"Duplicate-aware audit checksum mismatch: {audit_path}")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit["cross_split_duplicate_groups"] > 0:
        verification["full_training_allowed"] = False
    if verification.get("integrity_errors"):
        verification["full_training_allowed"] = False
    if not verification.get("complete_dataset_coverage"):
        verification["full_training_allowed"] = False
    manifests: dict[str, list[dict[str, Any]]] = {}
    expected_counts = verification["manifest_rows"]
    for split in ("train", "validation", "test"):
        expected_count = int(expected_counts[split])
        path = split_root / f"{split}_manifest.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing portable split manifest: {path}")
        if _sha256(path) != verification["manifest_sha256"][split]:
            raise ValueError(f"{split} manifest checksum mismatch: {path}")
        with path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ["image_path", "label"]:
                raise ValueError(f"Unexpected columns in {path}: {reader.fieldnames}")
            rows = [
                {
                    "split": split,
                    "image_path": row["image_path"],
                    "label": int(row["label"]),
                    "background": row["image_path"].split("/", 1)[0],
                }
                for row in reader
            ]
        if len(rows) != expected_count:
            raise ValueError(f"{split}: expected {expected_count} rows, found {len(rows)}")
        counts = {label: 0 for label in range(36)}
        for row in rows:
            counts[row["label"]] += 1
            image_path = dataset_root / Path(row["image_path"])
            if not image_path.is_file():
                raise FileNotFoundError(f"Manifest image is missing: {image_path}")
        saved_counts = verification["class_distributions"][split]
        if counts != {int(label): saved_counts[label] for label in saved_counts}:
            raise ValueError(f"{split}: manifest class distribution changed")
        if len({row["image_path"] for row in rows}) != len(rows):
            raise ValueError(f"{split}: duplicate paths in portable manifest")
        manifests[split] = rows

    path_sets = {
        split: {row["image_path"] for row in rows}
        for split, rows in manifests.items()
    }
    for left, right in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        if path_sets[left] & path_sets[right]:
            raise ValueError(f"Image paths overlap between {left} and {right}")
    return manifests, verification


def _rotate_with_reflect_fill(image: torch.Tensor, angle_degrees: float) -> torch.Tensor:
    angle = math.radians(angle_degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    theta = image.new_tensor(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0]]
    ).unsqueeze(0)
    grid = F.affine_grid(theta, (1, *image.shape), align_corners=False)
    return F.grid_sample(
        image.unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="reflection",
        align_corners=False,
    ).squeeze(0)


def _original_augmentation(image: torch.Tensor) -> torch.Tensor:
    if torch.rand(()).item() < 0.35:
        image = torch.flip(image, dims=(-1,))
    if torch.rand(()).item() < 0.05:
        factor = torch.empty(()).uniform_(0.8, 1.2).item()
        channel_means = image.mean(dim=(-2, -1), keepdim=True)
        image = ((image - channel_means) * factor + channel_means).clamp(0, 1)
    if torch.rand(()).item() < 0.25:
        angle = torch.empty(()).uniform_(-30.0, 30.0).item()
        image = _rotate_with_reflect_fill(image, angle)
    return image


class NSLImageDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        dataset_root: Path,
        rows: list[dict[str, Any]],
        augment: bool = False,
    ) -> None:
        self.dataset_root = dataset_root
        self.rows = rows
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        path = self.dataset_root / Path(row["image_path"])
        with Image.open(path) as source:
            image = np.array(source.convert("RGB"), copy=True)
        tensor = torch.from_numpy(image).permute(2, 0, 1).to(torch.float32).div_(255.0)
        tensor = F.interpolate(
            tensor.unsqueeze(0),
            size=IMAGE_SIZE,
            mode="bilinear",
            align_corners=False,
            antialias=False,
        ).squeeze(0)
        if self.augment:
            tensor = _original_augmentation(tensor)
        return tensor, torch.tensor(row["label"], dtype=torch.long)


class BufferShuffleSampler(Sampler[int]):
    """Seeded bounded shuffle corresponding to tf.data buffer_size=1024."""

    def __init__(self, data_source: Dataset, seed: int = SEED) -> None:
        self.size = len(data_source)
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return self.size

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        self.epoch += 1
        buffer = list(range(min(1_024, self.size)))
        for next_index in range(1_024, self.size):
            selected = int(torch.randint(len(buffer), (1,), generator=generator).item())
            yield buffer[selected]
            buffer[selected] = next_index
        for selected in torch.randperm(len(buffer), generator=generator).tolist():
            yield buffer[selected]


def create_data_loaders(
    repository_root: Path,
    batch_size: int = BATCH_SIZE,
    num_workers: int = 0,
) -> tuple[dict[str, DataLoader], dict[str, Any], BufferShuffleSampler]:
    manifests, verification = load_shared_manifests(repository_root)
    dataset_root = repository_root / "dataset" / "NSL" / "NSL"
    datasets = {
        "train": NSLImageDataset(dataset_root, manifests["train"], augment=True),
        "validation": NSLImageDataset(
            dataset_root, manifests["validation"], augment=False
        ),
        "test": NSLImageDataset(dataset_root, manifests["test"], augment=False),
    }
    sampler = BufferShuffleSampler(datasets["train"], seed=SEED)
    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            drop_last=False,
        ),
        "validation": DataLoader(
            datasets["validation"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            drop_last=False,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            drop_last=False,
        ),
    }
    return loaders, verification, sampler
