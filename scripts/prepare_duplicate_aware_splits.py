#!/usr/bin/env python
"""Create deterministic duplicate-aware 70/15/15 NSL manifests."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Iterable


SEED = 42
NUM_CLASSES = 36
SPLITS = ("train", "validation", "test")
RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rounded_targets(total: int) -> dict[str, int]:
    train = round(total * RATIOS["train"])
    validation = round(total * RATIOS["validation"])
    test = total - train - validation
    return {"train": train, "validation": validation, "test": test}


def enumerate_images(dataset_root: Path) -> list[tuple[str, int, str]]:
    rows: list[tuple[str, int, str]] = []
    for path in sorted(
        (item for item in dataset_root.rglob("*") if item.is_file()),
        key=lambda item: item.relative_to(dataset_root).as_posix(),
    ):
        relative = path.relative_to(dataset_root)
        parts = relative.parts
        if len(parts) < 3 or parts[0] not in {"Plain Background", "Random Background"}:
            continue
        try:
            label = int(parts[1])
        except ValueError:
            continue
        if not 0 <= label < NUM_CLASSES:
            continue
        rows.append((PurePosixPath(*parts).as_posix(), label, sha256_file(path)))
    return rows


def split_duplicate_groups(
    hash_groups: dict[str, list[tuple[str, int, str]]],
) -> dict[str, list[tuple[str, int]]]:
    assignments: dict[str, list[tuple[str, int]]] = {
        split: [] for split in SPLITS
    }

    by_class: dict[int, list[str]] = defaultdict(list)
    for digest, rows in hash_groups.items():
        labels = {label for _, label, _ in rows}
        if len(labels) != 1:
            raise RuntimeError(
                f"SHA-256 group {digest} spans conflicting class labels: {sorted(labels)}"
            )
        label = next(iter(labels))
        by_class[label].append(digest)

    for label in range(NUM_CLASSES):
        digests = sorted(by_class[label])
        rng = random.Random(SEED + label)
        rng.shuffle(digests)
        total = sum(len(hash_groups[digest]) for digest in digests)
        targets = rounded_targets(total)
        counts = {split: 0 for split in SPLITS}

        for digest in digests:
            rows = sorted(hash_groups[digest], key=lambda row: row[0])
            group_size = len(rows)
            remaining = sum(counts.values())
            remaining_target = sum(targets.values())
            if remaining + group_size <= remaining_target:
                split = max(
                    SPLITS,
                    key=lambda candidate: (
                        (targets[candidate] - counts[candidate]) / max(targets[candidate], 1),
                        rng.random(),
                    ),
                )
            else:
                split = max(
                    SPLITS,
                    key=lambda candidate: targets[candidate] - counts[candidate],
                )
            assignments[split].extend((row[0], row[1]) for row in rows)
            counts[split] += group_size

    return assignments


def write_manifest(path: Path, rows: Iterable[tuple[str, int]]) -> str:
    sorted_rows = sorted(rows, key=lambda row: row[0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("image_path", "label"))
        writer.writerows(sorted_rows)
    return sha256_file(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("dataset/NSL/NSL"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/corrected_shared_splits"),
    )
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()
    if not dataset_root.is_dir():
        parser.error(f"Dataset root does not exist: {dataset_root}")
    output_dir.mkdir(parents=True, exist_ok=True)

    enumerated = enumerate_images(dataset_root)
    if len(enumerated) != 54_000:
        raise RuntimeError(
            f"Expected 54,000 dataset images; found {len(enumerated)}"
        )
    class_counts = Counter(label for _, label, _ in enumerated)
    if set(class_counts) != set(range(NUM_CLASSES)):
        raise RuntimeError(f"Missing classes: {sorted(set(range(NUM_CLASSES)) - set(class_counts))}")

    hash_groups: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    for relative, label, digest in enumerated:
        hash_groups[digest].append((relative, label, digest))

    assignments = split_duplicate_groups(hash_groups)

    manifest_checksums: dict[str, str] = {}
    for split in SPLITS:
        manifest_checksums[split] = write_manifest(
            output_dir / f"{split}_manifest.csv",
            assignments[split],
        )

    errors: list[str] = []
    manifest_rows = {
        split: len(rows) for split, rows in assignments.items()
    }
    distributions: dict[str, dict[str, int]] = {}
    all_paths: set[str] = set()
    digest_audit: dict[str, set[str]] = defaultdict(set)
    within_group_duplicates = 0

    for split in SPLITS:
        counts = Counter(label for _, label in assignments[split])
        distributions[split] = {
            str(label): counts.get(label, 0) for label in range(NUM_CLASSES)
        }
        paths = [relative for relative, _ in assignments[split]]
        if len(paths) != len(set(paths)):
            errors.append(f"{split}: duplicate paths in manifest")
        overlap = all_paths & set(paths)
        if overlap:
            errors.append(f"{split}: path overlap with a previous split")
        all_paths.update(paths)

        for relative, label in assignments[split]:
            digest = sha256_file(dataset_root / Path(*PurePosixPath(relative).parts))
            digest_audit[digest].add(split)
            if len(digest_audit[digest]) > 1:
                errors.append("Cross-split SHA-256 duplicate detected")

    for digest, rows in hash_groups.items():
        if len(rows) > 1:
            within_group_duplicates += 1

    if all_paths != {relative for relative, _, _ in enumerated}:
        errors.append("Manifest coverage does not include every dataset image exactly once")

    for digest, involved_splits in digest_audit.items():
        if len(involved_splits) > 1:
            errors.append(f"SHA-256 duplicate group {digest} spans splits")

    cross_split_duplicate_groups = sum(
        1 for splits in digest_audit.values() if len(splits) > 1
    )
    cross_split_paths = sum(
        len([relative for relative, _, digest in enumerated if digest == digest_value])
        for digest_value, splits in digest_audit.items()
        if len(splits) > 1
    )

    verification = {
        "schema_version": 2,
        "seed": SEED,
        "split_ratios": RATIOS,
        "dataset_root_relative_to_repository": "dataset/NSL/NSL",
        "method": "Sorted enumeration; SHA-256 grouping; per-class deterministic seed; 70/15/15 assignment.",
        "source_manifest_mode": "enumerated dataset files",
        "manifest_sha256": manifest_checksums,
        "manifest_rows": manifest_rows,
        "class_distributions": distributions,
        "all_36_classes_present_in_each_split": all(
            set(distributions[split]) == set(str(label) for label in range(NUM_CLASSES))
            and all(distributions[split][str(label)] > 0 for label in range(NUM_CLASSES))
            for split in SPLITS
        ),
        "all_referenced_images_exist": len(enumerated) == 54_000,
        "complete_dataset_coverage": all_paths == {relative for relative, _, _ in enumerated},
        "duplicate_path_counts": {
            split: {
                "duplicate_path_groups": len(assignments[split])
                - len({relative for relative, _ in assignments[split]}),
                "extra_duplicate_rows": 0,
            }
            for split in SPLITS
        },
        "cross_split_sha256_duplicate_groups": cross_split_duplicate_groups,
        "cross_split_sha256_unique_paths": cross_split_paths,
        "hash_group_count": len(hash_groups),
        "groups_with_multiple_paths": within_group_duplicates,
        "per_class_target_counts": {
            str(label): rounded_targets(class_counts[label])
            for label in range(NUM_CLASSES)
        },
        "per_split_ratio": {
            split: manifest_rows[split] / len(enumerated)
            for split in SPLITS
        },
        "integrity_errors": sorted(set(errors)),
        "full_training_allowed": not errors,
    }

    audit = {
        "sha256_method": "SHA-256 of original image file bytes",
        "seed": SEED,
        "unique_image_paths_hashed": len(enumerated),
        "hash_group_count": len(hash_groups),
        "cross_split_duplicate_groups": cross_split_duplicate_groups,
        "cross_split_unique_paths": cross_split_paths,
        "within_split_or_same_split_duplicate_groups": sum(
            1 for rows in hash_groups.values() if len(rows) > 1
        ),
        "integrity_errors": verification["integrity_errors"],
        "full_training_allowed": verification["full_training_allowed"],
    }
    audit_path = output_dir / "image_duplicate_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    audit_sha256 = sha256_file(audit_path)
    verification["image_duplicate_audit_sha256"] = audit_sha256
    verification["image_duplicate_audit_file"] = audit_path.name
    verification_path = output_dir / "verification.json"
    verification_path.write_text(
        json.dumps(verification, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(f"Corrected manifests: {output_dir}")
    print(f"Manifest rows: {manifest_rows}")
    print(f"Per-split ratios: {verification['per_split_ratio']}")
    print(f"Cross-split SHA-256 duplicate groups: {cross_split_duplicate_groups}")
    print(f"Complete coverage: {verification['complete_dataset_coverage']}")
    print(f"Verification: {'PASS' if not errors else 'BLOCKED'}")
    if errors:
        for error in sorted(set(errors)):
            print(f"BLOCKER: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
