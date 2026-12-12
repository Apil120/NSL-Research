#!/usr/bin/env python
"""Convert teammate label CSVs to portable manifests and audit split integrity."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any


EXPECTED_COUNTS = {"train": 37_800, "validation": 8_100, "test": 8_100}
EXPECTED_PER_CLASS = {"train": 1_050, "validation": 225, "test": 225}
CLASSES = tuple(str(label) for label in range(36))
SPLIT_INPUTS = {
    "train": "train_labels.csv",
    "validation": "val_labels.csv",
    "test": "test_labels.csv",
}
DATASET_SEGMENT = re.compile(
    r"(?:^|[\\/])(Plain Background|Random Background)[\\/](.+)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Sample:
    split: str
    image_path: str
    label: int
    source_row: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def portable_dataset_path(source_path: str) -> str:
    match = DATASET_SEGMENT.search(source_path.strip())
    if not match:
        raise ValueError(
            "image_path must contain a Plain Background or Random Background "
            f"dataset segment: {source_path!r}"
        )
    background, suffix = match.groups()
    background = (
        "Plain Background"
        if background.casefold() == "plain background".casefold()
        else "Random Background"
    )
    parts = [part for part in re.split(r"[\\/]+", suffix) if part]
    if len(parts) < 2 or any(part in {".", ".."} for part in parts):
        raise ValueError(f"Unsafe dataset-relative path: {source_path!r}")
    return PurePosixPath(background, *parts).as_posix()


def read_split(split: str, csv_path: Path) -> tuple[list[Sample], str]:
    samples: list[Sample] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["image_path", "label"]:
            raise ValueError(
                f"{csv_path}: expected columns ['image_path', 'label']; "
                f"found {reader.fieldnames!r}"
            )
        for row_number, row in enumerate(reader, start=2):
            try:
                relative_path = portable_dataset_path(row["image_path"])
                label = int(row["label"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"{csv_path}:{row_number}: {error}") from error
            if str(label) not in CLASSES:
                raise ValueError(
                    f"{csv_path}:{row_number}: label {label} is outside 0..35"
                )
            path_class = PurePosixPath(relative_path).parts[1]
            if path_class != str(label):
                raise ValueError(
                    f"{csv_path}:{row_number}: folder class {path_class!r} "
                    f"does not match label {label}"
                )
            samples.append(Sample(split, relative_path, label, row_number))
    return samples, sha256_file(csv_path)


def write_manifest(path: Path, samples: list[Sample]) -> str:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("image_path", "label"))
        writer.writerows((sample.image_path, sample.label) for sample in samples)
    return sha256_file(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("dataset/NSL/NSL"),
        help="Local extracted dataset root (default: dataset/NSL/NSL)",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("splits"),
        help="Directory containing the three original *_labels.csv files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/shared_splits"),
        help="Directory for portable manifests and audit reports",
    )
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    if not dataset_root.is_dir():
        parser.error(f"Dataset root does not exist: {dataset_root}")
    output_dir.mkdir(parents=True, exist_ok=True)

    split_samples: dict[str, list[Sample]] = {}
    source_checksums: dict[str, str] = {}
    for split, filename in SPLIT_INPUTS.items():
        source_csv = source_dir / filename
        if not source_csv.is_file():
            parser.error(f"Required source CSV does not exist: {source_csv}")
        samples, checksum = read_split(split, source_csv)
        split_samples[split] = samples
        source_checksums[filename] = checksum

    manifests = {
        split: output_dir / f"{split}_manifest.csv"
        for split in SPLIT_INPUTS
    }
    manifest_checksums = {
        split: write_manifest(manifests[split], split_samples[split])
        for split in SPLIT_INPUTS
    }

    errors: list[str] = []
    split_path_sets: dict[str, set[str]] = {}
    row_path_counts: dict[str, Counter[str]] = {}
    class_distributions: dict[str, dict[str, int]] = {}
    basename_reports: dict[str, dict[str, Any]] = {}
    missing_paths: list[dict[str, Any]] = []
    resolved_paths: dict[str, Path] = {}

    for split, samples in split_samples.items():
        split_path_sets[split] = {sample.image_path for sample in samples}
        row_path_counts[split] = Counter(sample.image_path for sample in samples)
        counts = Counter(sample.label for sample in samples)
        class_distributions[split] = {
            str(label): counts.get(label, 0) for label in range(36)
        }
        if len(samples) != EXPECTED_COUNTS[split]:
            errors.append(
                f"{split}: expected {EXPECTED_COUNTS[split]} rows, found {len(samples)}"
            )
        if counts != Counter(
            {label: EXPECTED_PER_CLASS[split] for label in range(36)}
        ):
            errors.append(f"{split}: class distribution differs from expected counts")
        duplicate_paths = {
            path: count for path, count in row_path_counts[split].items() if count > 1
        }
        if duplicate_paths:
            errors.append(f"{split}: repeated image paths found ({len(duplicate_paths)})")
        filename_counts = Counter(
            PurePosixPath(sample.image_path).name for sample in samples
        )
        basename_reports[split] = {
            "distinct_filename_groups_reused": sum(
                count > 1 for count in filename_counts.values()
            ),
            "rows_with_a_reused_filename": sum(
                count for count in filename_counts.values() if count > 1
            ),
            "note": "Filename reuse alone does not establish duplicate image content.",
        }
        for sample in samples:
            image_path = (dataset_root / Path(*PurePosixPath(sample.image_path).parts)).resolve()
            if not image_path.is_relative_to(dataset_root):
                errors.append(f"{split}: path escapes dataset root: {sample.image_path}")
                continue
            resolved_paths[sample.image_path] = image_path
            if not image_path.is_file():
                missing_paths.append({
                    "split": split,
                    "source_row": sample.source_row,
                    "image_path": sample.image_path,
                })

    overlap_by_pair: dict[str, list[str]] = {}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        shared_paths = sorted(split_path_sets[left] & split_path_sets[right])
        overlap_by_pair[f"{left}__{right}"] = shared_paths
        if shared_paths:
            errors.append(f"{left}/{right}: {len(shared_paths)} image paths overlap")
    if missing_paths:
        errors.append(f"{len(missing_paths)} referenced images are missing locally")

    digest_paths: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    hashed_path_count = 0
    all_samples = [sample for samples in split_samples.values() for sample in samples]
    unique_paths = sorted({
        sample.image_path
        for sample in all_samples
        if (dataset_root / Path(*PurePosixPath(sample.image_path).parts)).is_file()
    })
    for index, relative_path in enumerate(unique_paths, start=1):
        image_path = resolved_paths[relative_path]
        digest = sha256_file(image_path)
        for split, paths in split_path_sets.items():
            if relative_path in paths:
                digest_paths[digest][split].add(relative_path)
        hashed_path_count += 1
        if index % 5_000 == 0 or index == len(unique_paths):
            print(f"Hashed {index:,}/{len(unique_paths):,} unique referenced images")

    exact_duplicate_groups: dict[str, dict[str, list[str]]] = {}
    cross_split_groups: dict[str, dict[str, list[str]]] = {}
    cross_split_pairs = Counter()
    cross_split_unique_paths_by_pair: dict[str, set[str]] = defaultdict(set)
    cross_split_paths_by_split: dict[str, set[str]] = defaultdict(set)
    within_split_groups = 0
    for digest, paths_by_split in digest_paths.items():
        nonempty = {
            split: sorted(paths)
            for split, paths in paths_by_split.items()
            if paths
        }
        total_distinct_paths = sum(len(paths) for paths in nonempty.values())
        if total_distinct_paths > 1:
            exact_duplicate_groups[digest] = nonempty
        if len(nonempty) == 1 and total_distinct_paths > 1:
            within_split_groups += 1
        if len(nonempty) > 1:
            cross_split_groups[digest] = nonempty
            involved_splits = sorted(nonempty)
            for i, left in enumerate(involved_splits):
                cross_split_paths_by_split[left].update(nonempty[left])
                for right in involved_splits[i + 1:]:
                    pair = f"{left}__{right}"
                    cross_split_pairs[pair] += 1
                    cross_split_unique_paths_by_pair[pair].update(nonempty[left])
                    cross_split_unique_paths_by_pair[pair].update(nonempty[right])

    if cross_split_groups:
        errors.append(
            f"{len(cross_split_groups)} byte-identical image groups cross splits"
        )
    image_audit = {
        "sha256_method": "SHA-256 of original image file bytes",
        "unique_image_paths_hashed": hashed_path_count,
        "different_path_exact_duplicate_groups_total": len(exact_duplicate_groups),
        "within_one_split_exact_duplicate_groups": within_split_groups,
        "cross_split_exact_duplicate_groups": len(cross_split_groups),
        "cross_split_duplicate_groups_by_split_pair": dict(cross_split_pairs),
        "unique_affected_paths_by_split_pair": {
            pair: len(paths)
            for pair, paths in sorted(cross_split_unique_paths_by_pair.items())
        },
        "unique_affected_paths_by_split": {
            split: len(paths)
            for split, paths in sorted(cross_split_paths_by_split.items())
        },
        "near_duplicates_checked": False,
        "near_duplicate_note": (
            "Exact hashing cannot establish whether visually similar images with "
            "different file bytes are near-duplicates."
        ),
    }
    audit_path = output_dir / "image_duplicate_audit.json"
    audit_path.write_text(
        json.dumps(image_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    duplicate_details_path = output_dir / "image_duplicate_groups.json"
    duplicate_details_path.write_text(
        json.dumps(cross_split_groups, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    image_audit_sha256 = sha256_file(audit_path)
    duplicate_details_sha256 = sha256_file(duplicate_details_path)

    path_duplicate_counts = {
        split: {
            "duplicate_path_groups": sum(count > 1 for count in counts.values()),
            "extra_duplicate_rows": sum(count - 1 for count in counts.values() if count > 1),
        }
        for split, counts in row_path_counts.items()
    }
    verification = {
        "schema_version": 1,
        "dataset_root_relative_to_repository": "dataset/NSL/NSL",
        "source_csv_sha256": source_checksums,
        "manifest_sha256": manifest_checksums,
        "manifest_rows": {
            split: len(samples) for split, samples in split_samples.items()
        },
        "class_distributions": class_distributions,
        "all_36_classes_present_in_each_split": all(
            set(distribution) == set(CLASSES)
            and all(distribution[label] == EXPECTED_PER_CLASS[split] for label in CLASSES)
            for split, distribution in class_distributions.items()
        ),
        "all_referenced_images_exist": not missing_paths,
        "missing_image_count": len(missing_paths),
        "missing_images_sample": missing_paths[:100],
        "duplicate_path_counts": path_duplicate_counts,
        "path_overlap_by_split_pair": {
            pair: {"count": len(paths), "sample": paths[:100]}
            for pair, paths in overlap_by_pair.items()
        },
        "duplicate_filename_statistics": basename_reports,
        "image_duplicate_audit": image_audit,
        "image_duplicate_audit_file": audit_path.name,
        "image_duplicate_audit_sha256": image_audit_sha256,
        "image_duplicate_group_details_file": duplicate_details_path.name,
        "image_duplicate_group_details_sha256": duplicate_details_sha256,
        "integrity_errors": errors,
        "full_training_allowed": not errors,
    }
    verification_path = output_dir / "verification.json"
    verification_path.write_text(
        json.dumps(verification, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(f"Portable manifests written to: {output_dir}")
    print(f"Verified rows: {verification['manifest_rows']}")
    print(f"Image hashes: {hashed_path_count:,}")
    print(f"Cross-split exact duplicate groups: {len(cross_split_groups)}")
    print(f"Verification: {'PASS' if not errors else 'BLOCKED'}")
    if errors:
        for error in errors:
            print(f"BLOCKER: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
