#!/usr/bin/env python
"""Smoke-test or train the ResNet50 baseline against shared NSL manifests."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import time
from itertools import islice
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from torch import nn
from tqdm import tqdm

if __package__:
    from .nsl_data import BATCH_SIZE, SEED, create_data_loaders
    from .resnet50_baseline import (
        RESNET50_WEIGHT_SHA256,
        RESNET50_WEIGHT_URL,
        ResNet50NSL,
        configure_resnet_training_phase,
        get_original_resnet50_weights,
        load_original_resnet50_weights,
    )
else:
    from nsl_data import BATCH_SIZE, SEED, create_data_loaders
    from resnet50_baseline import (
        RESNET50_WEIGHT_SHA256,
        RESNET50_WEIGHT_URL,
        ResNet50NSL,
        configure_resnet_training_phase,
        get_original_resnet50_weights,
        load_original_resnet50_weights,
    )


ORIGINAL_STEPS_PER_EPOCH = 1_180
NUM_EPOCHS_PER_PHASE = 10


def _seed_everything() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _load_pretrained_model(device: torch.device) -> tuple[ResNet50NSL, Path]:
    _seed_everything()
    model = ResNet50NSL().to(device)
    weights_path = get_original_resnet50_weights()
    loaded_layers, weight_sha256 = load_original_resnet50_weights(
        model.backbone, weights_path
    )
    if weight_sha256 != RESNET50_WEIGHT_SHA256 or loaded_layers != 106:
        raise RuntimeError("Original Keras ResNet50 weights were not fully transferred.")
    return model, weights_path


def run_cuda_smoke_test(repository_root: Path) -> list[dict[str, Any]]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the requested ResNet50 smoke test.")
    device = torch.device("cuda:0")
    loaders, _, _ = create_data_loaders(repository_root, batch_size=BATCH_SIZE)
    images, labels = next(iter(loaders["train"]))
    images, labels = images.to(device), labels.to(device)
    model, weights_path = _load_pretrained_model(device)
    criterion = nn.CrossEntropyLoss()
    results: list[dict[str, Any]] = []

    for phase in (1, 2):
        torch.cuda.reset_peak_memory_stats(device)
        configure_resnet_training_phase(model, phase)
        optimizer = torch.optim.Adam(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=0.005 if phase == 1 else 0.00001,
            betas=(0.9, 0.999),
            eps=1e-7,
        )
        if phase == 1:
            watched = model.head[0].weight
            frozen = model.backbone.conv1.weight
        else:
            watched = model.backbone.layer4[0].conv1.weight
            frozen = model.backbone.layer3[-1].conv3.weight
        before = watched.detach().clone()
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        if tuple(logits.shape) != (BATCH_SIZE, 36):
            raise AssertionError(f"Unexpected logits shape: {tuple(logits.shape)}")
        loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite phase {phase} loss: {loss.item()}")
        loss.backward()
        if watched.grad is None or not torch.isfinite(watched.grad).all():
            raise AssertionError(f"Missing/non-finite phase {phase} trainable gradient")
        if frozen.grad is not None:
            raise AssertionError(f"Frozen phase {phase} parameter received a gradient")
        optimizer.step()
        torch.cuda.synchronize(device)
        if torch.equal(before, watched.detach()):
            raise AssertionError(f"Phase {phase} optimizer did not update its parameter")
        results.append({
            "phase": phase,
            "batch_size": int(labels.size(0)),
            "logits_shape": list(logits.shape),
            "finite_loss": float(loss.detach().item()),
            "optimizer_updated_expected_parameter": True,
            "trainable_parameter_count": sum(
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
            ),
            "peak_cuda_memory_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
            "weight_file_sha256": RESNET50_WEIGHT_SHA256,
        })
        torch.cuda.empty_cache()
    print("Verified checkpoint:", weights_path)
    print("CUDA device:", torch.cuda.get_device_name(device))
    for result in results:
        print(result)
    print("Both one-batch ResNet50 smoke phases passed; no epochs were run.")
    return results


def _evaluate(
    model: ResNet50NSL,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    criterion: nn.Module,
) -> dict[str, Any]:
    model.eval()
    loss_sum = 0.0
    samples = 0
    true_labels: list[int] = []
    predicted_labels: list[int] = []
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss_sum += criterion(logits, labels).item() * labels.size(0)
            samples += labels.size(0)
            true_labels.extend(labels.cpu().tolist())
            predicted_labels.extend(logits.argmax(dim=1).cpu().tolist())
    if samples == 0:
        raise RuntimeError("Evaluation loader yielded no samples.")
    return {
        "loss": loss_sum / samples,
        "accuracy": accuracy_score(true_labels, predicted_labels),
        "classification_report": classification_report(
            true_labels,
            predicted_labels,
            labels=list(range(36)),
            target_names=[str(label) for label in range(36)],
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            true_labels, predicted_labels, labels=list(range(36))
        ),
        "true_labels": true_labels,
        "predicted_labels": predicted_labels,
    }


def _save_checkpoint(
    path: Path,
    model: ResNet50NSL,
    optimizer: torch.optim.Optimizer,
    phase: int,
    phase_epoch: int,
    global_epoch: int,
    history: list[dict[str, Any]],
    elapsed_seconds: float,
    sampler_epoch: int,
    manifest_sha256: dict[str, str],
) -> None:
    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "phase": phase,
        "phase_epoch": phase_epoch,
        "global_epoch": global_epoch,
        "history": history,
        "elapsed_seconds": elapsed_seconds,
        "sampler_epoch": sampler_epoch,
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all(),
        "weight_sha256": RESNET50_WEIGHT_SHA256,
        "manifest_sha256": manifest_sha256,
    }
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(state, temporary)
    temporary.replace(path)


def run_full_training(
    repository_root: Path,
    resume_checkpoint: Path | None = None,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the ResNet50 training run.")
    loaders, verification, sampler = create_data_loaders(repository_root)
    if not verification.get("full_training_allowed", False):
        raise RuntimeError(
            "Full training is blocked by split-integrity findings: "
            + "; ".join(verification.get("integrity_errors", []))
            + ". Preserve the source CSVs and images; resolve the leakage before training."
        )

    device = torch.device("cuda:0")
    model, weights_path = _load_pretrained_model(device)
    output_dir = repository_root / "outputs" / "resnet50_baseline"
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    elapsed_before_resume = 0.0
    resume_state: dict[str, Any] | None = None
    if resume_checkpoint is not None:
        if not resume_checkpoint.is_file():
            raise FileNotFoundError(f"Resume checkpoint does not exist: {resume_checkpoint}")
        resume_state = torch.load(
            resume_checkpoint, map_location=device, weights_only=False
        )
        if resume_state.get("weight_sha256") != RESNET50_WEIGHT_SHA256:
            raise ValueError("Resume checkpoint uses a different pretrained backbone.")
        if resume_state.get("manifest_sha256") != verification["manifest_sha256"]:
            raise ValueError("Resume checkpoint uses different shared split manifests.")
        model.load_state_dict(resume_state["model_state_dict"])
        history = resume_state["history"]
        elapsed_before_resume = float(resume_state["elapsed_seconds"])
        sampler.epoch = int(resume_state["sampler_epoch"])
        random.setstate(resume_state["python_rng_state"])
        np.random.set_state(resume_state["numpy_rng_state"])
        torch.set_rng_state(resume_state["torch_rng_state"].cpu())
        torch.cuda.set_rng_state_all(resume_state["cuda_rng_state"])

    criterion = nn.CrossEntropyLoss()
    started = time.perf_counter()
    start_phase = int(resume_state["phase"]) if resume_state else 1
    resume_phase_epoch = int(resume_state["phase_epoch"]) if resume_state else 0
    for phase, learning_rate in ((1, 0.005), (2, 0.00001)):
        if phase < start_phase:
            continue
        configure_resnet_training_phase(model, phase)
        optimizer = torch.optim.Adam(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=learning_rate,
            betas=(0.9, 0.999),
            eps=1e-7,
        )
        if resume_state and phase == start_phase and resume_phase_epoch < NUM_EPOCHS_PER_PHASE:
            optimizer.load_state_dict(resume_state["optimizer_state_dict"])
        first_epoch = resume_phase_epoch + 1 if phase == start_phase else 1
        for phase_epoch in range(first_epoch, NUM_EPOCHS_PER_PHASE + 1):
            epoch_started = time.perf_counter()
            model.train()
            if phase == 1:
                model.backbone.eval()
            else:
                for module in model.backbone.modules():
                    if isinstance(module, nn.BatchNorm2d) and not any(
                        parameter.requires_grad for parameter in module.parameters()
                    ):
                        module.eval()
            total_loss = 0.0
            total_correct = 0
            total_seen = 0
            for step, (images, labels) in enumerate(tqdm(
                islice(loaders["train"], ORIGINAL_STEPS_PER_EPOCH),
                desc=f"Phase {phase} epoch {phase_epoch}/10",
                total=min(len(loaders["train"]), ORIGINAL_STEPS_PER_EPOCH),
            )):
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                batch_samples = labels.size(0)
                total_loss += loss.item() * batch_samples
                total_correct += (logits.argmax(dim=1) == labels).sum().item()
                total_seen += batch_samples
            if total_seen == 0:
                raise RuntimeError("Training loader yielded no batches.")
            validation = _evaluate(model, loaders["validation"], device, criterion)
            global_epoch = len(history) + 1
            entry = {
                "phase": phase,
                "phase_epoch": phase_epoch,
                "epoch": global_epoch,
                "train_loss": total_loss / total_seen,
                "train_accuracy": total_correct / total_seen,
                "train_samples": total_seen,
                "validation_loss": validation["loss"],
                "validation_accuracy": validation["accuracy"],
                "validation_samples": len(validation["true_labels"]),
                "epoch_duration_seconds": time.perf_counter() - epoch_started,
            }
            history.append(entry)
            print(json.dumps(entry), flush=True)

            model_checkpoint = checkpoint_dir / f"epoch_{global_epoch:02d}_model.pt"
            torch.save(model.state_dict(), model_checkpoint)
            elapsed = elapsed_before_resume + time.perf_counter() - started
            _save_checkpoint(
                checkpoint_dir / "latest.pt",
                model,
                optimizer,
                phase,
                phase_epoch,
                global_epoch,
                history,
                elapsed,
                sampler.epoch,
                verification["manifest_sha256"],
            )
            (output_dir / "history.json").write_text(
                json.dumps(history, indent=2) + "\n", encoding="utf-8"
            )
            with (output_dir / "history.csv").open(
                "w", encoding="utf-8", newline=""
            ) as stream:
                writer = csv.DictWriter(stream, fieldnames=list(history[0]))
                writer.writeheader()
                writer.writerows(history)

    configure_resnet_training_phase(model, phase=1)
    phase1_trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    configure_resnet_training_phase(model, phase=2)
    phase2_trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    model.eval()
    test_metrics = _evaluate(model, loaders["test"], device, criterion)
    report = test_metrics["classification_report"]
    test_metrics.pop("true_labels")
    test_metrics.pop("predicted_labels")
    confusion = test_metrics.pop("confusion_matrix")
    np.savetxt(output_dir / "test_confusion_matrix.csv", confusion, delimiter=",", fmt="%d")
    (output_dir / "test_metrics.json").write_text(
        json.dumps(test_metrics, indent=2) + "\n", encoding="utf-8"
    )
    total_duration = elapsed_before_resume + time.perf_counter() - started
    (output_dir / "experiment.json").write_text(
        json.dumps(
            {
                "model": "ResNet50",
                "pretrained_weights_url": RESNET50_WEIGHT_URL,
                "pretrained_weights_sha256": RESNET50_WEIGHT_SHA256,
                "trainable_parameter_count_phase1": phase1_trainable_parameters,
                "trainable_parameter_count_phase2": phase2_trainable_parameters,
                "parameter_count_excluding_batch_norm_buffers": sum(
                    parameter.numel() for parameter in model.parameters()
                ),
                "parameter_count_including_batch_norm_buffers": sum(
                    parameter.numel() for parameter in model.parameters()
                ) + sum(
                    buffer.numel()
                    for name, buffer in model.named_buffers()
                    if name.endswith(("running_mean", "running_var"))
                ),
                "training_duration_seconds": total_duration,
                "environment": {
                    "python": platform.python_version(),
                    "pytorch": torch.__version__,
                    "cuda": torch.version.cuda,
                    "gpu": torch.cuda.get_device_name(device),
                },
                "configuration": {
                    "image_size": [256, 256],
                    "pixel_range": [0.0, 1.0],
                    "batch_size": BATCH_SIZE,
                    "steps_per_epoch": ORIGINAL_STEPS_PER_EPOCH,
                    "epochs_per_phase": NUM_EPOCHS_PER_PHASE,
                    "phase_learning_rates": {"1": 0.005, "2": 0.00001},
                    "phase2_unfrozen_stage": "conv5_x / layer4",
                    "shared_manifest_sha256": verification["manifest_sha256"],
                },
                "test": {
                    "accuracy": test_metrics["accuracy"],
                    "loss": test_metrics["loss"],
                    "macro_avg": report["macro avg"],
                    "weighted_avg": report["weighted avg"],
                    "per_class": {
                        str(label): report[str(label)] for label in range(36)
                    },
                },
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = [entry["epoch"] for entry in history]
    axes[0].plot(epochs, [entry["train_loss"] for entry in history], label="train")
    axes[0].plot(epochs, [entry["validation_loss"] for entry in history], label="validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[0].legend()
    axes[1].plot(epochs, [entry["train_accuracy"] for entry in history], label="train")
    axes[1].plot(epochs, [entry["validation_accuracy"] for entry in history], label="validation")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output_dir / "training_curves.png", dpi=160)
    plt.close(figure)
    print(f"Final test accuracy: {test_metrics['accuracy']:.6f}")
    print(f"Training duration: {total_duration:.1f} seconds")
    return test_metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    repository_root = Path(__file__).resolve().parents[1]
    if args.smoke_only:
        run_cuda_smoke_test(repository_root)
    else:
        run_full_training(repository_root, resume_checkpoint=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
