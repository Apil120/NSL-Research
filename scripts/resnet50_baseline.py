"""Keras-compatible ResNet50 baseline with original ImageNet weights."""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


RESNET50_WEIGHT_URL = (
    "https://github.com/fchollet/deep-learning-models/releases/download/v0.2/"
    "resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5"
)
RESNET50_WEIGHT_MD5 = "a268eb855778b3df3c7506639542a6af"
RESNET50_WEIGHT_SHA256 = (
    "751baea102ae63f0990607883ff819cfe18276d5116605673c5ff7e42e34e945"
)
RESNET50_WEIGHT_SIZE = 94_653_016
KERAS_LAYER_COUNT = 175
KERAS_FINE_TUNE_START = 140
KERAS_FINE_TUNE_START_LAYER = "merge_13"
NUM_CLASSES = 36


def _file_digest(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_original_resnet50_weights(cache_dir: Path | None = None) -> Path:
    """Fetch and verify the exact Keras Applications ResNet50 no-top checkpoint."""
    cache_dir = cache_dir or (
        Path.home() / ".cache" / "nsl-research" / "weights"
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_dir / Path(RESNET50_WEIGHT_URL).name
    if not destination.exists():
        temporary = destination.with_suffix(destination.suffix + ".partial")
        try:
            with urllib.request.urlopen(RESNET50_WEIGHT_URL, timeout=120) as response:
                with temporary.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
            _validate_weight_file(temporary)
            temporary.replace(destination)
        finally:
            if temporary.exists():
                temporary.unlink()
    _validate_weight_file(destination)
    return destination


def _validate_weight_file(path: Path) -> None:
    if path.stat().st_size != RESNET50_WEIGHT_SIZE:
        raise ValueError(
            f"Unexpected ResNet50 checkpoint size: {path.stat().st_size}"
        )
    md5 = _file_digest(path, "md5")
    if md5 != RESNET50_WEIGHT_MD5:
        raise ValueError(f"ResNet50 checkpoint MD5 mismatch: {md5}")
    sha256 = _file_digest(path, "sha256")
    if sha256 != RESNET50_WEIGHT_SHA256:
        raise ValueError(f"ResNet50 checkpoint SHA-256 mismatch: {sha256}")


class ResNetBottleneck(nn.Module):
    expansion = 4

    def __init__(
        self,
        in_channels: int,
        filters: int,
        stride: int,
        projection: bool,
    ) -> None:
        super().__init__()
        out_channels = filters * self.expansion
        self.conv1 = nn.Conv2d(
            in_channels, filters, kernel_size=1, stride=stride, bias=True
        )
        self.bn1 = nn.BatchNorm2d(
            filters, eps=1.001e-5, momentum=0.01
        )
        self.conv2 = nn.Conv2d(
            filters, filters, kernel_size=3, padding=1, bias=True
        )
        self.bn2 = nn.BatchNorm2d(
            filters, eps=1.001e-5, momentum=0.01
        )
        self.conv3 = nn.Conv2d(
            filters, out_channels, kernel_size=1, bias=True
        )
        self.bn3 = nn.BatchNorm2d(
            out_channels, eps=1.001e-5, momentum=0.01
        )
        self.projection = None
        if projection:
            self.projection = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=True,
                ),
                nn.BatchNorm2d(
                    out_channels, eps=1.001e-5, momentum=0.01
                ),
            )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        shortcut = inputs
        if self.projection is not None:
            shortcut = self.projection(inputs)
        outputs = F.relu(self.bn1(self.conv1(inputs)), inplace=False)
        outputs = F.relu(self.bn2(self.conv2(outputs)), inplace=False)
        outputs = self.bn3(self.conv3(outputs))
        return F.relu(outputs + shortcut, inplace=False)


class ResNet50Backbone(nn.Module):
    """ResNet50 v1 stem and bottlenecks matching Keras Applications."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            3, 64, kernel_size=7, stride=2, padding=3, bias=True
        )
        self.bn_conv1 = nn.BatchNorm2d(
            64, eps=1.001e-5, momentum=0.01
        )
        self.layer1 = self._make_layer(64, 3, stride=1, in_channels=64)
        self.layer2 = self._make_layer(128, 4, stride=2, in_channels=256)
        self.layer3 = self._make_layer(256, 6, stride=2, in_channels=512)
        self.layer4 = self._make_layer(512, 3, stride=2, in_channels=1024)
        self.out_channels = 2048

    @staticmethod
    def _make_layer(
        filters: int,
        block_count: int,
        stride: int,
        in_channels: int,
    ) -> nn.Sequential:
        blocks = [
            ResNetBottleneck(
                in_channels, filters, stride=stride, projection=True
            )
        ]
        out_channels = filters * ResNetBottleneck.expansion
        blocks.extend(
            ResNetBottleneck(
                out_channels, filters, stride=1, projection=False
            )
            for _ in range(block_count - 1)
        )
        return nn.Sequential(*blocks)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = F.relu(self.bn_conv1(self.conv1(inputs)), inplace=False)
        outputs = F.max_pool2d(outputs, kernel_size=3, stride=2, padding=1)
        outputs = self.layer1(outputs)
        outputs = self.layer2(outputs)
        outputs = self.layer3(outputs)
        outputs = self.layer4(outputs)
        return F.adaptive_avg_pool2d(outputs, output_size=1).flatten(1)


class ResNet50NSL(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.backbone = ResNet50Backbone()
        self.head = nn.Sequential(
            nn.Linear(self.backbone.out_channels, 256),
            nn.ReLU(inplace=False),
            nn.Dropout(p=0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=False),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(inputs))


def _layer_arrays(weights_file: h5py.File, layer_name: str) -> dict[str, np.ndarray]:
    if layer_name not in weights_file:
        raise KeyError(f"Checkpoint has no layer {layer_name!r}")
    arrays: dict[str, np.ndarray] = {}

    def collect(relative_name: str, item: h5py.Dataset | h5py.Group) -> None:
        if isinstance(item, h5py.Dataset):
            arrays[relative_name.rsplit("/", 1)[-1].split(":", 1)[0]] = np.asarray(item)

    weights_file[layer_name].visititems(collect)
    return arrays


def _copy_conv(
    weights_file: h5py.File,
    keras_name: str,
    conv: nn.Conv2d,
) -> None:
    arrays = _layer_arrays(weights_file, keras_name)
    kernel_key = next((key for key in arrays if key.endswith("_W_1")), None)
    bias_key = next((key for key in arrays if key.endswith("_b_1")), None)
    if kernel_key is None or bias_key is None:
        raise KeyError(f"{keras_name}: expected Keras convolution kernel and bias")
    kernel = np.transpose(arrays[kernel_key], (3, 2, 0, 1))
    values = (
        (conv.weight, kernel, "kernel"),
        (conv.bias, arrays[bias_key], "bias"),
    )
    with torch.no_grad():
        for destination, source, name in values:
            if destination is None:
                raise ValueError(f"{keras_name}: missing PyTorch {name} parameter")
            tensor = torch.from_numpy(np.ascontiguousarray(source)).to(
                dtype=destination.dtype
            )
            if tensor.shape != destination.shape:
                raise ValueError(
                    f"{keras_name}/{name}: Keras {tuple(tensor.shape)} != "
                    f"PyTorch {tuple(destination.shape)}"
                )
            destination.copy_(tensor)


def _copy_batch_norm(
    weights_file: h5py.File,
    keras_name: str,
    batch_norm: nn.BatchNorm2d,
) -> None:
    arrays = _layer_arrays(weights_file, keras_name)
    prefix = keras_name + "_"
    values = (
        (batch_norm.weight, arrays.get(prefix + "gamma_1"), "gamma"),
        (batch_norm.bias, arrays.get(prefix + "beta_1"), "beta"),
        (batch_norm.running_mean, arrays.get(prefix + "running_mean_1"), "mean"),
        (batch_norm.running_var, arrays.get(prefix + "running_std_1"), "variance"),
    )
    with torch.no_grad():
        for destination, source, name in values:
            if source is None or destination is None:
                raise KeyError(f"{keras_name}: missing BatchNorm {name}")
            tensor = torch.from_numpy(np.ascontiguousarray(source)).to(
                dtype=destination.dtype
            )
            if tensor.shape != destination.shape:
                raise ValueError(
                    f"{keras_name}/{name}: Keras {tuple(tensor.shape)} != "
                    f"PyTorch {tuple(destination.shape)}"
                )
            destination.copy_(tensor)


def _load_block_weights(
    weights_file: h5py.File,
    block: ResNetBottleneck,
    stage: int,
    letter: str,
) -> int:
    keras_block = f"{stage}{letter}"
    loaded = 0
    for branch, conv, batch_norm in (
        ("2a", block.conv1, block.bn1),
        ("2b", block.conv2, block.bn2),
        ("2c", block.conv3, block.bn3),
    ):
        _copy_conv(weights_file, f"res{keras_block}_branch{branch}", conv)
        _copy_batch_norm(weights_file, f"bn{keras_block}_branch{branch}", batch_norm)
        loaded += 2
    if block.projection is not None:
        _copy_conv(
            weights_file, f"res{keras_block}_branch1", block.projection[0]
        )
        _copy_batch_norm(
            weights_file, f"bn{keras_block}_branch1", block.projection[1]
        )
        loaded += 2
    return loaded


def load_original_resnet50_weights(
    backbone: ResNet50Backbone,
    weight_path: Path,
) -> tuple[int, str]:
    """Transfer every weighted layer from the pinned Keras no-top checkpoint."""
    _validate_weight_file(weight_path)
    loaded_layers = 0
    with h5py.File(weight_path, "r") as weights_file:
        layer_names = [
            value.decode() if isinstance(value, bytes) else str(value)
            for value in weights_file.attrs["layer_names"]
        ]
        if len(layer_names) != KERAS_LAYER_COUNT:
            raise ValueError(
                f"Expected {KERAS_LAYER_COUNT} Keras layers, found {len(layer_names)}"
            )
        if layer_names[KERAS_FINE_TUNE_START] != KERAS_FINE_TUNE_START_LAYER:
            raise ValueError(
                f"Unexpected layer-{KERAS_FINE_TUNE_START} mapping: "
                f"{layer_names[KERAS_FINE_TUNE_START]!r}"
            )
        _copy_conv(weights_file, "conv1", backbone.conv1)
        _copy_batch_norm(weights_file, "bn_conv1", backbone.bn_conv1)
        loaded_layers += 2
        for stage, layers in (
            (2, backbone.layer1),
            (3, backbone.layer2),
            (4, backbone.layer3),
            (5, backbone.layer4),
        ):
            for block_index, block in enumerate(layers):
                letter = chr(ord("a") + block_index)
                loaded_layers += _load_block_weights(
                    weights_file, block, stage, letter
                )
    if loaded_layers != 106:
        raise AssertionError(f"Expected 106 weighted layers, loaded {loaded_layers}")
    return loaded_layers, RESNET50_WEIGHT_SHA256


def configure_resnet_training_phase(model: ResNet50NSL, phase: int) -> list[str]:
    if phase not in (1, 2):
        raise ValueError(f"phase must be 1 or 2, got {phase}")
    for parameter in model.backbone.parameters():
        parameter.requires_grad = False
    for parameter in model.head.parameters():
        parameter.requires_grad = True
    if phase == 2:
        for parameter in model.backbone.layer4.parameters():
            parameter.requires_grad = True

    model.train()
    if phase == 1:
        model.backbone.eval()
    else:
        for module in model.backbone.modules():
            if isinstance(module, nn.BatchNorm2d) and not any(
                parameter.requires_grad for parameter in module.parameters()
            ):
                module.eval()
    return [
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
