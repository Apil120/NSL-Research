# NSL baseline reproduction notes

## What is prepared

- `scripts/prepare_shared_splits.py` reads the teammate's three CSVs, extracts paths relative to `dataset/NSL/NSL`, preserves source row order and labels, and writes portable manifests under `outputs/shared_splits/`. It never writes to the original CSVs or images.
- Both model notebooks use those manifests: `notebooks/01_recreating_existing.ipynb` and `notebooks/02_resnet50_baseline.ipynb`.
- `scripts/nsl_data.py` provides the shared loader and original `[0, 1]` RGB resize/augmentation pipeline.
- `scripts/resnet50_baseline.py` contains a Keras-compatible ResNet50 and transfers the original Keras Applications checkpoint. `scripts/train_resnet50.py` provides smoke, epoch logging, checkpoint/resume, and final evaluation code.
- The previous seed-42 manifest and its audit remain under `outputs/mobilenetv2_baseline/`; they are not used by the new notebooks.
- AI-generated code and notebook changes are identified in this notes file and in code/module documentation. No images or source CSVs were modified.
- `utils.py:create_labels_csv()` is intentionally not called: it writes a CSV into the dataset tree and depends on the current working directory, whereas the supplied split CSVs must remain untouched.

## Duplicate-aware corrected split

`scripts/prepare_duplicate_aware_splits.py` enumerates the 54,000 local images in sorted relative-path order, hashes their original file bytes with SHA-256, and keeps each byte-identical hash group in only one split. It uses random seed 42 and independently assigns duplicate-aware groups inside each class toward the 70/15/15 target. The resulting portable manifests are stored only under `outputs/corrected_shared_splits/`; the previous teammate manifests and audits remain untouched under `outputs/shared_splits/`.

The corrected split contains 37,800 train, 8,100 validation, and 8,100 test rows: exactly 70%, 15%, and 15% of the dataset. It has complete 54,000-image coverage, no path overlap, no repeated manifest paths, all 36 valid labels in every split, and zero cross-split SHA-256 duplicate groups. Two seed-42 regenerations produced identical manifest and audit checksums. This pass is therefore suitable for model training integrity, while remaining subject to the separate limitation that exact hashing cannot detect near-duplicates.

The [split verification report](C:/Users/Acer/NSL-Research/outputs/corrected_shared_splits/verification.json) and [duplicate audit](C:/Users/Acer/NSL-Research/outputs/corrected_shared_splits/image_duplicate_audit.json) are reproducible evidence. The existing MobileNetV2 and ResNet50 loaders now default to these corrected manifests.

## Teammate split verification

The source CSV row assignments and order are retained in portable manifests. All 54,000 referenced images exist locally:

| Split | Images | Per-class count |
|---|---:|---:|
| Train | 37,800 | 1,050 |
| Validation | 8,100 | 225 |
| Test | 8,100 | 225 |

All 36 numeric classes are present in each split. There are no repeated paths within a split and no file paths overlap between splits. The reports `outputs/shared_splits/verification.json` and `image_duplicate_audit.json` contain source and manifest SHA-256 checksums, distributions, and integrity results.

### Exact-image leakage

All 54,000 unique paths were hashed from their original file bytes. The audit found:

- 296 different-path SHA-256 duplicate groups crossing splits.
- Train/test: 128 groups, 256 unique affected paths.
- Train/validation: 138 groups, 277 unique affected paths.
- Validation/test: 30 groups, 60 unique affected paths.
- Unique affected paths by split: train 267, validation 168, test 158.
- A further 372 exact-duplicate groups are contained within a single split.
- Many rows reuse basenames (for example `0.jpg` in different class folders); filename reuse alone is not image identity and is reported separately.
- Near-duplicates were not evaluated; exact hashes cannot determine whether different JPEG bytes depict the same image.

The source assignments and images are preserved. `verification.json` records `full_training_allowed: false`; both full-training paths stop before the first epoch. The earlier seed-42 split had 302 cross-split exact-duplicate groups and remains separate evidence.

### Proposed joint leakage-controlled comparison

Both collaborators should retain the original CSVs and their checksums, review the duplicate-group report together, and agree on a new **group-stratified** manifest set in which every exact-content group belongs to only one split. Stratify by class and, where feasible, background; record any unavoidable distribution deviation. Both MobileNetV2 and ResNet50—and both collaborators' implementations—must use the same newly agreed manifests and checksums. Do not silently edit or reassign this supplied split. A future result on the supplied manifests may be retained only as an explicitly leakage-affected diagnostic, not as the primary held-out generalization estimate.

## Model fidelity and framework details

### MobileNetV2

The existing verified alpha=0.5 implementation and pinned Keras ImageNet checkpoint are retained. The notebook keeps RGB 256x256 inputs, `[0, 1]` scaling, original training-only augmentation, the original dense/dropout head, Adam settings, batch size 32, 1,180 configured steps per epoch, and the original two 10-epoch phases. Training now creates a fresh randomly initialized classifier and reloads the original pretrained backbone; smoke-test-updated parameters are never used as a training start. Checkpoints include optimizer and RNG state, and resume requires matching pretrained-weight and manifest checksums.

Evaluation loss is accumulated as `batch_mean_loss * batch_size` and divided by total samples, including the final partial batch.

### ResNet50

The original notebook calls `tf.keras.applications.ResNet50(input_shape=(256,256,3), include_top=False, weights='imagenet')`, freezes it, and uses the same head, optimizer settings, 1,180 steps, and two 10-epoch phases. The source output reports 175 backbone layers; the legacy Keras checkpoint's saved layer 140 is `merge_13`, at the end of `conv4_x`. The PyTorch mapping therefore unfreezes only the final `conv5_x` stage, rather than copying index 140 into a PyTorch module list.

The checkpoint is the original Keras Applications no-top file at `https://github.com/fchollet/deep-learning-models/releases/download/v0.2/resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5` (MD5 `a268eb855778b3df3c7506639542a6af`, SHA-256 `751baea102ae63f0990607883ff819cfe18276d5116605673c5ff7e42e34e945`). Convolution biases, HWIO-to-OIHW conversion, Keras BatchNorm epsilon `1.001e-5`, and its moving variance are preserved. PyTorch BatchNorm momentum `0.01` corresponds to Keras `0.99` under the opposite update convention. PyTorch's parameter count excludes non-trainable BatchNorm running-statistic buffers, unlike Keras's summary; report both conventions when comparing totals.

### Framework differences

The Keras convolution kernels are stored HWIO and are transposed to PyTorch OIHW; the model uses NCHW tensors. ResNet50 is implemented directly rather than using torchvision's pretrained ResNet50 so the original Keras checkpoint, convolution biases, and stride placement on the first 1x1 bottleneck convolution are retained. The final Keras softmax is represented as raw logits and paired with `CrossEntropyLoss`, which combines log-softmax and sparse cross-entropy. Resize and augmentation operations use PyTorch kernels with the same target size, pixel scale, probabilities, ranges, and interpolation/fill intent, but TensorFlow and PyTorch random-number streams and image kernels are not bitwise equivalent. Likewise, the bounded shuffle preserves the 1,024-item buffer behavior but cannot reproduce TensorFlow's exact per-epoch ordering.

## Research-result distinctions

| Evidence | MobileNetV2 | ResNet50 |
|---|---:|---:|
| Paper/source final training accuracy | 90.45% | 88.78% |
| Paper/source final validation accuracy | 98.99% | 96.70% |
| Original saved classification-report accuracy | approximately 99% | approximately 97% |

The paper's 90.45% is **training accuracy**, not test accuracy. The original notebook's final epoch logs show these training/validation values. Its saved MobileNetV2 classification report is generated from `test_dataset`; the ResNet50 report cell uses `val_dataset`, so its approximately 97% report is validation evidence, not an independent held-out test result. None of these numbers is a measurement from this PyTorch reproduction. No full training or test-set evaluation has been performed here.

## Smoke-test results

The ResNet50 smoke test used batch size 32 on the RTX 3050 6GB. Both phases passed forward, finite-loss, backward-gradient, frozen-gradient, and optimizer-update checks; no epochs were run.

| Phase | Loss (smoke batch only) | Trainable parameters | Peak allocated CUDA memory |
|---|---:|---:|---:|
| Frozen backbone | 3.55379 | 562,084 | 671.5 MiB |
| Partial unfreeze | 3.49075 | 15,538,084 | 678.7 MiB |

These are implementation checks, not accuracy or reproduction results. The MobileNetV2 notebook contains its prior successful smoke output and reruns the smoke test using the teammate manifests by default.

## Dependencies and repository hygiene

The working environment is Python 3.12, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, CUDA 13.0, h5py 3.16.0, and the pinned notebook execution packages. `requirements.txt` pins the CUDA wheels and runtime dependencies. `.gitignore` excludes the local dataset, `.venv`, Python caches, and model/checkpoint files while leaving manifests and audit reports available. The dataset, environment, and cached pretrained weights are not added to Git.

## Commands

Run from the repository root in PowerShell.

Prepare manifests and rerun their audit:

```powershell
.\.venv\Scripts\python.exe .\scripts\prepare_shared_splits.py
```

Prepare or reproduce the duplicate-aware corrected manifests:

```powershell
.\.venv\Scripts\python.exe .\scripts\prepare_duplicate_aware_splits.py
```

The original script exits with status 2 after writing its reports because its 296 cross-split duplicates are a historical blocker; this is intentional. The duplicate-aware script exits successfully only when coverage and integrity pass. Both preserve the original CSV files and dataset images.

Run the ResNet50 smoke test only:

```powershell
.\.venv\Scripts\python.exe .\scripts\train_resnet50.py --smoke-only
```

Execute either notebook without full training (smoke tests only):

```powershell
$env:NSL_RUN_TRAINING = '0'
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=nsl --ExecutePreprocessor.timeout=1800 .\notebooks\01_recreating_existing.ipynb
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=nsl --ExecutePreprocessor.timeout=1800 .\notebooks\02_resnet50_baseline.ipynb
```

Only after the collaborators resolve leakage, regenerate the shared manifests, verify `full_training_allowed: true`, and review the new checksums, run one model at a time:

```powershell
# MobileNetV2 full training
$env:NSL_RUN_TRAINING = '1'
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=nsl --ExecutePreprocessor.timeout=0 .\notebooks\01_recreating_existing.ipynb
Remove-Item Env:\NSL_RUN_TRAINING

# Resume MobileNetV2 from its latest complete epoch
$env:NSL_RUN_TRAINING = '1'
$env:NSL_RESUME_CHECKPOINT = '.\outputs\mobilenetv2_baseline\checkpoints\latest.pt'
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=nsl --ExecutePreprocessor.timeout=0 .\notebooks\01_recreating_existing.ipynb
Remove-Item Env:\NSL_RUN_TRAINING
Remove-Item Env:\NSL_RESUME_CHECKPOINT

# ResNet50 full training, then resume if interrupted
.\.venv\Scripts\python.exe .\scripts\train_resnet50.py
.\.venv\Scripts\python.exe .\scripts\train_resnet50.py --resume .\outputs\resnet50_baseline\checkpoints\latest.pt
```

Do not run the MobileNetV2 and ResNet50 full-training commands simultaneously on the 6GB GPU.
