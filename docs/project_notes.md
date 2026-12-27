# Project notes - LightCDC controlled reproduction

## Scope

Reproduce LightCDC (Islam et al., EAAI 2025) on the CDC dataset as the **baseline**
(no training-time augmentation), then test whether a **targeted corruption-aware
training-time augmentation** (blur, low-light, synthetic fog) improves accuracy and
macro-F1 on fixed corrupted test sets without hurting clean accuracy.

Primary metrics (proposal section 5): accuracy and macro-F1, reported separately on the
clean test set and on each corrupted test set.

## Reference materials

- Proposal: `docs/LightCDC_proposal.pdf`
- Paper (authors' hosted PDF): `docs/LightCDC_paper.pdf`
  - Title: "Resource constraint crop damage classification using depth channel shuffling"
  - DOI: 10.1016/j.engappai.2025.110117, EAAI vol. 144, art. 110117, 2025
- Authors' code: `LightCDC_EAAI_2025/` (cloned from https://github.com/tanvirnwu/LightCDC_EAAI_2025,
  commit `e015b475cb88d390363794f8ce54751c0d8874d3`, 2025-04-05 "Update lightCDC.py"). Cloned as a
  snapshot for the project repo (its nested `.git` directory was removed; the commit hash above
  identifies the exact upstream revision). Its contents are unmodified; the experiment code lives
  in the `lightcdc/` package at the project root.
- Dataset: Kaggle `tanvirnwu/crop-damage-classification-dataset-cdc-dataset`
  (https://www.kaggle.com/datasets/tanvirnwu/crop-damage-classification-dataset-cdc-dataset, MIT license)
  - 23,000 RGB images; 11,000 damaged / 12,000 non-damaged
  - Raw images do NOT have a single 256x256 resolution (observed source sizes include 640x480,
    320x240, 3264x2448, etc.; verified over the archive). The authors' DataLoader runs
    `Resize((256, 256))` for train/val/test, which produces the 256x256 model input described in
    the proposal.
  - 21,000 train (folder `data/train/{damaged,non_damaged}`) + 2,000 test (`data/test/{damaged,non_damaged}`)
  - Stored locally in `data/` (gitignored). Kaggle archive: 5,859,186,244 bytes;
    uncompressed 23,000 files, 5.87 GB. The archive was stream-extracted with a remote-zip reader
    because local free space could not hold both the zip and the extracted images.
  - Extraction verified (`python -m lightcdc.verify_data`): train 21,000 = 10,000 damaged /
    11,000 non_damaged (1,000 images in test per class -> 11,000/12,000 overall, matching the
    paper); test 2,000 = 1,000 damaged / 1,000 non_damaged; all 23,000 RGB and readable.
    Source resolutions: 39 distinct in train (most common 640x480: 13,308; 320x240: 3,934;
    3264x2448: 1,074; 3952x1872: 896; ...) and 25 distinct in test.
  - Split recorded in `splits/train_val_split.json` (`python -m lightcdc.make_manifest`, seed 42):
    train 16,800 (7,993 damaged / 8,807 non_damaged), val 4,200 (2,007 / 2,193), test 2,000
    (1,000 / 1,000).

## Environment

See `docs/environment.txt`. GPU venv: `D:\bev-local\venv-gpu` (Python 3.10.19,
torch 2.11.0+cu128, torchvision 0.26.0+cu128). Added `torchinfo==1.8.0` and `seaborn==0.13.2`
(missing deps of the authors' code) with `uv pip install`. ShuffleNetV2 x0.5 ImageNet weights
pre-cached for torchvision.

### Runtime resized-image cache (`data_256/`)

Source images vary from 320x240 up to 4160x3120; decoding + `Resize((256,256))` on the fly every
epoch is CPU-bound and made an epoch take several minutes. `python -m lightcdc.build_resized_cache`
creates `data_256/{train,test}/{damaged,non_damaged}/<stem>.webp` (lossless WebP, exact pixels,
~2.05 GB) storing `transforms.Resize((256,256))(PIL image converted to RGB)` - the exact output of
the authors' preprocessing. Configs therefore point at `data_256/train` and `data_256/test`; the
raw Kaggle files stay untouched in `data/`. `python -m lightcdc.verify_cache` confirms the cache is
equivalent to the on-the-fly path: identical ImageFolder order/class mapping, identical train/val
split indices for seed 42, and bit-identical tensors on sampled images for clean/corrupted eval
transforms and for the baseline/proposed train transforms (with matched seed). `data_256/` is
gitignored; rebuild it with `python -m lightcdc.build_resized_cache` (4 workers, ~30 min).

Runs were launched with `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` to
prevent PyTorch CPU thread spin from saturating all cores when both trainings run in parallel;
this only affects CPU runtime parallelism and not the numerical results.

## Locked experiment protocol (baseline vs proposed)

Both configurations live in `configs/baseline.json` and `configs/proposed.json` and are identical
except for `run_name` and `augmentation`.

| Item | Value (identical in both runs) |
|---|---|
| Model | LightCDC = torchvision `shufflenet_v2_x0_5` initialized with ImageNet `IMAGENET1K_V1`; backbone frozen; fc replaced by Sequential(Linear(1024,512), ReLU, Dropout(0.5), Linear(512,512), ReLU, BatchNorm1d(512), Linear(512,2)) |
| Params | 1,131,298 total; 789,506 trainable (matches paper Table 3 exactly) |
| Data | `data/train` (21,000) split 80/20 with `random_split` + `torch.Generator().manual_seed(42)` -> 16,800 train / 4,200 val; `data/test` (2,000) held out; experiments read the bit-identical `data_256/` cache (see above) |
| Preprocessing | `Resize((256,256))`, `ToTensor`, `Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])` |
| Loss | `CrossEntropyLoss` on 2 logits |
| Optimizer | Adam, lr=0.001, weight_decay=0 |
| Batch size | 64 |
| Epoch limit | 50 |
| Early stopping | monitor `val_loss`, min_delta=0.0001, patience=10 (stop when counter > 10) |
| Scheduler | none |
| Seed | 42 (model init, augmentation RNG, DataLoader shuffle generator); split seed 42 |
| Eval batch size | 64, num_workers=0 |

### Baseline augmentation: none (authors' released `train_transforms` has all random augs commented out).

### Proposed augmentation (training images only; validation/test transforms stay clean)

Applied after `Resize`, before `ToTensor`, in this order, each independently applied with p=0.3
per image (so one image can receive several):
- blur: `GaussianBlur(kernel_size=5, sigma~U(0.5, 1.5))`, p=0.3
- low light: brightness factor ~U(0.4, 0.7) (multiplicative via `adjust_brightness`), p=0.3
- synthetic fog: blend with color (0.85, 0.85, 0.85) using alpha ~U(0.2, 0.5), p=0.3

### Fixed corrupted test sets (deterministic, severity = "moderate")

Order in the eval pipeline: `Resize((256,256))` -> corruption -> `ToTensor` -> `Normalize`.
Corruption is applied in the 256x256 model-input space (not at the variable source resolution),
so the severity is consistent across images. All three corruptions are deterministic (no randomness),
so the corrupted test set for a condition is identical across runs and models:
- `blur`: Gaussian blur, kernel_size=5, sigma=1.5
- `low_light`: brightness factor 0.4
- `fog`: alpha blend 0.45 toward color (0.85, 0.85, 0.85) (i.e. 127.5/255 gray-white veil)

### Metrics and outputs

`lightcdc/evaluate.py` writes into `runs/<run_name>/`:
- `evaluation.json` (accuracy, macro-F1, weighted-F1, macro precision/recall, per-class metrics,
  confusion matrix, class order, n_samples per condition)
- `evaluation.csv` (one row per condition: clean, blur, low_light, fog)
- `predictions_<condition>.csv` (per-image label/prediction/probabilities for error analysis)

Training writes `config_used.json`, `train.log`, `history.json`, `best_model.pth` (selected by
lowest validation loss, same criterion as the authors' engine).

## Differences between the released authors' code and the paper (to explain any gap vs 89.44%)

1. **Transfer learning.** The paper's headline 89.44% is the "without transfer learning" row
   (Table 10); the paper reports 88.65% for "with transfer learning". The released code always
   loads ImageNet `shufflenet_v2_x0_5` weights and freezes the backbone, i.e. the transfer-learning
   setup. Per the proposal, the baseline follows the released code, so its expected ceiling is
   closer to the TL number; the comparison against 89.44% must account for this. (A future optional
   variant could train the backbone from scratch to match the 89.44% row.)
2. **Epochs/patience/lr.** Paper Algorithm 1 says 100 epochs, lr 0.001, early stopping patience 15.
   Released `config/configs.py` sets `num_epochs = 50`, the engine default is patience 10, and
   `configs.learning_rate = 0.1` is unused (train.py falls back to `1e-3`). Baseline follows the
   released code (50 epochs, patience 10, lr 0.001).
3. **Architecture description.** Paper text mentions EMish activations and a sigmoid output. The
   released model uses unmodified torchvision ShuffleNetV2 blocks (ReLU) with two logits trained by
   CrossEntropyLoss. Parameter counts match Table 3 exactly (1,131,298 / 789,506).
4. **Authors' hard-coded paths.** `engines/train_model.py` and `utils/save_config.py` save to
   `F:\Research\CDC5k\Storage\...`. Our implementation writes under `runs/<run_name>/`.
5. **Seeding bug in authors' code.** `train.py` builds the model (random fc init) before
   `engines.train_model` calls `torch.manual_seed(42)`, so fc initialization is not reproducible.
   We seed before model construction. To keep baseline and proposed runs on the same sample order
   while allowing independent augmentation randomness, DataLoader shuffle uses its own
   `torch.Generator().manual_seed(42)`. cudnn deterministic=True, benchmark=False.
6. **Authors' evaluation metric.** `utils/inference.py` reports weighted precision/recall/F1; the
   proposal requires macro-F1. We report both (plus accuracy) and do not reuse the authors' plot
   script.
7. **Authors' augmentation** was a general policy (the proposal cites 89.44 -> 87.80); the
   baseline here is explicitly no-augmentation, matching the proposal's baseline definition.

## Run instructions and recorded results (run 2026-12-27)

From `C:\software\issat-projects\smart-agriculture` with the GPU venv:

```powershell
$py = "D:\bev-local\venv-gpu\Scripts\python.exe"
& $py -m lightcdc.verify_data          # checked data/ (raw) and data_256/ (cache)
& $py -m lightcdc.build_resized_cache  # builds data_256/ from data/
& $py -m lightcdc.verify_cache         # bit-exact equivalence check: PASS
& $py -m lightcdc.make_manifest        # wrote splits/train_val_split.json
$env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"; $env:OPENBLAS_NUM_THREADS="1"
& $py -m lightcdc.train --config configs/baseline.json
& $py -m lightcdc.train --config configs/proposed.json
& $py -m lightcdc.evaluate --config configs/baseline.json --checkpoint runs/baseline/best_model.pth
& $py -m lightcdc.evaluate --config configs/proposed.json --checkpoint runs/proposed/best_model.pth
```

Training was run with baseline and proposed training in parallel (shared GPU; both read the same
cached images; identical config except augmentation):

- Baseline: early stopping at epoch 30 (best epoch 19, best val loss 0.3177), 2636.8 s.
- Proposed: early stopping at epoch 41 (best epoch 30, best val loss 0.3117), 4621.2 s.

Test set results (n = 2,000 per condition):

| Condition | Baseline acc | Baseline macro-F1 | Proposed acc | Proposed macro-F1 | Delta acc | Delta macro-F1 |
|---|---|---|---|---|---|---|
| clean | 87.25 | 87.25 | 89.25 | 89.25 | +2.00 | +2.00 |
| blur | 85.05 | 85.01 | 88.25 | 88.25 | +3.20 | +3.24 |
| low_light | 73.80 | 72.24 | 87.75 | 87.75 | +13.95 | +15.51 |
| fog | 82.20 | 82.00 | 87.85 | 87.85 | +5.65 | +5.85 |

Raw outputs are in `runs/baseline/` and `runs/proposed/` (`evaluation.json`, `evaluation.csv`,
`predictions_<condition>.csv`, `history.json`, `train.log`, `config_used.json`, `best_model.pth`);
combined comparison in `runs/comparison.csv`.

Observations:
- Baseline is hurt most by low light (87.25 -> 73.80) and fog (82.20), less by blur (85.05).
  In the low-light confusion matrix, 499 of 1,000 non-damaged test images are predicted damaged
  (non_damaged F1 65.66).
- Proposed beats baseline in every condition and keeps corrupted accuracy within 1.0-1.5 points
  of its own clean score (clean 89.25; blur 88.25; low_light 87.75; fog 87.85). Its clean accuracy
  is also 2.00 points higher than the baseline.
- Baseline clean 87.25% is 1.40 points below the paper's 88.65% transfer-learning number and 2.19
  points below the 89.44% no-transfer-learning number; the gap is consistent with the differences
  listed below (released code is the transfer-learning setup, released config caps at 50 epochs /
  patience 10, and this run stopped at epoch 30 with best epoch 19).

`splits/train_val_split.json` is the recorded split membership (paths relative to the data root;
`.jpg` in raw `data/`, `.webp` in `data_256/`, same stems/order).
