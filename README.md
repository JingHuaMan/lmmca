# LMMCA

PyTorch implementation of [LMMCA for endpoint-only unsupervised 4D medical image interpolation](https://arxiv.org/abs/2610.40121).

The model learns an online Oja spectral basis from a dense stationary velocity field, predicts whitened low-dimensional coordinates from multiscale encoder features, and reorients their embedding with a sample-conditioned Cayley rotation. A scaling-and-squaring integrator converts the predicted velocity into displacements. Intermediate images are reconstructed by bidirectionally warping and blending the endpoint images.

## Installation

Use Python 3.8 or newer. Install a PyTorch build appropriate for your CUDA installation, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

CPU execution is supported with `--device cpu`; training full medical volumes is intended for a CUDA GPU.

## Data

Prepare separate training, validation and test directories:

```text
split/
  0/
    video.nii.gz
    info.json
  1/
    video.nii.gz
    info.json
```

`video.nii.gz` contains a 4D NIfTI sequence in X,Y,Z,T layout. The loader canonicalizes orientation to RAS and returns T,1,D,H,W tensors. Each `info.json` contains zero-based endpoint indices:

```json
{"n_first_frame": 0, "n_last_frame": 10}
```

The endpoints must satisfy `0 <= first < last < T`. Validation and testing evaluate the inclusive interval between them. Intermediate frames are used only for evaluation; training losses use the two endpoints.

Images must already be resized and intensity normalized into [0,1]. Typical processed sizes are X,Y,Z = 160,160,16 for ACDC and 128,128,32 for 4D-Lung. Perform dataset preparation outside this repository. The loader does not modify source files. The default training augmentation applies shared in-plane shifts (up to two pixels) and rotations (up to one degree) to all frames; use `--no_augmentation` to disable it.

## Standard configuration

`configs/standard.json` contains the complete model and optimization configuration. It uses the compact standard architecture: dense channels [40,80,160,320], core channels [160,168], ambient rank R=80, intrinsic dimension d=40, hidden width 128, skew rank 4, maximum gate 0.25, and frame initialization scale 0.0003. Oja bootstrap uses 256 valid observations and a buffer of 32. Whitening, centering, signed endpoint differences, coordinate channels and multiscale features are enabled.

The learning rates are 0.001 for the dense branch, 0.0003 for the coordinate branch, and 0.002 for Oja updates. AdamW uses weight decay 0.0001, betas [0.9,0.99], gradient accumulation 8, gradient clipping 1, and a 500-epoch cosine schedule with 5% warmup. The projection loss warms up for 100 epochs after basis initialization.

Use the same configuration file for training, validation and testing. For a custom dataset, copy the JSON configuration and adjust it explicitly. The DCT parent dimensions must not exceed the input spatial dimensions, and d must not exceed R.

## Training

Run commands from the repository root. Replace the data paths and choose an unused run identifier. `CUDA_VISIBLE_DEVICES` chooses the physical GPU; `cuda:0` is its index inside the process.

```bash
CUDA_VISIBLE_DEVICES=0 python procedures/train.py \
  --config configs/standard.json \
  --data_dirname /path/to/train \
  --results_dirname results --name LMMCA --secondary_dirname run01 \
  --device cuda:0 --random_seed 3402 --save_epoch_freq 10
```

Epoch indices start at zero. The default executes epochs 0 through 499; `--stop_epoch 150` stops after epoch 150 inclusive while retaining the configured 500-epoch learning-rate schedule. Checkpoints are saved at the specified interval and at `last`.

Before the Oja basis is initialized, training learns the dense branch and skips checkpoint saving. With batch size one, at least 256 non-negligible, finite observations are needed. Once initialized, the coordinate branch and joint losses are enabled. Evaluation rejects uninitialized bases.

## Validation

Validation evaluates saved checkpoints and selects the largest SSIM. It writes a metrics CSV and copies the selected checkpoint to `best.pth`.

```bash
CUDA_VISIBLE_DEVICES=0 python procedures/validation.py \
  --config configs/standard.json \
  --data_dirname /path/to/val \
  --results_dirname results --name LMMCA --secondary_dirname run01 \
  --device cuda:0
```

## Testing

```bash
CUDA_VISIBLE_DEVICES=0 python procedures/test.py \
  --config configs/standard.json \
  --data_dirname /path/to/test \
  --results_dirname results --name LMMCA --secondary_dirname run01 \
  --device cuda:0 --load_epoch best
```

Testing reports MSE, PSNR_m, NMI and volumetric SSIM, and writes aggregate JSON and per-sequence CSV results. PSNR_m is `-10 log10(mean MSE)` for intensities in [0,1]. NMI uses the original 64-bin histogram implementation; SSIM uses the original 3D Gaussian-window implementation. Frame metrics include endpoints and are averaged within each sequence, then across sequences. Inference runs the shared encoder, coordinate predictor, spectral decoding and moving frame; it skips the training-only dense decoder.

```text
results/LMMCA/run01/
  config.json
  train/checkpoints/{0,10,...,last,best}.pth
  val/metrics.csv
  val/best.json
  test/metrics.json
  test/per_sample.csv
```

Each checkpoint contains both network and Oja basis state, plus its resolved configuration. This release uses self-contained checkpoint files; historical two-file framework checkpoints require conversion before loading. Checkpoints contain model state, not optimizer state for exact training resumption.

## Startup checks

`--max_batches 1 --stop_epoch 0 --num_workers 0` limits training to one batch for a startup check. A one-batch standard run does not initialize the basis and therefore does not produce an evaluable checkpoint. Validation and testing also accept `--max_batches 1` when an initialized checkpoint is available.

The release was checked on CPU using one standard-configuration training batch, plus a reduced-size synthetic run covering Oja initialization, joint backward propagation, checkpoint saving/loading, SSIM validation selection and testing. Full dataset convergence and GPU training were not rerun for packaging. See `STARTUP_CHECKS.md` for the recorded scope.

## Code layout

- `models/lmmca_model.py`: joint training objective and core-only inference.
- `models/networks.py`: shared encoder, dense decoder and coordinate predictor.
- `models/ops.py`: spectral codec, online Oja updates and SVF integration.
- `models/reorientation.py`: sample-conditioned Cayley moving frame.
- `models/metrics.py`: NMI and volumetric SSIM.
- `data/video_dataset.py`: processed 4D NIfTI loading.
- `procedures/`: train, validation and test entry points.

Repository organization and usage documentation follow the related [LRVF implementation](https://github.com/JingHuaMan/LRVF). This package contains the main method and its required runtime code; datasets and trained weights are not bundled.
