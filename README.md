# LMMCA

PyTorch implementation of LMMCA for endpoint-only unsupervised 4D medical image interpolation using a learned spectral subspace and sample-conditioned moving frames.

## Environment

- Python 3.8 or newer
- PyTorch with CUDA support
- numpy
- nibabel
- torchmetrics

```bash
pip install -r requirements.txt
```

## Datasets

The experiments use ACDC and 4D-Lung. Prepare volumes resized to `160 x 160 x 16` for ACDC and `128 x 128 x 32` for 4D-Lung, with intensities normalized to `[0, 1]`.

Each split should be organized as:

```text
<DATA_ROOT>/
  0/
    video.nii.gz
    info.json
  1/
    video.nii.gz
    info.json
```

Each `video.nii.gz` contains a 4D sequence in `X x Y x Z x T` layout. The loader returns `T x 1 x D x H x W` tensors. Each `info.json` provides zero-based endpoint indices:

```json
{"n_first_frame": 0, "n_last_frame": 10}
```

For ACDC, the endpoints correspond to end-diastolic and end-systolic phases. For 4D-Lung, they correspond to the 0% and 50% respiratory phases.

## Training

Replace `<TRAIN_ROOT>`, `<GPU_ID>` and `<RUN_ID>` with local values. Model and optimization settings are provided in `configs/standard.json`.

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> python procedures/train.py \
  --config configs/standard.json \
  --data_dirname <TRAIN_ROOT> \
  --results_dirname results --name LMMCA --secondary_dirname <RUN_ID> \
  --device cuda:0 --random_seed 3402 --save_epoch_freq 10
```

## Validation

Validation evaluates saved checkpoints and copies the checkpoint with the highest SSIM to `best.pth`.

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> python procedures/validation.py \
  --config configs/standard.json \
  --data_dirname <VAL_ROOT> \
  --results_dirname results --name LMMCA --secondary_dirname <RUN_ID> \
  --device cuda:0
```

## Testing

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> python procedures/test.py \
  --config configs/standard.json \
  --data_dirname <TEST_ROOT> \
  --results_dirname results --name LMMCA --secondary_dirname <RUN_ID> \
  --device cuda:0 --load_epoch best
```

Testing saves MSE, PSNR, NMI and SSIM in `results/LMMCA/<RUN_ID>/test/metrics.json`. PSNR is calculated as `-10 log10(mean MSE)` with an intensity range of 1.
