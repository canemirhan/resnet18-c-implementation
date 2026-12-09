# Evaluating `val_data`

Use `scripts/evaluate_dataset.py` to measure top-1 accuracy, top-5 accuracy,
and mean cross-entropy on the labeled validation images. The script evaluates
the same image subset with the PyTorch and C implementations, then reports
metrics for each.

## Requirements

Run commands from the repository root. Install the Python requirements, build
the C executable, and export the ResNet-18 weights if they are not already
available:

```powershell
python -m pip install -r requirements.txt
make
python scripts\export_weights.py
```

The evaluator expects `val_data` to contain 1,000 class folders named
`00000` through `00999`, with supported image files inside each folder. The
folder name is the zero-based ImageNet label for each image.

## Repeatable subset evaluation

Choose a maximum number of images and a seed to evaluate a repeatable random
subset. For example, this command evaluates 100 images:

```powershell
python scripts\evaluate_dataset.py `
  --data .\val_data `
  --c-executable .\resnet18.exe `
  --c-weights .\weights\resnet18.bin `
  --max-samples 100 `
  --seed 42 `
  --batch-size 16 `
  --device cpu
```

- `--max-samples 100` selects 100 images from the dataset.
- `--seed 42` makes the random subset repeatable. Use a different seed to
  evaluate a different subset.
- `--batch-size 16` sets how many images PyTorch processes together.
- `--device cpu` runs PyTorch on the CPU. Use `--device cuda` if CUDA is
  available, or `--device auto` to select CUDA when available and CPU
  otherwise.

The seed controls which images are selected; it does not change model weights
or preprocessing. The evaluator selects a subset once and evaluates those
same image paths in both implementations. Keep the seed and sample limit the
same when comparing runs.

## Evaluate the complete validation set

Omit `--max-samples` to evaluate every supported image found under `val_data`:

```powershell
python scripts\evaluate_dataset.py `
  --data .\val_data `
  --c-executable .\resnet18.exe `
  --c-weights .\weights\resnet18.bin `
  --batch-size 16 `
  --device cpu
```

With no subset limit, the seed is not used. If `val_data` has 50 images in
each of the 1,000 class folders, this evaluates 50,000 images.

## Batch size and execution

`--batch-size` affects only PyTorch. PyTorch processes a batch of images in
one model call, but metrics are still accumulated for each image. The C
implementation evaluates images one at a time, so changing `--batch-size`
does not change C's execution mode or the selected subset. Batch size can
change PyTorch memory use and speed; it should not change which images are
evaluated.

The terminal shows the current PyTorch batch or the image currently being
processed by C, along with completed-image counts. C reports each completed
image back to the Python evaluator so its progress count reflects completed
C inference, not just images queued for processing. After the run, the script
prints top-1, top-5, top-10, and top-25 accuracy, plus cross-entropy, for
PyTorch and C:

- **Top-1 accuracy:** fraction of images where the highest-scoring class is
  the correct label.
- **Top-5 accuracy:** fraction of images where the correct label is among the
  five highest-scoring classes.
- **Top-10 / top-25 accuracy:** same measure, checking whether the correct
  label is among the ten / twenty-five highest-scoring classes.
- **Cross-entropy:** average negative log-probability assigned to the correct
  class, in nats per image; lower is better.

Accuracy is calculated as the number of correct images divided by the number
of evaluated images. Cross-entropy is summed over images and divided by that
same count. Bits per image is an alternative cross-entropy unit:
`bits/image = nats/image / ln(2)`. Small PyTorch/C differences can result from
their image preprocessing implementations, even though both evaluate the
same paths.
