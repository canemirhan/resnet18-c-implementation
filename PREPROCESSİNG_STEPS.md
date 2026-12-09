# Direct-Image Preprocessing Steps

This document describes the normal image-path inference flow in C and
PyTorch. Both programs start with the original image file and preprocess it
before the ResNet-18 forward pass. This does not describe C's `--raw-input`
mode, which expects an already-preprocessed tensor.

## C preprocessing

For a normal C invocation with a weights file, image path, and class names
file, `main.c` calls `load_image_chw` in
[`src/image_io.c`](src/image_io.c). The dataset evaluator also sends image
paths to C, so this same function preprocesses every dataset image.

1. **Decode to RGB.** `stbi_load` reads the original file and requests three
   output channels. Images with other channel counts are returned as RGB.
2. **Resize the shorter edge to 256 pixels.** The longer edge is scaled
   proportionally and rounded to the nearest integer.
3. **Apply the native bilinear resize.** The C implementation calculates
   bilinear weights and applies an antialiasing filter when downsampling. It
   resizes horizontally and then vertically. Coefficients use 22-bit fixed
   point; each pass rounds and clips intermediate pixels to the `uint8`
   range.
4. **Center-crop to 224x224.** The crop starts at integer offsets:
   `(resized_width - 224) / 2` and `(resized_height - 224) / 2`.
5. **Convert to the model input tensor.** RGB pixels are rearranged from HWC
   to CHW, converted to floating point, and divided by 255.
6. **Normalize each channel.** For each pixel, calculate `(pixel - mean) / std`:

   ```text
   mean = [0.485, 0.456, 0.406]
   std  = [0.229, 0.224, 0.225]
   ```

The resulting input is a normalized `float32` tensor with shape `3x224x224`.

## PyTorch preprocessing

The single-image inference in [`pytorch/inference.py`](pytorch/inference.py)
opens the original image with PIL, converts it to RGB, and applies
`ResNet18_Weights.IMAGENET1K_V1.transforms()`. The dataset evaluator uses the
same weights transform through `ImageFolder`.

1. **Decode and convert to RGB.** `Image.open(image_path).convert("RGB")`
   produces a three-channel PIL image.
2. **Resize the shorter edge to 256 pixels.** The official torchvision
   transform uses bilinear interpolation with antialiasing when downsampling
   and preserves the aspect ratio.
3. **Center-crop to 224x224.**
4. **Convert to a tensor.** The PIL image becomes a CHW floating-point tensor
   with pixel values scaled to `[0, 1]`.
5. **Normalize each channel** with the same ImageNet mean and standard
   deviation listed above.

The resulting input is also a normalized `float32` tensor with shape
`3x224x224`.

## Why results can differ slightly

The two pipelines perform the same kinds of operations with the same target
size and normalization values, but they are separate implementations:

- C decodes images with `stb_image`; PyTorch uses PIL. JPEG decoders can produce
  slightly different RGB values.
- C computes resize dimensions and bilinear coefficients itself. Its
  fixed-point coefficients and rounding/clipping between resize passes can
  differ from PIL/torchvision's resize implementation.
- Integer crop offsets and pixel rounding can differ at image boundaries.
- Even with identical tensors, C and PyTorch can accumulate floating-point
  operations in different orders, resulting in small numerical differences.

These differences can slightly change logits and softmax probabilities while
leaving the top class, or even the full top-10 ranking, unchanged. Relative
logit error can also look large for classes whose reference logit is close to
zero; absolute error and class-ranking agreement are more informative in that
case.

## Run both implementations on the original image

Use the original image path for both programs. Neither command below supplies
a preprocessed tensor:

```powershell
.\resnet18.exe `
  .\weights\resnet18.bin `
  .\data\sample_images\images.jpg `
  .\scripts\imagenet_classes.txt
```

```powershell
python -m pytorch.inference `
  .\data\sample_images\images.jpg `
  --output-dir .\artifacts\test_outputs
```

To compare these direct image pipelines in one run:

```powershell
python scripts\compare_direct_image.py `
  .\resnet18.exe `
  .\weights\resnet18.bin `
  .\data\sample_images\images.jpg `
  .\scripts\imagenet_classes.txt
```

The comparison reports logit errors, top-k ranking agreement, and class
probabilities. The number of displayed classes is configurable with
`--top-k` (default 10, range 1-1000), for example `--top-k 25`. The C program
performs its own decoding and preprocessing in this workflow.

## Worked example: a 640x480 image

Assume the original image is 640 pixels wide and 480 pixels high. The shorter
side is 480, so resizing it to 256 gives a longer side of
`640 * 256 / 480 = 341.33`, rounded to 341 pixels. The resized image is
therefore 341x256 (width x height).

```text
Original JPEG: 640x480
        |
        | decode to RGB
        v
Resize: 341x256 RGB
        |
        | center crop: x=[58,282), y=[16,240)
        v
Crop: 224x224 RGB
        |
        | HWC uint8 -> CHW float32, divide by 255
        | normalize R, G, B independently
        v
Input tensor: 3x224x224
        |
        | ResNet-18 forward pass
        v
1000 logits -> softmax probabilities -> top predictions
```

For this example, the center-crop offsets are `x=58` and `y=16`. Suppose a
pixel in the resized image at `(x=120, y=100)` has RGB value `(200, 100, 50)`.
After cropping, that pixel is at `(column=62, row=84)` in the `224x224` image.
The normalized channel values are approximately:

```text
R: (200 / 255 - 0.485) / 0.229 =  1.307
G: (100 / 255 - 0.456) / 0.224 = -0.285
B: ( 50 / 255 - 0.406) / 0.225 = -0.933
```

So the model tensor contains approximately `input[0, 84, 62] = 1.307`,
`input[1, 84, 62] = -0.285`, and `input[2, 84, 62] = -0.933`. These are
illustrative values after resizing; the actual pixel values depend on the
image decoder and resize implementation. C and PyTorch follow this same
high-level flow, but small pixel-value differences can arise before the
normalization step.
