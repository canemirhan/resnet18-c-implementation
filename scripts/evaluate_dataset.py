"""Evaluate PyTorch and C ResNet-18 inference on numeric ImageNet class folders."""

from __future__ import annotations

import argparse
import json
import random
import struct
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet18_Weights

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pytorch.model import ResNet18


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "val_data")
    parser.add_argument(
        "--c-executable", type=Path, default=PROJECT_ROOT / "resnet18.exe"
    )
    parser.add_argument(
        "--c-weights", type=Path, default=PROJECT_ROOT / "weights" / "resnet18.bin"
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        help="evaluate a deterministic random subset of N images",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def print_metrics(name: str, metrics: dict[str, float | int]) -> None:
    print(f"\n{name} ({metrics['samples']} images)")
    print(f"  top-1 accuracy: {metrics['top1_accuracy']:.4%}")
    print(f"  top-5 accuracy: {metrics['top5_accuracy']:.4%}")
    print(f"  top-10 accuracy: {metrics['top10_accuracy']:.4%}")
    print(f"  top-25 accuracy: {metrics['top25_accuracy']:.4%}")
    print(f"  cross-entropy:  {metrics['cross_entropy']:.6f} nats/image")


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.workers < 0:
        raise ValueError("--batch-size must be positive and --workers non-negative")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max-samples must be positive")
    if not args.data.is_dir():
        raise FileNotFoundError(f"validation directory not found: {args.data}")
    if not args.c_executable.is_file():
        raise FileNotFoundError(f"C executable not found: {args.c_executable}")
    if not args.c_weights.is_file():
        raise FileNotFoundError(f"C weights not found: {args.c_weights}")

    weights = ResNet18_Weights.IMAGENET1K_V1
    dataset = ImageFolder(args.data, transform=weights.transforms())
    expected_classes = [f"{index:05d}" for index in range(1000)]
    if dataset.classes != expected_classes:
        raise ValueError(
            "expected class directories named 00000 through 00999; "
            f"found {len(dataset.classes)} directories"
        )
    if not dataset.samples:
        raise ValueError(f"no supported images found under {args.data}")

    sample_limit = min(args.max_samples, len(dataset)) if args.max_samples else len(dataset)
    sample_indices = (
        random.Random(args.seed).sample(range(len(dataset)), sample_limit)
        if args.max_samples
        else list(range(len(dataset)))
    )
    evaluation_dataset = Subset(dataset, sample_indices)
    loader = DataLoader(
        evaluation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=args.device == "cuda",
    )
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    model = ResNet18()
    model.load_state_dict(weights.get_state_dict(progress=True))
    model.to(device).eval()

    command = [
        str(args.c_executable.resolve()),
        str(args.c_weights.resolve()),
        "--evaluate-stdin",
    ]
    process = subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    if process.stdin is None or process.stdout is None:
        process.kill()
        raise RuntimeError("failed to open C evaluator pipes")

    processed = 0
    c_processed = 0
    top1_correct = 0
    top5_correct = 0
    top10_correct = 0
    top25_correct = 0
    loss_sum = 0.0
    progress_width = 0

    def show_progress(message: str) -> None:
        nonlocal progress_width
        progress_width = max(progress_width, len(message))
        sys.stdout.write("\r" + message.ljust(progress_width))
        sys.stdout.flush()

    try:
        with torch.inference_mode():
            for batch_number, (images, labels) in enumerate(loader, start=1):
                count = min(images.shape[0], sample_limit - processed)
                if count <= 0:
                    break
                images = images[:count].contiguous()
                labels = labels[:count]
                show_progress(
                    f"PyTorch batch {batch_number}/{len(loader)} "
                    f"({processed + 1}-{processed + count}/{sample_limit})"
                )
                logits = model(images.to(device))
                labels_device = labels.to(device)
                top25_indices = logits.topk(25, dim=1).indices
                top25_matches = top25_indices == labels_device[:, None]
                top1_correct += int((logits.argmax(dim=1) == labels_device).sum())
                top5_correct += int(top25_matches[:, :5].any(dim=1).sum())
                top10_correct += int(top25_matches[:, :10].any(dim=1).sum())
                top25_correct += int(top25_matches.any(dim=1).sum())
                loss_sum += float(
                    functional.cross_entropy(
                        logits, labels.to(device), reduction="sum"
                    )
                )

                batch_start = processed
                processed += count
                batch_indices = sample_indices[batch_start : batch_start + count]
                batch_samples = [dataset.samples[index] for index in batch_indices]
                for image_offset, (image_path, label) in enumerate(batch_samples):
                    image_number = batch_start + image_offset + 1
                    relative_path = (
                        f"{Path(image_path).parent.name}/{Path(image_path).name}"
                    )
                    show_progress(
                        f"C complete {c_processed}/{sample_limit} | "
                        f"processing {image_number}/{sample_limit} | "
                        f"PyTorch {processed}/{sample_limit} | {relative_path}"
                    )
                    path_bytes = str(Path(image_path).resolve()).encode("utf-8")
                    record = (
                        struct.pack("<II", label, len(path_bytes)) + path_bytes
                    )
                    process.stdin.write(record)
                    process.stdin.flush()
                    progress = process.stdout.readline().decode("utf-8").strip()
                    expected_progress = f"PROGRESS {image_number}"
                    if progress != expected_progress:
                        raise RuntimeError(
                            "C evaluator stopped or returned unexpected progress "
                            f"while processing sample {image_number}: {progress!r}"
                        )
                    c_processed += 1
                    show_progress(
                        f"C complete {c_processed}/{sample_limit} | "
                        f"PyTorch {processed}/{sample_limit} | {relative_path}"
                    )

        process.stdin.close()
        c_output = process.stdout.read().decode("utf-8")
        return_code = process.wait()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        if progress_width:
            print(flush=True)

    if return_code != 0:
        raise RuntimeError(f"C evaluator exited with status {return_code}")
    c_metrics = json.loads(c_output)
    if c_processed != sample_limit:
        raise RuntimeError(
            f"C evaluator processed {c_processed}/{sample_limit} images"
        )
    pytorch_metrics = {
        "samples": processed,
        "top1_accuracy": top1_correct / processed,
        "top5_accuracy": top5_correct / processed,
        "top10_accuracy": top10_correct / processed,
        "top25_accuracy": top25_correct / processed,
        "cross_entropy": loss_sum / processed,
    }

    print_metrics("PyTorch", pytorch_metrics)
    print_metrics("C (native image preprocessing)", c_metrics)


if __name__ == "__main__":
    main()
