from __future__ import annotations
import argparse
import os
import pathlib

import torch
import torch.nn as nn
from torchvision import transforms
from pytorch_nndct.apis import torch_quantizer  # type: ignore

from dataset_utils import CustomNoiseDataset, load_dataset, seed_everything
from OAM_CNN import OAM_CNN

# --- Centralized hyperparameters (matching training) ---
IMG_SIZE = 92
BATCH_SIZE = 32
NUM_CLASSES = 35
NUM_WORKERS = 2
SEED = 42
CHECKPOINT_PATH = "best_model.pt"


def resolve_data_path(cli_dir: str | None) -> pathlib.Path:
    if cli_dir:
        return pathlib.Path(cli_dir)
    env_path = os.environ.get("OAM_DATASET_ROOT")
    if env_path:
        return pathlib.Path(env_path)
    raise RuntimeError("Pass --data_dir or set the OAM_DATASET_ROOT environment variable.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quant_mode", default="calib", choices=["calib", "test"])
    parser.add_argument("--deploy", action="store_true", help="Export xmodel (forces batch_size=1)")
    parser.add_argument("--model_path", default=CHECKPOINT_PATH)
    parser.add_argument("--data_dir", default=None, help="Dataset root containing train/val/test")
    parser.add_argument("--output_dir", default="quantize_result")
    args = parser.parse_args()

    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Mode: {args.quant_mode} | Deploy: {args.deploy}")

    # 1. Resolve split: calibrate on val, evaluate/export on test
    base = resolve_data_path(args.data_dir)
    split_path = base / ("val" if args.quant_mode == "calib" else "test")

    batch_size = 1 if args.deploy else BATCH_SIZE
    num_workers = 0 if args.deploy else NUM_WORKERS
    custom_transform = transforms.Grayscale(num_output_channels=1)

    loader, classes = load_dataset(
        CustomNoiseDataset,
        split_path,
        IMG_SIZE,
        batch_size,
        custom_transform=custom_transform,
        num_workers=num_workers,
        shuffle=False,
    )

    # 2. Load trained FP32 model
    model = OAM_CNN(in_channels=1, num_classes=NUM_CLASSES)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval().to(device)

    # 3. Initialize Vitis AI quantizer
    dummy_input = torch.randn([batch_size, 1, IMG_SIZE, IMG_SIZE]).to(device)
    quantizer = torch_quantizer(
        args.quant_mode,
        model,
        (dummy_input,),
        output_dir=args.output_dir,
        device=device,
    )
    quant_model = quantizer.quant_model

    # 4. Run calibration or evaluation
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels, _ in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = quant_model(images)

            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

            if args.deploy:
                break  # Only 1 forward pass with batch_size=1 is needed to export xmodel

    avg_loss = total_loss / total if total > 0 else 0.0
    acc = correct / total if total > 0 else 0.0
    print(f"[{args.quant_mode}] Loss: {avg_loss:.4f} - Accuracy: {acc:.4f} ({correct}/{total})")

    # 5. Export quantization config or xmodel
    if args.quant_mode == "calib":
        quantizer.export_quant_config()
    elif args.deploy:
        quantizer.export_xmodel(output_dir=args.output_dir, deploy_check=False)


if __name__ == "__main__":
    main()
