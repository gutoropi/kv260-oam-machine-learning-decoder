import os
import pathlib

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms

from dataset_utils import CustomNoiseDataset, load_dataset, seed_everything
from OAM_CNN import OAM_CNN

# --- Centralized hyperparameters ---
IMG_SIZE = 92
BATCH_SIZE = 32
EPOCHS = 10
LR = 0.001
NUM_CLASSES = 35
NUM_WORKERS = 2 # min 0 (main process only), max depends on CPU cores; 2-4 recommended for small datasets
SEED = 42
SCHEDULER_PATIENCE = 3
SCHEDULER_FACTOR = 0.5
EARLY_STOP_PATIENCE = 7
CHECKPOINT_PATH = "best_model.pt"


def get_data_path() -> str:
    """Resolve dataset root from env var or Colab mount."""
    env_path = os.environ.get("OAM_DATASET_ROOT")
    if env_path:
        return env_path

    try:
        from google.colab import drive  # pyright: ignore[reportMissingImports]
        drive.mount("/content/drive", force_remount=True)
        return "Unicamp/Pós-Graduação/Kria/dataset/sc1"
    except ImportError:
        raise RuntimeError(
            "Set OAM_DATASET_ROOT environment variable or run inside Google Colab."
        )


@torch.no_grad()
def evaluate(loader, model, criterion, device, class_names):
    """Run evaluation and print overall + per-class accuracy."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    num_classes = len(class_names)
    class_correct = [0] * num_classes
    class_total = [0] * num_classes

    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
        for lbl, pred in zip(labels.tolist(), predicted.tolist()):
            class_total[lbl] += 1
            if pred == lbl:
                class_correct[lbl] += 1

    acc = correct / total if total > 0 else 0.0
    avg_loss = total_loss / total if total > 0 else 0.0
    print(f"  Loss: {avg_loss:.4f} - Accuracy: {acc:.4f} ({correct}/{total})")
    for i, name in enumerate(class_names):
        c_acc = class_correct[i] / class_total[i] if class_total[i] > 0 else 0.0
        print(f"    {name}: {c_acc:.4f} ({class_correct[i]}/{class_total[i]})")
    return acc


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Run one training epoch. Returns (avg_loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    avg_loss = running_loss / total if total > 0 else 0.0
    acc = correct / total if total > 0 else 0.0
    return avg_loss, acc


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Run validation. Returns (avg_loss, accuracy)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    avg_loss = running_loss / total if total > 0 else 0.0
    acc = correct / total if total > 0 else 0.0
    return avg_loss, acc


def main():
    seed_everything(SEED)
    data_path = get_data_path()
    base = pathlib.Path(data_path)
    train_path = base / "train"
    val_path = base / "val"
    test_path = base / "test"

    custom_transform = transforms.Grayscale(num_output_channels=1)
    train_loader, classes = load_dataset(
        CustomNoiseDataset, train_path, IMG_SIZE, BATCH_SIZE,
        custom_transform=custom_transform, num_workers=NUM_WORKERS, shuffle=True,
    )
    val_loader, _ = load_dataset(
        CustomNoiseDataset, val_path, IMG_SIZE, BATCH_SIZE,
        custom_transform=custom_transform, num_workers=NUM_WORKERS, shuffle=False,
    )
    test_loader, _ = load_dataset(
        CustomNoiseDataset, test_path, IMG_SIZE, BATCH_SIZE,
        custom_transform=custom_transform, num_workers=NUM_WORKERS, shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = OAM_CNN(in_channels=1, num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=SCHEDULER_FACTOR, patience=SCHEDULER_PATIENCE,
    )

    best_val_acc = 0.0
    epochs_no_improve = 0

    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        print(f"Epoch [{epoch + 1}/{EPOCHS}] - Loss: {train_loss:.4f} - Acc: {train_acc:.4f}")

        val_loss, val_acc = validate(model, val_loader, criterion, device)
        print(f"  Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.4f}")
        scheduler.step(val_loss)
        print("-" * 30)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_no_improve = 0
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            print(f"  Saved best model (val_acc={val_acc:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= EARLY_STOP_PATIENCE:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    print("\n=== Test Set Evaluation ===")
    if pathlib.Path(CHECKPOINT_PATH).exists():
        model.load_state_dict(torch.load(CHECKPOINT_PATH, weights_only=True))
        print(f"Loaded best checkpoint: {CHECKPOINT_PATH}")
    evaluate(test_loader, model, criterion, device, classes)
    print("Training complete.")


if __name__ == "__main__":
    main()
