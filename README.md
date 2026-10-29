
# KV260 OAM Machine Learning Decoder

A PyTorch-based CNN classifier for Orbital Angular Momentum (OAM) mode recognition in optical communication signals, designed for deployment on the Xilinx Kria KV260 platform. The model classifies 35 OAM alphabet elements from 92×92 grayscale intensity images captured under varying atmospheric turbulence conditions.

## Project Overview

Optical communications using OAM multiplexing encode data in the helical phase front of light beams. Atmospheric turbulence distorts these phase patterns, making reliable mode classification essential for decoding transmitted information. This project provides:

- **OAM_CNN**: A three-layer convolutional neural network optimized for 92×92 single-channel OAM intensity images
- **CustomNoiseDataset**: An extended ImageFolder loader that extracts turbulence level metadata (`turb_T_`) from filenames for noise-aware analysis
- **Hybrid development workflow**: Local editing in VS Code with GPU-accelerated training via Google Colab through Google Drive synchronization

## Architecture

The [OAM_CNN](d:\Github\kv260-oam-machine-learning-decoder\OAM_CNN.py) model processes grayscale images through three convolutional blocks followed by fully connected classification layers:

| Layer | Operation | Output Shape |
|-------|-----------|--------------|
| Conv1 | Conv2d(1→32, 5×5) → ReLU → MaxPool(2×2) | 32 × 44 × 44 |
| Conv2 | Conv2d(32→64, 3×3) → ReLU → Dropout(0.25) → MaxPool(2×2) | 64 × 21 × 21 |
| Conv3 | Conv2d(64→128, 3×3) → ReLU → Dropout(0.25) → MaxPool(2×2) | 128 × 9 × 9 |
| FC1 | Linear(10368→1024) → ReLU → Dropout(0.5) | 1024 |
| FC2 | Linear(1024→512) → ReLU → Dropout(0.5) | 512 |
| Output | Linear(512→35) | 35 classes |

Dropout is applied both spatially within convolutional blocks and after each dense layer to regularize against overfitting on limited turbulence-augmented datasets.

## Project Structure

```
kv260-oam-machine-learning-decoder/
├── OAM_CNN.py            # CNN model definition
├── dataset_utils.py      # Data loading, transforms, custom dataset, visualization
├── train.py              # Standalone training script for Colab execution
├── main.ipynb            # Primary experimentation notebook
├── train.ipynb           # Training workflow notebook
├── model.ipynb           # Model inspection and evaluation notebook
├── pyproject.toml        # Project metadata and dependencies
├── uv.lock               # Pinned dependency lockfile
└── .venv/                # Local virtual environment (gitignored)
```

## Dependencies

- Python ≥ 3.14
- PyTorch ≥ 2.13.0
- torchvision ≥ 0.28.0
- matplotlib ≥ 3.11.0
- google ≥ 3.0.0 (for Colab Drive integration)

## Setup

### Local Environment (VS Code)

Local `.py` files run against the project's virtual environment managed by [uv](https://docs.astral.sh/uv/):

```bash
uv venv
uv sync
```

Select `.venv` as the Python interpreter in VS Code. The local environment is used for linting, type checking, and code navigation only — training runs in Colab.

### Cloud Environment (Google Colab)

Notebooks execute on Google's GPU infrastructure. Since the Colab kernel cannot access the local filesystem directly, this project uses **Google Drive for Desktop** as a synchronization bridge:

1. Place this repository inside your synced Google Drive folder
2. Edit files locally in VS Code; changes propagate to Drive automatically
3. In any notebook, mount Drive and add the project path before importing:

```python
from google.colab import drive
import sys

drive.mount('/content/drive')
sys.path.append('/content/drive/MyDrive/path/to/kv260-oam-machine-learning-decoder')

from OAM_CNN import OAM_CNN
from dataset_utils import load_dataset, CustomNoiseDataset
```

Install additional packages silently in Colab cells:

```python
!pip install torch torchvision -q
```

## Dataset Format

Images follow the naming convention `sc1_class_name_turb_T_i_x.jpg`, where:

- `class_name`: OAM mode identifier (35 classes total)
- `turb_T_`: Turbulence strength parameter extracted at runtime by [CustomNoiseDataset](d:\Github\kv260-oam-machine-learning-decoder\dataset_utils.py)
- Directory structure must follow ImageFolder conventions: `<split>/<class_label>/image.jpg`

Expected split layout:

```
dataset/sc1/
├── train/<class_folders>/
├── val/<class_folders>/
└── test/<class_folders>/
```

All images are resized to 92×92 and converted to single-channel grayscale during loading to match the model's input specification.

## Training

Run [train.py](d:\Github\kv260-oam-machine-learning-decoder\train.py) in a Colab session with GPU enabled:

```python
!python train.py
```

Training configuration:
- Optimizer: Adam (lr=0.001)
- Loss: CrossEntropyLoss
- Batch size: 32
- Epochs: 10
- Device: Auto-detected CUDA/CPU

Validation metrics are printed after each epoch. Adjust `EPOCHS`, `BATCH_SIZE`, and learning rate directly in [train.py](d:\Github\kv260-oam-machine-learning-decoder\train.py).

## Development Tips

### Hot Reloading in Colab

After editing a synced `.py` file, force Python to pick up changes:

```python
%load_ext autoreload
%autoreload 2
```

If the VS Code Colab extension reports syntax errors during reload, use `importlib.reload()` instead:

```python
import importlib
import dataset_utils
importlib.reload(dataset_utils)
```

### Visualizing Batches

Use [show_custom_batch](d:\Github\kv260-oam-machine-learning-decoder\dataset_utils.py) to inspect loaded samples with their class labels and turbulence levels:

```python
images, labels, noise_levels = next(iter(train_loader))
show_custom_batch(images, labels, classes, noise_levels)
```