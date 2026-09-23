import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from dataset_utils import CustomNoiseDataset, load_dataset
from dataset_utils import get_drive_dataset_path
from OAM_CNN import OAM_CNN


def get_data_path():
    from google.colab import drive  # pyright: ignore[reportMissingImports]

    # Monta o Google Drive no diretório /content/drive
    drive.mount("/content/drive", force_remount=True)

    # Exemplo de como definir o caminho para sua pasta de dados
    return "Unicamp/Pós-Graduação/Kria/dataset/sc1"


def main():
    # 1. Dataset Setup
    data_path = get_data_path()

    train_path = get_drive_dataset_path(data_path + "/train")
    test_path = get_drive_dataset_path(data_path + "/test")
    val_path = get_drive_dataset_path(data_path + "/val")

    # Apply Grayscale to ensure 1 channel, matching in_channels=1 in OAM_CNN
    custom_transform = transforms.Grayscale(num_output_channels=1)

    # Ensure IMG_SIZE is 92 to match the expected 92x92 input of OAM_CNN
    IMG_SIZE = 92
    BATCH_SIZE = 32

    # Load the datasets
    train_loader, classes = load_dataset(
        CustomNoiseDataset, train_path, IMG_SIZE, BATCH_SIZE, custom_transform=custom_transform
    )

    val_loader, _ = load_dataset(CustomNoiseDataset, val_path, IMG_SIZE, BATCH_SIZE, custom_transform=custom_transform)

    # 2. Model, Loss, and Optimizer Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Treinando no dispositivo: {device}")

    # Instantiate the model with 1 input channel
    model = OAM_CNN(in_channels=1).to(device)

    # Using CrossEntropyLoss (Ensure nn.Softmax is removed from OAM_CNN first)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 3. Training Loop
    EPOCHS = 10

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0

        # Iterate over the train_loader which yields images, labels, and noise_levels
        for images, labels, noise_levels in train_loader:
            # Move data to the active device (GPU/CPU)
            images = images.to(device)
            labels = labels.to(device)

            # Zero the parameter gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Backward pass and optimize
            loss.backward()
            optimizer.step()

            # Statistics
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correct_predictions += (predicted == labels).sum().item()
            total_samples += labels.size(0)

        epoch_loss = running_loss / total_samples
        epoch_acc = correct_predictions / total_samples

        print(f"Epoch [{epoch + 1}/{EPOCHS}] - Loss: {epoch_loss:.4f} - Accuracy: {epoch_acc:.4f}")

        # Optional: Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for val_images, val_labels, _ in val_loader:
                val_images = val_images.to(device)
                val_labels = val_labels.to(device)

                val_outputs = model(val_images)
                v_loss = criterion(val_outputs, val_labels)

                val_loss += v_loss.item() * val_images.size(0)
                _, val_predicted = torch.max(val_outputs, 1)
                val_correct += (val_predicted == val_labels).sum().item()
                val_total += val_labels.size(0)

        print(f"Val Loss: {val_loss / val_total:.4f} - Val Accuracy: {val_correct / val_total:.4f}")
        print("-" * 30)

    print("Treinamento concluído!")


if __name__ == "__main__":
    main()
