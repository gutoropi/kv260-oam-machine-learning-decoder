import os
import pathlib
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
import re
import matplotlib.pyplot as plt
import numpy as np


def get_drive_dataset_path(relative_path):
    """
    Retorna o caminho completo para uma pasta no Google Drive montado.
    Exemplo de uso: get_drive_dataset_path('Datasets/MinhasImagens')
    """
    base_path = pathlib.Path("/content/drive/MyDrive")
    full_path = base_path / relative_path
    if not full_path.exists():
        print(f"Aviso: O caminho {full_path} não foi encontrado. Verifique se o Drive está montado corretamente.")
    return full_path


def get_transforms(img_size, custom_transform=None):
    """Define as transformações (equivalente ao rescaling_preprocessing)."""
    transform_list = [
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),  # Já faz o rescaling para [0, 1]
    ]
    if custom_transform:
        transform_list.append(custom_transform)

    return transforms.Compose(transform_list)


def load_from_directory(directory, img_size, batch_size, custom_transform=None):
    """Carrega o dataset e cria o DataLoader (funciona com caminhos locais ou do Drive)."""
    data_transforms = get_transforms(img_size, custom_transform)

    dataset = datasets.ImageFolder(root=str(directory), transform=data_transforms)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    return loader, dataset.classes


class CustomNoiseDataset(datasets.ImageFolder):
    """
    Dataset customizado que estende o ImageFolder para extrair
    o nível de ruído (T) do nome do arquivo.
    """

    def __getitem__(self, index):  # pyright: ignore[reportIncompatibleMethodOverride]
        path, target = self.samples[index]
        sample = self.loader(path)
        if self.transform is not None:
            sample = self.transform(sample)

        # Extrai o T do nome do arquivo usando Regex
        # Formato esperado: sc1_class_name_turb_T_i_x.jpg
        filename = os.path.basename(path)
        match = re.search(r"turb_([0-9]+)_", filename)
        noise_level = match.group(1) if match else "unknown"

        # Retorna a imagem, a classe e também o nível de ruído para análise
        return sample, target, noise_level


def load_dataset(dataset_class, directory, img_size, batch_size, custom_transform=None):
    data_transforms = get_transforms(img_size, custom_transform)

    dataset = dataset_class(root=str(directory), transform=data_transforms)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    return loader, dataset.classes


def show_custom_batch(images, labels, class_names, noise_levels=None, num_images=6):
    plt.figure(figsize=(18, 5))
    batch_size = len(images)
    indices = np.random.choice(batch_size, min(num_images, batch_size), replace=False)

    for i, idx in enumerate(indices):
        plt.subplot(1, num_images, i + 1)
        img = images[idx].numpy().transpose((1, 2, 0))
        plt.imshow(img)
        if noise_levels:
            # Mostra Classe + Nível de Ruído (T)
            plt.title(f"{class_names[labels[idx]]}\nNoise T: {noise_levels[idx]}")
            plt.axis("off")
        else:
            plt.title(f"{class_names[labels[idx]]}")
            plt.axis("off")
    plt.show()
