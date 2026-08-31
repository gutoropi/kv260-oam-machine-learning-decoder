import torch
import torch.nn as nn


class OAM_CNN(nn.Module):
    def __init__(self, in_channels=1, conv_dropout_rate=0.25):
        """
        in_channels: 1 para imagens em tons de cinza/intensidade ou 3 para RGB.
        conv_dropout_rate: A taxa de dropout para as camadas convolucionais não foi explicitada no texto,
                           então um valor padrão de 0.25 foi definido como argumento.
        """
        super(OAM_CNN, self).__init__()

        # --- Camadas de Extração de Características ---
        self.conv_layers = nn.Sequential(
            # 1ª Camada Convolucional: Input 92x92 -> Conv 5x5 -> ReLU -> MaxPool 2x2
            # Dimensões (sem padding): 92x92 -> 88x88 -> 44x44
            nn.Conv2d(in_channels, 32, kernel_size=5, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # 2ª Camada Convolucional: Conv 3x3 -> ReLU -> Dropout -> MaxPool 2x2
            # Dimensões: 44x44 -> 42x42 -> 21x21
            nn.Conv2d(32, 64, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.Dropout2d(p=conv_dropout_rate),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # 3ª Camada Convolucional: Conv 3x3 -> ReLU -> Dropout -> MaxPool 2x2
            # Dimensões: 21x21 -> 19x19 -> 9x9
            nn.Conv2d(64, 128, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.Dropout2d(p=conv_dropout_rate),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # --- Camadas de Classificação (Totalmente Conectadas) ---
        # Após as convoluções, o tensor resultante terá 128 canais e tamanho espacial 9x9.
        # Total de features para o Flatten: 128 * 9 * 9 = 10368
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            # 1ª Camada Oculta: 1024 nós
            nn.Linear(128 * 9 * 9, 1024),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            # 2ª Camada Oculta: 512 nós
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            # Camada de Saída: 35 nós, um para cada elemento do alfabeto
            nn.Linear(512, 35),
            # nn.Softmax(dim=1),
        )

    def forward(self, x):
        # Passa pela extração de características
        x = self.conv_layers(x)
        # Passa pela classificação
        x = self.fc_layers(x)
        return x
