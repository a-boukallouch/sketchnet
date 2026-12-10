"""Les réseaux : un perceptron de référence (étape 08), puis SketchCNN (étape 10)."""
from __future__ import annotations

import torch
from torch import nn


class PerceptronMulticouche(nn.Module):
    """Deux couches pleines sur les 784 pixels aplatis. Sert de point de comparaison.

    entrée (N, 1, 28, 28) -> aplatir -> 784 -> 128 -> ReLU -> n_classes

    """

    def __init__(self, n_classes: int) -> None:
        super().__init__()  # toujours en premier : sans lui, PyTorch ne voit aucun paramètre
        self.fc1 = nn.Linear(784, 128)          # 784 pixels -> 128 détecteurs
        self.fc2 = nn.Linear(128, n_classes)    # 128 détecteurs -> un score par classe

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.flatten(x, 1)                 # (N, 1, 28, 28) -> (N, 784), on garde l'axe du lot
        z = torch.relu(self.fc1(z))             # (N, 128), les négatifs remis à 0
        return self.fc2(z)                      # (N, n_classes) : logits bruts, pas de softmax

    @property
    def n_parametres(self) -> int:
        return sum(p.numel() for p in self.parameters())


class SketchCNN(nn.Module):
    """Trois blocs convolution + sous-échantillonnage, puis deux couches pleines.

        entrée                                        1 x 28 x 28
        conv 3x3, 16 filtres -> ReLU -> max-pool 2    16 x 14 x 14
        conv 3x3, 32 filtres -> ReLU -> max-pool 2    32 x  7 x  7
        conv 3x3, 64 filtres -> ReLU -> max-pool 2    64 x  3 x  3
        aplatissement                                 576
        linéaire 576 -> 128 -> ReLU -> dropout
        linéaire 128 -> n_classes

    """

    def __init__(self, n_classes: int, dropout: float = 0.3) -> None:
        super().__init__()  # toujours en premier : sans lui, PyTorch ne voit aucun paramètre
        # Trois convolutions 3x3 avec padding=1 : la taille de l'image est conservée.
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)    # 1 carte  -> 16 cartes
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)   # 16 cartes -> 32 cartes
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)   # 32 cartes -> 64 cartes
        # Un seul pooling, réutilisé trois fois (il n'a aucun paramètre à apprendre).
        self.pool = nn.MaxPool2d(2)
        # 64 cartes de 3x3 après le dernier pooling : 64 * 3 * 3 = 576 nombres.
        self.fc1 = nn.Linear(576, 128)
        self.drop = nn.Dropout(dropout)                # actif seulement en mode train()
        self.fc2 = nn.Linear(128, n_classes)           # les logits, un par classe

    def cartes(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Les cartes d'activation des trois blocs, pour la visualisation du site.

        Chaque carte est prise juste après la ReLU, AVANT le max-pool :
        (N, 16, 28, 28), (N, 32, 14, 14), (N, 64, 7, 7).
        """
        a1 = torch.relu(self.conv1(x))                 # (N, 16, 28, 28)
        a2 = torch.relu(self.conv2(self.pool(a1)))     # (N, 32, 14, 14)
        a3 = torch.relu(self.conv3(self.pool(a2)))     # (N, 64, 7, 7)
        return [a1, a2, a3]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a3 = self.cartes(x)[-1]                        # un seul chemin de calcul
        z = torch.flatten(self.pool(a3), 1)            # pool : 7 -> 3 ; aplatir : (N, 576)
        z = self.drop(torch.relu(self.fc1(z)))         # (N, 128)
        return self.fc2(z)                             # (N, n_classes), logits bruts

    @property
    def n_parametres(self) -> int:
        return sum(p.numel() for p in self.parameters())
