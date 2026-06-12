"""CNN para reconhecimento facial - projeto Care Plus (Sprint 4 FIAP)."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class FaceCNN(nn.Module):
    """CNN compacta para reconhecimento facial em escala de cinza.

    Entrada esperada: tensor (B, 1, 64, 64).
    Estrutura: 3 blocos Conv-BN-ReLU-Pool, GAP e cabeca densa com dropout.
    """

    def __init__(self, num_classes: int, in_channels: int = 1) -> None:
        super().__init__()
        # CNN classica VGG-like; com lote pequeno usamos BatchNorm em treino
        # (track_running_stats=True ainda funciona bem com bs=32).
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 64 -> 32

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32 -> 16

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16 -> 8

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class FaceResNet18(nn.Module):
    """ResNet-18 com pesos pre-treinados em ImageNet, cabeca substituida.

    Usada para datasets pequenos (HACER, FER): transfer learning permite que
    a CNN aproveite features genericas de visao ja aprendidas. Mantem o
    requisito de CNN (ResNet e uma CNN profunda).
    """

    def __init__(self, num_classes: int, in_channels: int = 3,
                 freeze_backbone: bool = False) -> None:
        super().__init__()
        self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        if in_channels == 1:
            # Adapta a primeira conv para entrada grayscale somando os canais.
            w = self.backbone.conv1.weight.data.sum(dim=1, keepdim=True)
            self.backbone.conv1 = nn.Conv2d(
                1, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.backbone.conv1.weight.data = w
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        in_feats = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_feats, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def build_model(name: str, num_classes: int, in_channels: int) -> nn.Module:
    name = name.lower()
    if name in {"facecnn", "cnn", "base"}:
        return FaceCNN(num_classes=num_classes, in_channels=in_channels)
    if name in {"resnet18", "resnet", "pretrained"}:
        return FaceResNet18(num_classes=num_classes, in_channels=in_channels)
    raise ValueError(f"modelo desconhecido: {name}")
