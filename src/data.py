"""Carregamento de dados para o projeto Care Plus.

Modos suportados:
    * "hacer": pasta com subpastas por classe (formato HACER/Kaggle ImageFolder).
    * "olivetti": fallback executavel (sklearn.fetch_olivetti_faces) com 40
      identidades reais em 64x64 escala de cinza. Usado para validar o pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, List

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from torchvision.datasets import ImageFolder


IMG_SIZE = 64


@dataclass
class DatasetBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    class_names: List[str]
    num_classes: int
    sample_shape: Tuple[int, int, int]


class _NumpyFaceDataset(Dataset):
    """Wrapper para arrays NumPy de faces (usado com Olivetti)."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, train: bool) -> None:
        self.images = images.astype(np.float32)
        self.labels = labels.astype(np.int64)
        self.train = train
        # Olivetti ja vem em [0, 1] e 64x64.
        if train:
            self.tf = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomHorizontalFlip(),
                transforms.RandomAffine(degrees=10, translate=(0.06, 0.06)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5]),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.ToPILImage(),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5]),
            ])

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = self.images[idx]
        # ToPILImage espera uint8 ou float [0,1]; ja esta em [0,1].
        img_uint8 = (img * 255.0).astype(np.uint8)
        x = self.tf(img_uint8)
        y = int(self.labels[idx])
        return x, y


def _stratified_split(labels: np.ndarray, seed: int,
                      train_frac: float = 0.70, val_frac: float = 0.15
                      ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split estratificado por classe (importante com poucos exemplos/classe)."""
    rng = np.random.default_rng(seed)
    train_list, val_list, test_list = [], [], []
    for c in np.unique(labels):
        idx_c = np.where(labels == c)[0]
        rng.shuffle(idx_c)
        n_c = len(idx_c)
        n_tr = max(1, int(round(n_c * train_frac)))
        n_va = max(1, int(round(n_c * val_frac)))
        n_te = max(1, n_c - n_tr - n_va)
        # Ajusta caso a soma estoure.
        while n_tr + n_va + n_te > n_c and n_tr > 1:
            n_tr -= 1
        train_list.extend(idx_c[:n_tr].tolist())
        val_list.extend(idx_c[n_tr:n_tr + n_va].tolist())
        test_list.extend(idx_c[n_tr + n_va:n_tr + n_va + n_te].tolist())
    return (np.array(train_list, dtype=np.int64),
            np.array(val_list, dtype=np.int64),
            np.array(test_list, dtype=np.int64))


def load_olivetti(batch_size: int = 32, seed: int = 42) -> DatasetBundle:
    """Carrega Olivetti Faces (sklearn) e prepara os 3 splits estratificados."""
    from sklearn.datasets import fetch_olivetti_faces

    data = fetch_olivetti_faces(shuffle=False)
    images = data.images  # (400, 64, 64) float em [0, 1]
    labels = data.target  # (400,) inteiros 0..39

    train_idx, val_idx, test_idx = _stratified_split(labels, seed)

    train_ds = _NumpyFaceDataset(images[train_idx], labels[train_idx], train=True)
    val_ds = _NumpyFaceDataset(images[val_idx], labels[val_idx], train=False)
    test_ds = _NumpyFaceDataset(images[test_idx], labels[test_idx], train=False)

    class_names = [f"id_{i:02d}" for i in range(40)]
    return DatasetBundle(
        train_loader=DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        val_loader=DataLoader(val_ds, batch_size=batch_size, shuffle=False),
        test_loader=DataLoader(test_ds, batch_size=batch_size, shuffle=False),
        class_names=class_names,
        num_classes=40,
        sample_shape=(1, IMG_SIZE, IMG_SIZE),
    )


class _SubsetWithTransform(Dataset):
    """Subset que aplica transform a partir de um ImageFolder base (RGB)."""

    def __init__(self, base: ImageFolder, indices, transform) -> None:
        self.base = base
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i):
        path, target = self.base.samples[self.indices[i]]
        img = self.base.loader(path).convert("RGB")
        return self.transform(img), target


def load_hacer(root: str, batch_size: int = 32, seed: int = 42) -> DatasetBundle:
    """Carrega dataset no formato ImageFolder (HACER ou qualquer Kaggle equivalente).

    - Mantem 3 canais (RGB) porque cor ajuda na classificacao de emocao.
    - Split estratificado por classe (essencial em dataset desbalanceado).

    Estrutura esperada:
        root/
            classe_a/img001.jpg
            classe_b/img002.jpg
            ...
    """
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"Pasta nao encontrada: {root}")

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    base = ImageFolder(str(root_path))  # sem transform - aplicamos nos subsets
    labels = np.array([t for _, t in base.samples])
    train_idx, val_idx, test_idx = _stratified_split(labels, seed)

    train_ds = _SubsetWithTransform(base, train_idx, train_tf)
    val_ds = _SubsetWithTransform(base, val_idx, eval_tf)
    test_ds = _SubsetWithTransform(base, test_idx, eval_tf)

    return DatasetBundle(
        train_loader=DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        val_loader=DataLoader(val_ds, batch_size=batch_size, shuffle=False),
        test_loader=DataLoader(test_ds, batch_size=batch_size, shuffle=False),
        class_names=base.classes,
        num_classes=len(base.classes),
        sample_shape=(3, IMG_SIZE, IMG_SIZE),
    )
