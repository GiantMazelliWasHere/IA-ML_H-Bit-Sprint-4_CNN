"""Treino e avaliacao da CNN de reconhecimento facial (Care Plus).

Uso:
    python -m src.train --mode demo          # roda em Olivetti (sem download)
    python -m src.train --mode hacer --data data/raw/hacer

Salva em outputs/:
    metrics.json, history.csv, training_curves.png, confusion_matrix.png,
    classification_report.txt, model.pt
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from src.data import DatasetBundle, load_hacer, load_olivetti
from src.model import build_model, count_parameters


DEFAULT_OUTPUT_DIR = Path("outputs")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> Dict[str, float]:
    train = optimizer is not None
    model.train(train)
    total_loss = 0.0
    total_correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        if train:
            optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        if train:
            loss.backward()
            optimizer.step()
        total_loss += float(loss.item()) * x.size(0)
        total_correct += int((logits.argmax(1) == y).sum().item())
        total += x.size(0)
    return {"loss": total_loss / total, "acc": total_correct / total}


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            y_true.extend(y.tolist())
            y_pred.extend(logits.argmax(1).cpu().tolist())
    return np.array(y_true), np.array(y_pred)


def plot_curves(history: List[Dict[str, float]], path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="val")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend()
    axes[1].plot(epochs, [h["train_acc"] for h in history], label="train")
    axes[1].plot(epochs, [h["val_acc"] for h in history], label="val")
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch"); axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, class_names: List[str], path: Path) -> None:
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(max(6, n * 0.25), max(5, n * 0.25)))
    sns.heatmap(
        cm,
        annot=False,
        cmap="Blues",
        xticklabels=class_names if n <= 20 else False,
        yticklabels=class_names if n <= 20 else False,
        ax=ax,
        cbar=True,
    )
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    ax.set_title("Matriz de Confusao")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["demo", "hacer"], default="demo",
                        help="demo=Olivetti (sklearn); hacer=ImageFolder na pasta --data")
    parser.add_argument("--data", default="data/raw/hacer", help="Pasta com classes (modo hacer)")
    parser.add_argument("--model", choices=["facecnn", "resnet18"], default="facecnn",
                        help="facecnn=arquitetura propria; resnet18=transfer learning")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR),
                        help="Pasta onde salvar metricas, graficos e modelo")
    args = parser.parse_args()

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] device={device}")

    if args.mode == "demo":
        bundle: DatasetBundle = load_olivetti(batch_size=args.batch_size, seed=args.seed)
        dataset_name = "Olivetti Faces (sklearn) - modo demo"
    else:
        bundle = load_hacer(args.data, batch_size=args.batch_size, seed=args.seed)
        dataset_name = f"HACER ImageFolder ({args.data})"
    print(f"[info] dataset={dataset_name}  classes={bundle.num_classes}")

    model = build_model(args.model, num_classes=bundle.num_classes,
                        in_channels=bundle.sample_shape[0]).to(device)
    print(f"[info] modelo={args.model}  parametros treinaveis: {count_parameters(model):,}")

    # Class weights inversamente proporcionais a frequencia (combate desbalanceamento).
    class_counts = np.zeros(bundle.num_classes, dtype=np.float64)
    for _, y in bundle.train_loader.dataset:
        class_counts[int(y)] += 1
    # Evita divisao por zero.
    class_counts = np.maximum(class_counts, 1.0)
    weights = (class_counts.sum() / (bundle.num_classes * class_counts)).astype(np.float32)
    weight_tensor = torch.tensor(weights, device=device)
    print(f"[info] class weights: {weights.round(3).tolist()}")

    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history: List[Dict[str, float]] = []
    best_val = 0.0
    best_state = None
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, bundle.train_loader, criterion, optimizer, device)
        va = run_epoch(model, bundle.val_loader, criterion, None, device)
        scheduler.step()
        history.append({
            "epoch": epoch,
            "train_loss": tr["loss"], "train_acc": tr["acc"],
            "val_loss": va["loss"], "val_acc": va["acc"],
        })
        print(f"epoch {epoch:02d}/{args.epochs}  "
              f"train_loss={tr['loss']:.4f} train_acc={tr['acc']:.4f}  "
              f"val_loss={va['loss']:.4f} val_acc={va['acc']:.4f}")
        if va["acc"] > best_val:
            best_val = va["acc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    elapsed = time.time() - t0

    if best_state is not None:
        model.load_state_dict(best_state)

    y_true, y_pred = evaluate(model, bundle.test_loader, device)
    test_acc = float((y_true == y_pred).mean())

    cm = confusion_matrix(y_true, y_pred, labels=list(range(bundle.num_classes)))
    report = classification_report(
        y_true, y_pred, labels=list(range(bundle.num_classes)),
        target_names=bundle.class_names, digits=4, zero_division=0,
    )

    plot_curves(history, output_dir / "training_curves.png")
    plot_confusion(cm, bundle.class_names, output_dir / "confusion_matrix.png")

    (output_dir / "classification_report.txt").write_text(report, encoding="utf-8")

    with (output_dir / "history.csv").open("w", encoding="utf-8") as f:
        f.write("epoch,train_loss,train_acc,val_loss,val_acc\n")
        for h in history:
            f.write(f"{h['epoch']},{h['train_loss']:.6f},{h['train_acc']:.6f},"
                    f"{h['val_loss']:.6f},{h['val_acc']:.6f}\n")

    metrics = {
        "dataset": dataset_name,
        "model": args.model,
        "device": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "num_classes": bundle.num_classes,
        "trainable_params": count_parameters(model),
        "best_val_acc": best_val,
        "test_acc": test_acc,
        "elapsed_sec": elapsed,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    torch.save(model.state_dict(), output_dir / "model.pt")

    print("\n=== RESULTADO FINAL ===")
    print(f"melhor val_acc = {best_val:.4f}")
    print(f"test_acc       = {test_acc:.4f}")
    print(f"tempo total    = {elapsed:.1f}s")
    print(f"artefatos em   = {output_dir.resolve()}")


if __name__ == "__main__":
    main()
