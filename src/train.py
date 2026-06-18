import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn, optim
from tqdm import tqdm

from data import build_loaders, resolve_data_dir
from model import FreshnessCNN


def plot_training_curves(history, output_dir: Path) -> Path:
    plot_path = output_dir / "training_curves.png"
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="Train loss", marker="o")
    plt.plot(epochs, history["val_loss"], label="Validation loss", marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("CrossEntropyLoss")
    plt.title("Training vs validation loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()

    return plot_path


def diagnose_overfitting(history) -> str:
    if len(history["train_loss"]) < 2:
        return "Need at least 2 epochs to diagnose overfitting from loss curves."

    train_loss_falling = history["train_loss"][-1] < history["train_loss"][0]
    val_loss_rising = history["val_loss"][-1] > history["val_loss"][0]

    if train_loss_falling and val_loss_rising:
        return (
            "Potential overfitting: training loss fell while validation loss rose. "
            "Consider increasing Dropout, reducing model size, or using stronger data augmentation."
        )

    return "No obvious overfitting pattern from the loss curves."


def run_epoch(model, loader, criterion, device, optimizer=None):
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, leave=False):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += batch_size

    return total_loss / total, correct / total


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a baseline freshness CNN.")
    parser.add_argument("--data-dir", default=None, help="Dataset root containing train/ and test/.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--label-mode", choices=["binary", "multiclass"], default="binary")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--output-dir", default="outputs/models")
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader, classes = build_loaders(
        data_dir,
        args.batch_size,
        args.num_workers,
        args.label_mode,
    )
    model = FreshnessCNN(num_classes=len(classes)).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    best_acc = 0.0
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    print(f"Using dataset: {data_dir}")
    print(f"Classes ({len(classes)}): {classes}")
    print(f"Device: {device}")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, test_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch:02d}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            checkpoint_path = output_dir / "best_freshness_cnn.pt"
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "classes": classes,
                    "val_acc": val_acc,
                    "epoch": epoch,
                },
                checkpoint_path,
            )
            print(f"Saved new best checkpoint: {checkpoint_path}")

    curve_path = plot_training_curves(history, output_dir)
    print(f"Saved training curves: {curve_path}")
    print(diagnose_overfitting(history))


if __name__ == "__main__":
    main()
