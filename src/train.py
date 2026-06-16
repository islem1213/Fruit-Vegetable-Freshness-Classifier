import argparse
from pathlib import Path

import torch
from torch import nn, optim
from tqdm import tqdm

from data import build_loaders, resolve_data_dir
from model import FreshnessCNN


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
    print(f"Using dataset: {data_dir}")
    print(f"Classes ({len(classes)}): {classes}")
    print(f"Device: {device}")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        test_loss, test_acc = run_epoch(model, test_loader, criterion, device)

        print(
            f"Epoch {epoch:02d}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} "
            f"test_loss={test_loss:.4f} test_acc={test_acc:.3f}"
        )

        if test_acc > best_acc:
            best_acc = test_acc
            checkpoint_path = output_dir / "best_freshness_cnn.pt"
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "classes": classes,
                    "test_acc": test_acc,
                    "epoch": epoch,
                },
                checkpoint_path,
            )
            print(f"Saved new best checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
