import os
from pathlib import Path

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from config import DEFAULT_DATA_DIRS, IMAGE_SIZE, MEAN, STD


def resolve_data_dir(data_dir: str | None = None) -> Path:
    candidates = []
    if data_dir:
        candidates.append(Path(data_dir))
    if os.environ.get("DATA_DIR"):
        candidates.append(Path(os.environ["DATA_DIR"]))
    candidates.extend(DEFAULT_DATA_DIRS)

    for candidate in candidates:
        if (candidate / "train").is_dir() and (candidate / "test").is_dir():
            return candidate

    checked = "\n".join(f"- {path}" for path in candidates)
    raise FileNotFoundError(
        "Could not find dataset with train/ and test/ folders. Checked:\n"
        f"{checked}\n\n"
        "On Kaggle, add the dataset to the notebook and pass "
        "--data-dir /kaggle/input/fresh-and-stale-images-of-fruits-and-vegetables."
    )


def build_transforms(train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(12),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12),
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


def class_name_to_freshness(class_name: str) -> int:
    normalized = class_name.lower()
    if normalized.startswith("fresh"):
        return 0
    if normalized.startswith(("rotten", "stale", "spoiled")):
        return 1
    raise ValueError(f"Cannot infer freshness label from class folder: {class_name}")


def apply_label_mode(dataset: datasets.ImageFolder, label_mode: str) -> list[str]:
    if label_mode == "multiclass":
        return dataset.classes
    if label_mode != "binary":
        raise ValueError("label_mode must be 'binary' or 'multiclass'")

    index_to_freshness = {
        class_index: class_name_to_freshness(class_name)
        for class_name, class_index in dataset.class_to_idx.items()
    }
    dataset.target_transform = lambda target: index_to_freshness[target]
    return ["fresh", "spoiled"]


def build_datasets(data_dir: Path, label_mode: str):
    train_dataset = datasets.ImageFolder(data_dir / "train", transform=build_transforms(train=True))
    test_dataset = datasets.ImageFolder(data_dir / "test", transform=build_transforms(train=False))
    class_names = apply_label_mode(train_dataset, label_mode)
    apply_label_mode(test_dataset, label_mode)
    return train_dataset, test_dataset, class_names


def build_loaders(data_dir: Path, batch_size: int, num_workers: int, label_mode: str):
    train_dataset, test_dataset, class_names = build_datasets(data_dir, label_mode)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader, class_names
