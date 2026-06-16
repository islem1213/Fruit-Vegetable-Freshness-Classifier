import argparse
import random
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

from config import IMAGE_EXTENSIONS
from data import resolve_data_dir


def count_images(split_dir: Path) -> Counter:
    counts = Counter()
    for class_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
        counts[class_dir.name] = sum(
            1 for path in class_dir.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS
        )
    return counts


def plot_counts(counts: Counter, title: str, output_path: Path) -> None:
    labels = list(counts.keys())
    values = [counts[label] for label in labels]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(labels, values, color="#3f7f6b")
    ax.set_title(title)
    ax.set_ylabel("Images")
    ax.tick_params(axis="x", rotation=45)
    ax.bar_label(ax.containers[0], fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def summarize_freshness(counts: Counter) -> Counter:
    freshness_counts = Counter()
    for label, count in counts.items():
        normalized = label.lower()
        if normalized.startswith("fresh"):
            freshness_counts["fresh"] += count
        elif normalized.startswith(("rotten", "stale", "spoiled")):
            freshness_counts["spoiled"] += count
        else:
            freshness_counts["unknown"] += count
    return freshness_counts


def save_random_samples(data_dir: Path, output_path: Path, samples_per_split: int = 8) -> None:
    image_paths = []
    for split in ("train", "test"):
        split_images = [
            path
            for path in (data_dir / split).rglob("*")
            if path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        image_paths.extend((split, path) for path in random.sample(split_images, min(samples_per_split, len(split_images))))

    if not image_paths:
        return

    cols = 4
    rows = (len(image_paths) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for ax, (split, path) in zip(axes, image_paths):
        image = Image.open(path).convert("RGB")
        ax.imshow(image)
        ax.set_title(f"{split}: {path.parent.name}", fontsize=9)
        ax.axis("off")

    for ax in axes[len(image_paths):]:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore the freshness dataset.")
    parser.add_argument("--data-dir", default=None, help="Dataset root containing train/ and test/.")
    parser.add_argument("--output-dir", default="outputs/eda", help="Where to save EDA charts.")
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using dataset: {data_dir}")
    for split in ("train", "test"):
        counts = count_images(data_dir / split)
        total = sum(counts.values())
        print(f"\n{split}: {total} images")
        for label, count in counts.most_common():
            print(f"  {label:24s} {count:5d} ({count / total:.1%})")
        freshness_counts = summarize_freshness(counts)
        print("  freshness summary:")
        for label, count in freshness_counts.most_common():
            print(f"    {label:22s} {count:5d} ({count / total:.1%})")
        plot_counts(counts, f"{split.title()} images per class", output_dir / f"{split}_class_counts.png")
        plot_counts(
            freshness_counts,
            f"{split.title()} fresh vs spoiled",
            output_dir / f"{split}_freshness_counts.png",
        )

    save_random_samples(data_dir, output_dir / "random_samples.png")
    print(f"\nSaved EDA outputs to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
