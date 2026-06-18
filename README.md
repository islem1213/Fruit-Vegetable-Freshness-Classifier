# Fruit & Vegetable Freshness Classifier

PyTorch project for classifying fresh vs spoiled fruit and vegetable images using the Kaggle dataset:

https://www.kaggle.com/datasets/swoyam2609/fresh-and-stale-images-of-fruits-and-vegetables

## Dataset

This repo does not store the dataset. On Kaggle, add the dataset to your notebook and use the mounted path:

```text
/kaggle/input/fresh-and-stale-images-of-fruits-and-vegetables
```

Locally, set `DATA_DIR` to an existing copy of the dataset if you already have one:

```powershell
$env:DATA_DIR="C:\path\to\fresh-and-stale-images-of-fruits-and-vegetables"
```

Expected layout:

```text
DATA_DIR/
  train/
    freshapples/
    rottenapples/
    ...
  test/
    freshapples/
    rottenapples/
    ...
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Explore the data

```powershell
python src/eda.py --data-dir "$env:DATA_DIR"
```

This prints image counts per class, saves class distribution charts, and creates a random sample grid under `outputs/eda/`.

## Train a baseline CNN

```powershell
python src/train.py --data-dir "$env:DATA_DIR" --epochs 10 --batch-size 32
```

Training prints train/validation loss and accuracy each epoch, saves the best checkpoint, and writes a loss curve plot to `outputs/models/training_curves.png`.

The default task is binary freshness classification: `fresh` vs `spoiled`.
To train against the original folder labels, such as `freshapples` and `rottenapples`, use:

```powershell
python src/train.py --data-dir "$env:DATA_DIR" --label-mode multiclass
```

The baseline intentionally uses a small CNN built from scratch so you can understand the full pipeline before moving to transfer learning.

## Kaggle notebook usage

After adding the dataset to a Kaggle notebook, run:

```bash
python src/eda.py --data-dir /kaggle/input/fresh-and-stale-images-of-fruits-and-vegetables
python src/train.py --data-dir /kaggle/input/fresh-and-stale-images-of-fruits-and-vegetables --epochs 10
```
