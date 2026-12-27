import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import random_split
from torchvision import datasets

from lightcdc.common import load_config, resolve_path


def to_entries(samples, root):
    base = Path(root).resolve()
    entries = []
    for path, label in samples:
        entries.append({"path": Path(path).resolve().relative_to(base).as_posix(), "label": int(label)})
    return entries


def class_counts(entries, class_to_idx):
    counts = Counter(entry["label"] for entry in entries)
    return {name: counts.get(idx, 0) for name, idx in class_to_idx.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.json")
    parser.add_argument("--out", default="splits/train_val_split.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_root = resolve_path(cfg["data"]["train_dir"])
    test_root = resolve_path(cfg["data"]["test_dir"])

    train_full = datasets.ImageFolder(root=str(train_root))
    test_full = datasets.ImageFolder(root=str(test_root))

    n_total = len(train_full)
    n_train = int(cfg["data"]["train_val_split"] * n_total)
    train_subset, val_subset = random_split(
        train_full,
        [n_train, n_total - n_train],
        generator=torch.Generator().manual_seed(cfg["data"]["split_seed"]),
    )

    train_entries = to_entries([train_full.samples[i] for i in train_subset.indices], train_root)
    val_entries = to_entries([train_full.samples[i] for i in val_subset.indices], train_root)
    test_entries = to_entries(test_full.samples, test_root)

    manifest = {
        "class_to_idx": train_full.class_to_idx,
        "train_val_split": cfg["data"]["train_val_split"],
        "split_seed": cfg["data"]["split_seed"],
        "counts": {
            "train": len(train_entries),
            "val": len(val_entries),
            "test": len(test_entries),
        },
        "class_counts": {
            "train": class_counts(train_entries, train_full.class_to_idx),
            "val": class_counts(val_entries, train_full.class_to_idx),
            "test": class_counts(test_entries, test_full.class_to_idx),
        },
        "train": train_entries,
        "val": val_entries,
        "test": test_entries,
    }

    out_path = resolve_path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"counts: {manifest['counts']}")
    print(f"class_counts: {manifest['class_counts']}")
    print(f"written: {out_path}")


if __name__ == "__main__":
    main()
