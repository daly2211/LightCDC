from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from torch.utils.data import random_split
from torchvision import datasets

import torch

from lightcdc.common import resolve_path


class TransformSubset(Dataset):
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        x, y = self.subset[index]
        return self.transform(x), y

    def __len__(self):
        return len(self.subset)


class TransformDataset(Dataset):
    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __getitem__(self, index):
        x, y = self.dataset[index]
        return self.transform(x), y

    def __len__(self):
        return len(self.dataset)


def build_train_val_loaders(cfg, train_transform, eval_transform):
    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    full = datasets.ImageFolder(root=str(resolve_path(data_cfg["train_dir"])))
    n_total = len(full)
    n_train = int(data_cfg["train_val_split"] * n_total)
    train_subset, val_subset = random_split(
        full,
        [n_train, n_total - n_train],
        generator=torch.Generator().manual_seed(data_cfg["split_seed"]),
    )
    train_dataset = TransformSubset(train_subset, train_transform)
    val_dataset = TransformSubset(val_subset, eval_transform)
    shuffle_generator = torch.Generator().manual_seed(cfg["seed"])
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=train_cfg["num_workers"],
        generator=shuffle_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=train_cfg["num_workers"],
    )
    return full, train_loader, val_loader


def build_test_dataset(cfg, transform):
    test_dir = str(resolve_path(cfg["data"]["test_dir"]))
    return datasets.ImageFolder(root=test_dir, transform=transform)


def build_test_loader(cfg, transform, batch_size=None):
    dataset = build_test_dataset(cfg, transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size or cfg["evaluation"]["batch_size"],
        shuffle=False,
        num_workers=cfg["evaluation"]["num_workers"],
    )
    return loader
