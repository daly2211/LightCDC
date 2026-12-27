import argparse
import random

import torch
from PIL import Image
from torch.utils.data import random_split
from torchvision import datasets

from lightcdc.common import load_config, resolve_path
from lightcdc.corruptions import DeterministicCorruption
from lightcdc.transforms import build_eval_transform, build_train_transform


def stem_list(folder):
    return [(path.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0], label) for path, label in folder.samples]


def compare_splits(raw_root, cache_root, cfg):
    for split in ("train", "test"):
        raw = datasets.ImageFolder(root=str(raw_root / split))
        cached = datasets.ImageFolder(root=str(cache_root / split))
        assert raw.class_to_idx == cached.class_to_idx, f"{split} class_to_idx mismatch"
        assert stem_list(raw) == stem_list(cached), f"{split} sample order mismatch"
        print(f"[split {split}] order/classes identical ({len(raw)} images)")

    raw_train = datasets.ImageFolder(root=str(raw_root / "train"))
    cached_train = datasets.ImageFolder(root=str(cache_root / "train"))
    n = len(raw_train)
    n_train = int(cfg["data"]["train_val_split"] * n)
    raw_a, raw_b = random_split(raw_train, [n_train, n - n_train], generator=torch.Generator().manual_seed(cfg["data"]["split_seed"]))
    cache_a, cache_b = random_split(cached_train, [n_train, n - n_train], generator=torch.Generator().manual_seed(cfg["data"]["split_seed"]))
    assert [raw_train.samples[i][0].replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0] for i in raw_a.indices] == \
           [cached_train.samples[i][0].replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0] for i in cache_a.indices]
    assert [raw_train.samples[i][1] for i in raw_b.indices] == [cached_train.samples[i][1] for i in cache_b.indices]
    print("[split train/val] indices identical for seed 42")


def compare_tensors(raw_root, cache_root, cfg, n_samples=24):
    rng = random.Random(0)
    raw_train = datasets.ImageFolder(root=str(raw_root / "train"))
    cache_train = datasets.ImageFolder(root=str(cache_root / "train"))
    picks = rng.sample(range(len(raw_train)), n_samples)

    eval_tf = build_eval_transform(cfg)
    corruptions = {
        name: build_eval_transform(cfg, DeterministicCorruption(name, cfg["evaluation"]["severity"]))
        for name in cfg["evaluation"]["corruptions"]
    }
    baseline_train_tf = build_train_transform(load_config("configs/baseline.json"))
    proposed_train_tf = build_train_transform(load_config("configs/proposed.json"))

    for idx in picks:
        raw_img = Image.open(raw_train.samples[idx][0]).convert("RGB")
        cache_img = Image.open(cache_train.samples[idx][0]).convert("RGB")
        for name, tf in [("clean", eval_tf), ("train-baseline", baseline_train_tf)] + list(corruptions.items()):
            assert torch.equal(tf(raw_img), tf(cache_img)), f"tensor mismatch for {name} at {raw_train.samples[idx][0]}"
        torch.manual_seed(123)
        a = proposed_train_tf(raw_img)
        torch.manual_seed(123)
        b = proposed_train_tf(cache_img)
        assert torch.equal(a, b), f"tensor mismatch for proposed aug at {raw_train.samples[idx][0]}"
    print(f"[tensors] bit-identical for {n_samples} sampled images across clean/corrupted/train transforms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.json")
    parser.add_argument("--raw", default="data")
    parser.add_argument("--cache", default="data_256")
    args = parser.parse_args()
    cfg = load_config(args.config)
    compare_splits(resolve_path(args.raw), resolve_path(args.cache), cfg)
    compare_tensors(resolve_path(args.raw), resolve_path(args.cache), cfg)
    print("PASS: resized cache is equivalent to on-the-fly Resize((256,256))")


if __name__ == "__main__":
    main()
