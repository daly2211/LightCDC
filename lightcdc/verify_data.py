import argparse
from collections import Counter

from PIL import Image

from lightcdc.common import load_config, resolve_path


def inspect_folder(root):
    counts = Counter()
    sizes = Counter()
    modes = Counter()
    bad = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        counts[path.parent.name] += 1
        try:
            with Image.open(path) as img:
                sizes[img.size] += 1
                modes[img.mode] += 1
                if img.mode != "RGB":
                    bad.append((rel, img.size, img.mode))
        except Exception as exc:
            bad.append((rel, str(exc), None))
    return counts, sizes, modes, bad


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    img_size = cfg["data"]["img_size"]
    for name, key in (("train", "train_dir"), ("test", "test_dir")):
        root = resolve_path(cfg["data"][key])
        counts, sizes, modes, bad = inspect_folder(root)
        print(f"[{name}] root={root}")
        print(f"  classes: {dict(counts)} | total={sum(counts.values())}")
        print(f"  distinct source sizes: {len(sizes)} | most common: {sizes.most_common(5)}")
        print(f"  modes: {dict(modes)}")
        print(f"  non-RGB or unreadable images: {len(bad)}")
        for item in bad[:10]:
            print("   ", item)
        print(f"  note: source resolutions vary; transforms resize to ({img_size}, {img_size})")


if __name__ == "__main__":
    main()
