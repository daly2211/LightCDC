import argparse
from concurrent.futures import ProcessPoolExecutor

from PIL import Image
from torchvision import transforms

from lightcdc.common import resolve_path


def resize_and_save(task):
    src, dst, size = task
    with Image.open(src) as image:
        resized = transforms.Resize((size, size))(image.convert("RGB"))
    resized.save(dst, format="WEBP", lossless=True, quality=100)
    return dst


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="data")
    parser.add_argument("--dst", default="data_256")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    src_root = resolve_path(args.src)
    dst_root = resolve_path(args.dst)

    tasks = []
    for split in ("train", "test"):
        split_dir = src_root / split
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            out_dir = dst_root / split / class_dir.name
            out_dir.mkdir(parents=True, exist_ok=True)
            for path in sorted(class_dir.iterdir()):
                if not path.is_file():
                    continue
                out_path = out_dir / (path.stem + ".webp")
                if not args.force and out_path.exists() and out_path.stat().st_mtime >= path.stat().st_mtime:
                    continue
                tasks.append((str(path), str(out_path), args.size))

    print(f"resizing {len(tasks)} images -> {dst_root} ({args.size}x{args.size}, lossless WebP)", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for _ in pool.map(resize_and_save, tasks, chunksize=32):
            done += 1
            if done % 2000 == 0:
                print(f"  {done}/{len(tasks)}", flush=True)
    print(f"done: {done} images", flush=True)


if __name__ == "__main__":
    main()
