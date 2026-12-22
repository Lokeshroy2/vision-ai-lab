import argparse
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics.data.utils import check_det_dataset, img2label_paths

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)


def parse_args():
    p = argparse.ArgumentParser(description="Explore a YOLO segmentation dataset")
    p.add_argument("--data", default="carparts-seg.yaml", help="dataset yaml")
    p.add_argument("--out", default=None, help="output image name")
    return p.parse_args()


def list_images(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXTS)


def read_polygons(label_path):
    """YOLO seg format: class_id x1 y1 x2 y2 ... (normalized 0-1)."""
    polys = []
    if not Path(label_path).exists():
        return polys
    for line in Path(label_path).read_text().strip().splitlines():
        vals = line.split()
        if len(vals) < 7:
            continue
        cls = int(vals[0])
        pts = np.array(vals[1:], dtype=np.float32).reshape(-1, 2)
        polys.append((cls, pts))
    return polys


def draw_sample(img_path, names, colors, size=640):
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    overlay = img.copy()
    label_path = img2label_paths([str(img_path)])[0]

    for cls, pts in read_polygons(label_path):
        poly = (pts * [w, h]).astype(np.int32)
        cv2.fillPoly(overlay, [poly], colors[cls])
        cv2.polylines(img, [poly], True, colors[cls], 2)
        x, y = poly[0]
        cv2.putText(img, names[cls], (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, colors[cls], 2)

    img = cv2.addWeighted(overlay, 0.4, img, 0.6, 0)
    return cv2.resize(img, (size, size))


def main():
    args = parse_args()
    data = check_det_dataset(args.data)
    names = data["names"]
    print(f"Dataset path : {data['path']}")
    print(f"Classes ({len(names)}): {list(names.values())}\n")

    random.seed(42)
    colors = {i: tuple(random.randint(50, 255) for _ in range(3)) for i in names}

    for split in ("train", "val", "test"):
        if not data.get(split):
            continue
        imgs = list_images(data[split])
        counts = Counter()
        for lp in img2label_paths([str(p) for p in imgs]):
            for cls, _ in read_polygons(lp):
                counts[cls] += 1
        print(f"[{split}] images: {len(imgs)}, objects: {sum(counts.values())}")
        if split == "train":
            print("  Objects per class (train):")
            for cls, n in sorted(counts.items(), key=lambda x: -x[1]):
                print(f"    {names[cls]:<20} {n}")
        print()

    # 3x3 grid of random labeled training samples
    train_imgs = list_images(data["train"])
    picks = random.sample(train_imgs, 9)
    tiles = [draw_sample(p, names, colors) for p in picks]
    grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, 9, 3)])
    out_name = args.out or f"{Path(args.data).stem}_samples.jpg"
    out = OUT_DIR / out_name
    cv2.imwrite(str(out), grid)
    print(f"Saved labeled samples -> {out}")


if __name__ == "__main__":
    main()