"""Convert Roboflow COCO export (CarDD) to YOLO segmentation format."""
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

SRC = Path("../datasets/cardd-coco")
DST = Path("../datasets/cardd-yolo")
SPLITS = {"train": "train", "valid": "val", "test": "test"}  # roboflow name -> yolo name


def load_coco(split):
    with open(SRC / split / "_annotations.coco.json") as f:
        return json.load(f)


def build_class_map(cocos):
    """Keep only categories that actually have annotations (Roboflow adds an unused parent class)."""
    used = {a["category_id"] for c in cocos.values() for a in c["annotations"]}
    cats = sorted((c for c in next(iter(cocos.values()))["categories"] if c["id"] in used),
                  key=lambda c: c["id"])
    return {c["id"]: i for i, c in enumerate(cats)}, [c["name"] for c in cats]


def to_polygon(ann):
    """Return (flat polygon in pixels, is_real_mask). Falls back to bbox rectangle."""
    seg = ann.get("segmentation")
    if isinstance(seg, list) and seg:
        poly = max(seg, key=len)  # if object has several polygons, keep the largest
        if len(poly) >= 6:
            return poly, True
    x, y, w, h = ann["bbox"]
    return [x, y, x + w, y, x + w, y + h, x, y + h], False


def convert_split(coco, rf_split, yolo_split, class_map, class_counts, stats):
    img_out = DST / "images" / yolo_split
    lbl_out = DST / "labels" / yolo_split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    anns_by_img = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[a["image_id"]].append(a)

    for img in coco["images"]:
        w, h = img["width"], img["height"]
        shutil.copy2(SRC / rf_split / img["file_name"], img_out / img["file_name"])

        lines = []
        for a in anns_by_img[img["id"]]:
            if a["category_id"] not in class_map:
                continue
            poly, real = to_polygon(a)
            stats["masks" if real else "bbox_fallback"] += 1
            cls = class_map[a["category_id"]]
            class_counts[cls] += 1
            coords = []
            for i in range(0, len(poly), 2):
                coords.append(f"{min(max(poly[i] / w, 0), 1):.6f}")
                coords.append(f"{min(max(poly[i + 1] / h, 0), 1):.6f}")
            lines.append(f"{cls} " + " ".join(coords))

        label_file = lbl_out / (Path(img["file_name"]).stem + ".txt")
        label_file.write_text("\n".join(lines))
        stats[f"{yolo_split}_images"] += 1


def write_yaml(names):
    yaml_path = DST / "cardd.yaml"
    lines = [f"path: {DST.resolve()}", "train: images/train", "val: images/val",
             "test: images/test", "names:"]
    lines += [f"  {i}: {n}" for i, n in enumerate(names)]
    yaml_path.write_text("\n".join(lines) + "\n")
    return yaml_path


def main():
    if DST.exists():
        shutil.rmtree(DST)  # fresh conversion every run

    cocos = {s: load_coco(s) for s in SPLITS if (SRC / s).exists()}
    class_map, names = build_class_map(cocos)
    print(f"Classes ({len(names)}): {names}\n")

    stats, class_counts = Counter(), Counter()
    for rf_split, coco in cocos.items():
        convert_split(coco, rf_split, SPLITS[rf_split], class_map, class_counts, stats)

    yaml_path = write_yaml(names)

    for s in ("train", "val", "test"):
        print(f"[{s}] images: {stats[f'{s}_images']}")
    print(f"\nPolygon masks: {stats['masks']} | bbox-only (fallback): {stats['bbox_fallback']}")
    print("\nObjects per class (all splits):")
    for cls, n in sorted(class_counts.items(), key=lambda x: -x[1]):
        print(f"  {names[cls]:<15} {n}")
    print(f"\nDataset yaml -> {yaml_path.resolve()}")


if __name__ == "__main__":
    main()