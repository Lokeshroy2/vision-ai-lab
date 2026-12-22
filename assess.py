"""Stage 3: combine car-parts + damage segmentation into a claim assessment."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
OUT_DIR = Path("outputs/assessments")
REPLACE_DAMAGES = {"glass shatter", "lamp broken", "tire flat"}  # severity not area-based


def parse_args():
    p = argparse.ArgumentParser(description="Vehicle damage claim assessment")
    p.add_argument("--image", required=True, help="image file or folder")
    p.add_argument("--limit", type=int, default=5, help="max images if folder")
    p.add_argument("--parts-run", default="carparts_seg_v2_noflip")
    p.add_argument("--damage-run", default="damage_seg_v1")
    p.add_argument("--parts-conf", type=float, default=0.25)
    p.add_argument("--damage-conf", type=float, default=0.35)
    p.add_argument("--min-overlap", type=float, default=0.2,
                   help="min fraction of damage inside a part to assign it")
    p.add_argument("--device", default="cpu", help="'cpu' or 0 for GPU")
    return p.parse_args()


def find_weights(run_name):
    matches = sorted(Path("runs").rglob(f"{run_name}/weights/best.pt"),
                     key=lambda p: p.stat().st_mtime, reverse=True)
    if not matches:
        raise FileNotFoundError(f"No best.pt found for run '{run_name}' under runs/")
    return matches[0]


def to_masks(result, shape):
    """Convert YOLO result to full-resolution boolean masks (original image size)."""
    h, w = shape
    items = []
    if result.masks is None:
        return items
    for poly, cls, conf in zip(result.masks.xy, result.boxes.cls.tolist(),
                               result.boxes.conf.tolist()):
        if len(poly) < 3:
            continue
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [poly.astype(np.int32)], 1)
        items.append({"name": result.names[int(cls)], "conf": float(conf),
                      "mask": mask.astype(bool), "poly": poly.astype(np.int32)})
    return items


def severity(damage, ratio):
    """Replace-type damages are always severe; others use an area heuristic
    (not calibrated against real repair costs)."""
    if damage in REPLACE_DAMAGES:
        return "severe (replace)"
    if ratio is None:
        return "unknown"
    if ratio < 0.05:
        return "minor"
    if ratio < 0.20:
        return "moderate"
    return "severe"


def assess(img_path, parts_model, damage_model, args):
    img = cv2.imread(str(img_path))
    shape = img.shape[:2]

    parts = to_masks(parts_model.predict(img, conf=args.parts_conf, device=args.device,
                                         verbose=False)[0], shape)
    damages = to_masks(damage_model.predict(img, conf=args.damage_conf, device=args.device,
                                            verbose=False)[0], shape)

    findings = []
    for d in damages:
        d_area = d["mask"].sum()
        best_part, best_inter = None, 0
        for p in parts:
            inter = np.logical_and(d["mask"], p["mask"]).sum()
            if inter > best_inter:
                best_part, best_inter = p, inter

        overlap = best_inter / d_area if d_area else 0
        if best_part is not None and overlap >= args.min_overlap:
            part_name = best_part["name"]
            part_ratio = min(d_area / best_part["mask"].sum(), 1.0)  # cap at 100%
        else:
            part_name, part_ratio = "unassigned", None

        findings.append({
            "part": part_name,
            "damage": d["name"],
            "confidence": round(d["conf"], 2),
            "damage_pct_of_part": round(float(part_ratio) * 100, 1) if part_ratio else None,
            "severity": severity(d["name"], part_ratio),
            "_poly": d["poly"],
        })

    return img, parts, findings


def summarize(findings):
    """Group findings by part: {part: [damage types]}."""
    by_part = defaultdict(set)
    for f in findings:
        by_part[f["part"]].add(f["damage"])
    return {part: sorted(dmgs) for part, dmgs in by_part.items()}


def draw(img, parts, findings):
    canvas = img.copy()
    overlay = img.copy()
    for p in parts:  # parts: thin grey outline
        cv2.polylines(canvas, [p["poly"]], True, (200, 200, 200), 1)
    for f in findings:  # damage: filled red
        cv2.fillPoly(overlay, [f["_poly"]], (0, 0, 255))
        cv2.polylines(canvas, [f["_poly"]], True, (0, 0, 255), 2)
    canvas = cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0)
    for f in findings:
        x, y = f["_poly"][0]
        label = f"{f['part']}: {f['damage']} ({f['severity']})"
        cv2.putText(canvas, label, (int(x), max(int(y) - 6, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(canvas, label, (int(x), max(int(y) - 6, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return canvas






def main():
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    parts_model = YOLO(str(find_weights(args.parts_run)))
    damage_model = YOLO(str(find_weights(args.damage_run)))

    src = Path(args.image)
    images = [src] if src.is_file() else sorted(
        p for p in src.iterdir() if p.suffix.lower() in IMG_EXTS)[:args.limit]

    total, unassigned = 0, 0
    for img_path in images:
        img, parts, findings = assess(img_path, parts_model, damage_model, args)
        cv2.imwrite(str(OUT_DIR / f"{img_path.stem}_assessed.jpg"), draw(img, parts, findings))

        parts_found = sorted({p["name"] for p in parts})
        report = {"image": img_path.name,
                  "parts_detected": parts_found,
                  "findings": [{k: v for k, v in f.items() if not k.startswith("_")}
                               for f in findings],
                  "summary": summarize(findings)}
        (OUT_DIR / f"{img_path.stem}.json").write_text(json.dumps(report, indent=2))

        total += len(findings)
        unassigned += sum(f["part"] == "unassigned" for f in findings)

        print(f"\n{img_path.name}")
        print(f"  parts seen: {', '.join(parts_found) if parts_found else 'NONE'}")
        if not findings:
            print("  no damage detected")
        for f in report["findings"]:
            pct = f"{f['damage_pct_of_part']}% of part" if f["damage_pct_of_part"] else "-"
            print(f"  {f['part']:<18} {f['damage']:<14} conf {f['confidence']:.2f}  "
                  f"{pct:<16} {f['severity']}")


    if total:
        print(f"\nDamages: {total} | unassigned: {unassigned} ({unassigned / total:.0%})")
    print(f"Saved -> {OUT_DIR}/")


if __name__ == "__main__":
    main()
