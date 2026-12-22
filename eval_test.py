import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a trained run on the test split")
    p.add_argument("--run", required=True, help="run name, e.g. damage_seg_v3_small")
    p.add_argument("--data", required=True, help="dataset yaml")
    p.add_argument("--imgsz", type=int, default=640)
    return p.parse_args()


def find_weights(run_name):
    matches = sorted(Path("runs").rglob(f"{run_name}/weights/best.pt"),
                     key=lambda p: p.stat().st_mtime, reverse=True)
    if not matches:
        raise FileNotFoundError(f"No best.pt found for run '{run_name}' under runs/")
    return matches[0]


def main():
    args = parse_args()
    weights = find_weights(args.run)
    print(f"Evaluating {weights} on TEST split")

    m = YOLO(str(weights)).val(data=args.data, split="test", imgsz=args.imgsz,
                               batch=8, project=str(Path("runs").resolve()),
                               name=f"{args.run}_test", exist_ok=True)

    print(f"\n[{args.run}] TEST")
    print(f"Box  mAP50: {m.box.map50:.3f} | mAP50-95: {m.box.map:.3f}")
    print(f"Mask mAP50: {m.seg.map50:.3f} | mAP50-95: {m.seg.map:.3f}")


if __name__ == "__main__":
    main()