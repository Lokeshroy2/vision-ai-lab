import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Train YOLO segmentation")
    p.add_argument("--data", default="carparts-seg.yaml", help="dataset yaml")
    p.add_argument("--name", default="carparts_seg_v1", help="run name")
    p.add_argument("--model", default="yolo11n-seg.pt", help="pretrained weights")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--fliplr", type=float, default=0.5,
                   help="horizontal flip prob; use 0.0 for left/right-specific classes")
    return p.parse_args()


def main():
    args = parse_args()
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Training on: {torch.cuda.get_device_name(0) if device == 0 else 'CPU'}")
    print(f"Run: {args.name} | data={args.data} | model={args.model} | fliplr={args.fliplr}")

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=4,
        amp=True,
        patience=args.patience,
        fliplr=args.fliplr,
        device=device,
        project=str(Path("runs").resolve()),
        name=args.name,
        exist_ok=True,
    )

    metrics = model.val()
    print(f"\n[{args.name}]")
    print(f"Box  mAP50: {metrics.box.map50:.3f} | mAP50-95: {metrics.box.map:.3f}")
    print(f"Mask mAP50: {metrics.seg.map50:.3f} | mAP50-95: {metrics.seg.map:.3f}")


if __name__ == "__main__":
    main()