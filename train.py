from ultralytics import YOLO
import torch


def main():
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Training on: {torch.cuda.get_device_name(0) if device == 0 else 'CPU'}")

    # Pretrained on COCO -> we fine-tune on car parts (transfer learning)
    model = YOLO("yolo11n-seg.pt")

    model.train(
        data="carparts-seg.yaml",
        epochs=30,          # full passes over the training data
        imgsz=640,          # images resized to 640x640
        batch=8,            # images per step; safe for 3.7GB VRAM
        workers=4,          # CPU threads for data loading
        amp=True,           # mixed precision (FP16) -> less VRAM, faster
        patience=10,        # early stop if no improvement for 10 epochs
        device=device,
        project="runs",
        name="carparts_seg_v1",
        exist_ok=True,
    )

    metrics = model.val()
    print(f"\nBox  mAP50: {metrics.box.map50:.3f} | mAP50-95: {metrics.box.map:.3f}")
    print(f"Mask mAP50: {metrics.seg.map50:.3f} | mAP50-95: {metrics.seg.map:.3f}")


if __name__ == "__main__":
    main()